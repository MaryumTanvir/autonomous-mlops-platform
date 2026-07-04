"""
ingestion.py
------------
Polls the upstream data API at a configurable interval, stores incoming records
as versioned immutable Parquet batches, detects schema changes and distribution
drift, fires Prometheus metrics and Slack alerts, and triggers the model
retraining pipeline when warranted.

Storage architecture (why NOT a single evolving CSV):
    Each API batch is written to an independent Parquet file under data/batches/.
    Parquet embeds its own schema in the file footer, so batches with different
    column sets coexist safely without corrupting one another. A running JSON
    manifest at data/manifest.json records metadata for every batch for auditing.
    All known schemas are versioned under data/schema_registry/ so the exact
    feature set at any point in time can be reconstructed without opening data files.

Run directly:
    python ingestion/ingestion.py

Or import and call run_ingestion_loop() from an orchestrator.

Environment variables (all optional — defaults shown):
    API_URL                 URL of the /records endpoint
                            (default: http://149.40.228.124:6500/records)
    POLL_INTERVAL_SECONDS   Seconds between each API call (default: 30)
    DATA_DIR                Root directory for all stored data (default: data)
    DRIFT_THRESHOLD         Z-score threshold for drift detection (default: 2.0)
    MIN_RETRAIN_RECORDS     Minimum new records before triggering retraining (default: 100)
    SLACK_WEBHOOK_URL       Incoming webhook URL for Slack notifications
    PROMETHEUS_PORT         Port to expose /metrics on (default: 8001)
    LOG_DIR                 Directory for rotating log files (default: logs)
"""

import json
import logging
import logging.handlers
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import random

import pandas as pd
import requests
from dotenv import load_dotenv
from prometheus_client import start_http_server

from exporter.metrics import (
    RECORDS_PROCESSED_TOTAL,
    DATALAKE_UNAVAILABLE,
    DISTRIBUTION_DRIFT_DETECTED,
    FEATURE_ADDED,
    FEATURE_REMOVED
)

# Load .env before reading env vars so local dev works without shell exports
load_dotenv()

# Ensure ingestion package imports resolve when script is run directly
sys.path.insert(0, str(Path(__file__).parent))
from drift_detector import DriftDetector
from schema_monitor import SchemaMonitor

# ---------------------------------------------------------------------------
# Configuration — read entirely from environment; nothing hardcoded
# ---------------------------------------------------------------------------

API_URL: str = os.getenv("API_URL", "http://149.40.228.124:6500/records")
POLL_INTERVAL: int = int(os.getenv("POLL_INTERVAL_SECONDS", "30"))
DATA_DIR: Path = Path(os.getenv("DATA_DIR", "data"))
DRIFT_THRESHOLD: float = float(os.getenv("DRIFT_THRESHOLD", "2.0"))
MIN_RETRAIN_RECORDS: int = int(os.getenv("MIN_RETRAIN_RECORDS", "100"))
SLACK_WEBHOOK_URL: Optional[str] = os.getenv("SLACK_WEBHOOK_URL")
PROMETHEUS_PORT: int = int(os.getenv("PROMETHEUS_PORT", "8001"))
LOG_DIR: Path = Path(os.getenv("LOG_DIR", "logs"))

# Request timeout — prevents the polling loop from hanging on a slow API
REQUEST_TIMEOUT: int = 10

# Derived storage paths — relocating DATA_DIR moves the entire storage tree
BATCHES_DIR: Path = DATA_DIR / "batches"
SCHEMA_REGISTRY_DIR: Path = DATA_DIR / "schema_registry"
MANIFEST_PATH: Path = DATA_DIR / "manifest.json"

# ---------------------------------------------------------------------------
# Logging — structured format with both console and rotating file handlers
# ---------------------------------------------------------------------------

def _configure_logging() -> logging.Logger:
    """
    Set up a logger that writes to both stdout (for Docker/systemd log capture)
    and a rotating file under LOG_DIR (for local auditing and viva demos).

    Rotating at 5 MB with 3 backups keeps disk usage bounded in production.
    ISO-8601 timestamps make logs easy to ingest into Loki or CloudWatch.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("ingestion")
    log.setLevel(logging.INFO)

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # Console handler — visible in Docker / terminal
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.addHandler(ch)

    # Rotating file handler — persistent audit trail on disk
    fh = logging.handlers.RotatingFileHandler(
        LOG_DIR / "ingestion.log",
        maxBytes=5 * 1024 * 1024,   # 5 MB per file
        backupCount=3,
        encoding="utf-8",
    )
    fh.setFormatter(fmt)
    log.addHandler(fh)

    return log


logger = _configure_logging()



# ---------------------------------------------------------------------------
# Slack notification helper
# ---------------------------------------------------------------------------

def send_slack_alert(message: str) -> None:
    """
    POST a plain-text message to the configured Slack incoming webhook.

    Design decision — failures are caught and logged as warnings, never raised.
    A broken Slack webhook must never crash or block the ingestion loop; data
    ingestion is the primary concern.
    """
    if not SLACK_WEBHOOK_URL:
        logger.warning("SLACK_WEBHOOK_URL not set — Slack alert suppressed: %s", message)
        return

    payload = {"text": message}
    try:
        resp = requests.post(
            SLACK_WEBHOOK_URL,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
            timeout=5,
        )
        if resp.status_code == 200:
            logger.info("Slack alert sent successfully.")
        else:
            logger.warning(
                "Slack webhook returned HTTP %d: %s", resp.status_code, resp.text
            )
    except requests.exceptions.RequestException as exc:
        logger.warning("Slack alert delivery failed (non-fatal): %s", exc)


# ---------------------------------------------------------------------------
# Storage layer — versioned Parquet batches + JSON manifest
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    """Create the full storage tree once at startup."""
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    SCHEMA_REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    logger.debug("Storage directories verified under: %s", DATA_DIR)


def _load_manifest() -> dict:
    """
    Load the manifest from disk.
    Returns an empty structure on first run (no manifest file yet).
    current_schema_version starts at 0 so the first real schema gets v1.
    """
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"current_schema_version": 0, "total_records": 0, "batches": []}


def _save_manifest(manifest: dict) -> None:
    """Atomically overwrite the manifest file with updated content."""
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def save_batch(
    records: list[dict],
    schema: list[str],
    schema_version: int,
    drift_detected: bool = False,
    schema_changed: bool = False,
) -> Path:
    """
    Write a single API batch to an independent immutable Parquet file and
    append a metadata entry to the manifest.

    Why Parquet instead of CSV:
        Parquet embeds the column schema (names + dtypes) in the file footer.
        Two files with different schemas live in the same directory safely.
        When training reads all batches, pd.concat() reconciles differing
        column sets by filling missing columns with NaN — no data corruption
        is possible regardless of how many schema versions exist.

    Why immutable batches instead of one evolving file:
        Appending to a shared file under schema evolution causes type
        conflicts and silent data corruption. Independent files give full
        auditability, reproducibility, and safe schema evolution.

    Provenance columns added to each batch:
        __batch_number    — correlates Parquet rows back to manifest entries
        __schema_version  — allows training to filter by schema version
        __ingested_at     — UTC timestamp for exact ingestion time

    File naming: batch_<seq>_<UTC-timestamp>.parquet
        Zero-padded sequence keeps lexicographic sort identical to chronological.
    """
    manifest = _load_manifest()
    batch_number = len(manifest["batches"]) + 1
    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"batch_{batch_number:04d}_{timestamp_str}.parquet"
    filepath = BATCHES_DIR / filename

    # Build DataFrame and attach provenance columns before writing
    df = pd.DataFrame(records, columns=schema)
    df["__batch_number"] = batch_number
    df["__schema_version"] = schema_version
    df["__ingested_at"] = datetime.now(timezone.utc).isoformat()

    # Snappy compression: fast decompression for training workloads that
    # read the same file many times, at ~60% of uncompressed size.
    df.to_parquet(filepath, index=False, engine="pyarrow", compression="snappy")

    # Manifest entry provides O(1) metadata access without opening Parquet files
    batch_entry = {
        "batch_number": batch_number,
        "filename": filename,
        "schema_version": schema_version,
        "record_count": len(records),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "drift_detected": drift_detected,
        "schema_changed": schema_changed,
    }
    manifest["batches"].append(batch_entry)
    manifest["total_records"] = manifest.get("total_records", 0) + len(records)
    manifest["current_schema_version"] = schema_version
    _save_manifest(manifest)

    logger.info(
        "Batch %04d saved — %d records | schema v%d | drift=%s | schema_changed=%s | %s",
        batch_number, len(records), schema_version,
        drift_detected, schema_changed, filename,
    )
    return filepath


def count_stored_records() -> int:
    """
    Return total records across all batches by summing the manifest.
    O(1) relative to data volume — no Parquet files are opened.
    """
    manifest = _load_manifest()
    return manifest.get("total_records", 0)


def load_all_records(
    schema_version: Optional[int] = None,
    exclude_drifted: bool = False,
) -> pd.DataFrame:
    """
    Load and concatenate stored batches into a single DataFrame for training.

    Parameters
    ----------
    schema_version : int or None
        When set, only batches matching this version are loaded.
    exclude_drifted : bool
        When True, skip batches flagged as drifted during ingestion.

    pd.concat() fills missing columns with NaN when schemas differ,
    so mixing schema versions is safe — train.py decides how to handle NaN.
    """
    manifest = _load_manifest()
    frames: list[pd.DataFrame] = []

    for entry in manifest["batches"]:
        if schema_version is not None and entry["schema_version"] != schema_version:
            continue
        if exclude_drifted and entry["drift_detected"]:
            continue

        filepath = BATCHES_DIR / entry["filename"]
        if not filepath.exists():
            logger.warning("Batch file missing from disk: %s — skipping.", filepath)
            continue

        df = pd.read_parquet(filepath, engine="pyarrow")
        frames.append(df)

    if not frames:
        logger.warning("load_all_records: no batches matched the given filters.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    logger.info(
        "Loaded %d records from %d batches (schema_version=%s, exclude_drifted=%s).",
        len(combined), len(frames), schema_version, exclude_drifted,
    )
    return combined


# ---------------------------------------------------------------------------
# API polling
# ---------------------------------------------------------------------------

def fetch_batch() -> Optional[dict]:
    """
    Make a single GET request to the upstream /records endpoint.

    Actual upstream API behavior discovered during runtime:
        [
            {
                "features": [...],
                "label": 0/1
            }
        ]

    However, the project specification expects:

        {
            "schema": [...],
            "records": [...]
        }

    Therefore this function performs payload normalization so the rest
    of the ingestion pipeline remains decoupled from upstream API format
    changes.

    Returns
    -------
    dict | None

    On success:
        {
            "schema": [...],
            "records": [...]
        }

    On failure:
        None
    """

    try:
        response = requests.get(API_URL, timeout=REQUEST_TIMEOUT)

    except requests.exceptions.ConnectionError as exc:
        logger.error("Connection error while polling API: %s", exc)
        return None

    except requests.exceptions.Timeout:
        logger.error(
            "API request timed out after %d seconds.",
            REQUEST_TIMEOUT
        )
        return None

    except requests.exceptions.RequestException as exc:
        logger.error("Unexpected request error: %s", exc)
        return None

    # ------------------------------------------------------------------
    # Success response
    # ------------------------------------------------------------------
    if response.status_code == 200:

        try:
            data = response.json()

        except ValueError as exc:
            logger.error(
                "Failed to parse API response as JSON: %s",
                exc
            )
            return None

        # ------------------------------------------------------------------
        # Actual runtime API contract:
        #
        # [
        #   {
        #       "features": [...],
        #       "label": 0/1
        #   }
        # ]
        #
        # Normalize into:
        #
        # {
        #     "schema": [...],
        #     "records": [...]
        # }
        #
        # so downstream ingestion components remain stable even if the
        # upstream provider changes implementation details.
        # ------------------------------------------------------------------

        if not isinstance(data, list):

            logger.error(
                "Expected list response but received %s",
                type(data).__name__
            )

            logger.error(
                "Raw response preview: %s",
                str(data)[:500]
            )

            return None

        if not data:
            logger.warning("API returned an empty batch.")
            return None

        # ------------------------------------------------------------------
        # Infer schema dynamically from first record
        # ------------------------------------------------------------------

        first_record = data[0]

        if not isinstance(first_record, dict):
            logger.error(
                "Expected each record to be a dictionary."
            )
            return None

        if "features" not in first_record:
            logger.error(
                "Record missing required 'features' key."
            )
            return None

        if not isinstance(first_record["features"], list):
            logger.error(
                "'features' field is not a list."
            )
            return None


        feature_count = len(first_record["features"])

        # Generate stable feature names:
        # feature_0, feature_1, ...
        schema = [
            f"feature_{i}"
            for i in range(feature_count)
        ]

        # Include label column if present
        if "label" in first_record:
            schema.append("label")

        # ------------------------------------------------------------------
        # Normalize records into flat dictionaries
        # ------------------------------------------------------------------

        normalized_records = []

        for item in data:

            if not isinstance(item, dict):
                logger.warning(
                    "Skipping malformed non-dictionary record."
                )
                continue

            if "features" not in item:
                logger.warning(
                    "Skipping record missing 'features' field."
                )
                continue

            if not isinstance(item["features"], list):
                logger.warning(
                    "Skipping record with invalid 'features' type."
                )
                continue
    

            row = {}

            # Flatten feature vector into named columns
            for idx, value in enumerate(item["features"]):
                row[f"feature_{idx}"] = value

            # Preserve label if available
            if "label" in item:
                row["label"] = item["label"]

            normalized_records.append(row)

        if not normalized_records:
            logger.error(
                "No valid records remained after normalization."
            )
            return None

        logger.info(
            "Successfully normalized batch: %d records, %d features.",
            len(normalized_records),
            feature_count
        )

        return {
            "schema": schema,
            "records": normalized_records
        }

    # ------------------------------------------------------------------
    # Simulated downtime — intentional project requirement
    # ------------------------------------------------------------------
    elif response.status_code == 503:

        DATALAKE_UNAVAILABLE.inc()

        logger.warning(
            "API returned HTTP 503 — data source temporarily unavailable."
        )

        send_slack_alert(
            f":warning: *[MLOps Ingestion]* "
            f"Data source returned 503.\n"
            f"Endpoint: `{API_URL}`\n"
            f"Will retry in {POLL_INTERVAL} seconds."
        )

        return None

    # ------------------------------------------------------------------
    # Unexpected status code
    # ------------------------------------------------------------------
    else:

        logger.error(
            "Unexpected HTTP %d received from API.",
            response.status_code
        )

        return None
# ---------------------------------------------------------------------------
# Retraining trigger hook
# ---------------------------------------------------------------------------

def trigger_retraining(reason: str) -> None:
    """
    Signal the model retraining pipeline.

    The import of retrain_trigger is deferred and wrapped in try/except so
    the ingestion loop keeps running even if the model directory does not yet
    exist (Part 1 can be tested independently of Part 2).

    In CI/CD environments this hook also fires a Slack notification so the
    team knows retraining is in progress.
    """
    logger.info("Retraining triggered. Reason: %s", reason)
    send_slack_alert(
        f":arrows_counterclockwise: *[MLOps Ingestion]* Model retraining triggered.\n"
        f"*Reason:* {reason}"
    )

    try:
        # Dynamically resolve the model package path so this works regardless
        # of whether ingestion.py is run from the project root or ingestion/
        model_path = str(Path(__file__).parent.parent / "model")
        sys.path.insert(0, model_path)
        import retrain_trigger  # type: ignore
        retrain_trigger.run(reason=reason)
        logger.info("retrain_trigger.run() completed successfully.")
    except ImportError:
        logger.warning(
            "retrain_trigger module not yet available (Part 2 not implemented). "
            "Retraining must be triggered manually or via CI/CD."
        )
    except AttributeError:
        logger.warning(
            "retrain_trigger module found but has no run() function. "
            "Check model/retrain_trigger.py."
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("retrain_trigger.run() raised an unexpected error: %s", exc)


# ---------------------------------------------------------------------------
# Main ingestion loop
# ---------------------------------------------------------------------------

def run_ingestion_loop() -> None:
    """
    Main polling loop — runs indefinitely until KeyboardInterrupt or SIGTERM.

    Each iteration:
      1. Fetch one batch from the upstream API.
      2. Register or look up the schema version via SchemaMonitor.
      3. Detect schema changes — fire Prometheus metrics and Slack alerts.
      4. Run z-score drift detection against the current baseline.
      5. Save the batch to an independent immutable Parquet file + manifest.
      6. Update Prometheus counters.
      7. Evaluate whether retraining should be triggered (3 conditions).
      8. Sleep until the next poll.
    """
    logger.info("=" * 60)
    logger.info("MLOps Ingestion Service — Part 1 Starting")
    logger.info("=" * 60)
    logger.info("API URL             : %s", API_URL)
    logger.info("Poll interval       : %d seconds", POLL_INTERVAL)
    logger.info("Data directory      : %s", DATA_DIR.resolve())
    logger.info("Drift threshold     : %.1f (z-score)", DRIFT_THRESHOLD)
    logger.info("Min retrain records : %d", MIN_RETRAIN_RECORDS)
    logger.info("Prometheus port     : %d", PROMETHEUS_PORT)

    # Expose ingestion-layer Prometheus metrics on a dedicated port.
    # The serving API exposes model-side metrics on its own port — both are
    # scraped independently by Prometheus in the docker-compose stack.
    start_http_server(PROMETHEUS_PORT)
    logger.info("Prometheus /metrics exposed on http://localhost:%d", PROMETHEUS_PORT)

    ensure_dirs()

    # ----- Loop-persistent state -----
    # SchemaMonitor maintains the current schema and registry across iterations.
    # It restores from the on-disk registry after process restarts — no state loss.
    schema_monitor = SchemaMonitor(schema_registry_dir=SCHEMA_REGISTRY_DIR)

    # DriftDetector holds baseline statistics in memory.
    # Threshold is configurable so we can tune sensitivity per environment.
    drift_detector = DriftDetector(threshold=DRIFT_THRESHOLD)

    # Tracks records accumulated since the last volume-triggered retrain.
    # Resets to 0 after each retrain to avoid immediate re-fire.
    new_records_since_retrain: int = 0

    logger.info("Ingestion loop started. Press Ctrl+C to stop.")

    while True:
        logger.info("--- Poll cycle starting ---")
        batch = fetch_batch()

        if batch is None:
            # fetch_batch already logged and fired metrics for the failure
            logger.info("No data received. Sleeping %d seconds.", POLL_INTERVAL)
            time.sleep(POLL_INTERVAL)
            continue

        current_schema: list[str] = batch["schema"]
        records: list[dict] = batch["records"]
        batch_size = len(records)

        logger.info(
            "Received batch: %d records, %d features: %s",
            batch_size, len(current_schema), current_schema,
        )

        # ------------------------------------------------------------------
        # Step 1 — Schema change detection + registry
        # ------------------------------------------------------------------
        # SchemaMonitor compares incoming schema to last known schema,
        # registers a new version if needed, and returns a detailed report.
        schema_report = schema_monitor.process_new_schema(current_schema)
        schema_version = schema_monitor.current_version
        schema_changed = schema_report.changed

        if schema_changed:
            # Fire per-feature Prometheus counters
            for feature in schema_report.added:
                FEATURE_ADDED.inc()
                msg = (
                    f":new: *[MLOps Ingestion]* Feature *added* to schema: `{feature}`. "
                    f"Schema is now v{schema_version}."
                )
                logger.warning("Feature added: '%s' (schema now v%d).", feature, schema_version)
                send_slack_alert(msg)

            for feature in schema_report.removed:
                FEATURE_REMOVED.inc()
                msg = (
                    f":x: *[MLOps Ingestion]* Feature *removed* from schema: `{feature}`. "
                    f"Schema is now v{schema_version}."
                )
                logger.warning("Feature removed: '%s' (schema now v%d).", feature, schema_version)
                send_slack_alert(msg)

            # Reset the drift baseline — old statistics are meaningless when
            # the feature set has changed, and would produce misleading z-scores.
            drift_detector.reset_baseline()
            logger.info("Drift baseline reset following schema change to v%d.", schema_version)

        # ------------------------------------------------------------------
        # Step 2 — Distribution drift detection
        # ------------------------------------------------------------------
        # check_drift() sets the baseline from the first batch automatically.
        # Subsequent batches are compared via z-score per numeric feature.
        drift_result = drift_detector.check_drift(records, current_schema)

        if drift_result.drift_detected:
            DISTRIBUTION_DRIFT_DETECTED.set(1)
            drifted = list(drift_result.drifted_features.keys())
            logger.warning("Distribution drift detected in features: %s", drifted)
            send_slack_alert(
                f":chart_with_upwards_trend: *[MLOps Ingestion]* Distribution drift detected!\n"
                f"*Drifted features:* {drifted}\n"
                f"Model predictions may be degraded."
            )
        else:
            # Explicitly reset gauge to 0 — do not leave it latched from a
            # previous batch; Grafana must always show the *current* state.
            DISTRIBUTION_DRIFT_DETECTED.set(0)
            logger.info("Drift check passed: no drift detected across %d features.", len(current_schema))

        # ------------------------------------------------------------------
        # Step 3 — Persist batch to immutable Parquet file
        # ------------------------------------------------------------------
        save_batch(
            records=records,
            schema=current_schema,
            schema_version=schema_version,
            drift_detected=drift_result.drift_detected,
            schema_changed=schema_changed,
        )

        # Update Prometheus record counter and local accumulator
        RECORDS_PROCESSED_TOTAL.inc(batch_size)
        new_records_since_retrain += batch_size

        logger.info(
            "Cumulative storage: %d total records | %d new since last retrain.",
            count_stored_records(), new_records_since_retrain,
        )

        # ------------------------------------------------------------------
        # Step 4 — Retraining trigger evaluation (3 conditions, priority order)
        # ------------------------------------------------------------------
        # Priority 1: Schema change  — feature pipeline must be rebuilt.
        # Priority 2: Drift detected — model may be stale on new distribution.
        # Priority 3: Volume trigger — enough fresh data for a periodic refresh.
        retrain_reason: Optional[str] = None

        if schema_changed:
            retrain_reason = (
                f"Schema change detected — feature set updated to v{schema_version}. "
                f"Added: {schema_report.added}, Removed: {schema_report.removed}."
            )
        elif drift_result.drift_detected:
            retrain_reason = (
                f"Distribution drift detected in features: "
                f"{list(drift_result.drifted_features.keys())}."
            )
        elif new_records_since_retrain >= MIN_RETRAIN_RECORDS:
            retrain_reason = (
                f"Accumulated {new_records_since_retrain} new records "
                f"(threshold: {MIN_RETRAIN_RECORDS})."
            )

        if retrain_reason:
            trigger_retraining(retrain_reason)
            new_records_since_retrain = 0   # Reset counter to avoid immediate re-fire

        # ------------------------------------------------------------------
        # Step 5 — Wait before next poll
        # ------------------------------------------------------------------
        logger.info("Sleeping %d seconds before next poll cycle.", POLL_INTERVAL)
        time.sleep(POLL_INTERVAL)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        run_ingestion_loop()
    except KeyboardInterrupt:
        logger.info("Ingestion service stopped by user (KeyboardInterrupt).")
    except Exception as exc:
        logger.critical(
            "Fatal unhandled exception in ingestion loop: %s", exc, exc_info=True
        )
        sys.exit(1)