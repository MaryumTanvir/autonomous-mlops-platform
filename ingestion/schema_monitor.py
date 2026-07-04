"""
schema_monitor.py
-----------------
Manages schema state across ingestion batches and exposes utilities for:
  - Detecting additions and removals between two schema snapshots.
  - Generating human-readable change reports.
  - Persisting a local schema registry so historical schemas can be
    reconstructed without re-reading Parquet files.
  - Providing a stateful SchemaMonitor class that tracks the "live" schema
    across the ingestion loop.

Design decision — why a separate module?
    ingestion.py is already responsible for API polling, storage, and
    orchestration. Extracting schema logic here respects the Single
    Responsibility Principle and makes the schema logic independently
    testable (see tests/test_schema.py).

No Prometheus counters are defined here. Counters are defined once in
ingestion.py and passed in as arguments or incremented by the caller.
Keeping metrics out of this module avoids double-registration errors when
tests import both files in the same process.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SchemaChangeReport:
    """
    Captures the outcome of a single schema comparison.

    Attributes
    ----------
    added : list[str]
        Feature names that appear in current_schema but not in previous_schema.
    removed : list[str]
        Feature names that appear in previous_schema but not in current_schema.
    previous_version : int or None
        Registry version of the previous schema (None if no previous schema).
    current_version : int or None
        Registry version of the current schema (None if not yet registered).
    changed : bool
        Convenience property — True when any adds or removes occurred.
    """
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    previous_version: Optional[int] = None
    current_version: Optional[int] = None

    @property
    def changed(self) -> bool:
        """Return True if at least one feature was added or removed."""
        return bool(self.added or self.removed)

    def summary(self) -> str:
        """Return a single-line human-readable summary of the change report."""
        if not self.changed:
            return "No schema change detected."
        parts: list[str] = []
        if self.added:
            parts.append(f"added={self.added}")
        if self.removed:
            parts.append(f"removed={self.removed}")
        return f"Schema changed (v{self.previous_version} -> v{self.current_version}): " + ", ".join(parts)


# ---------------------------------------------------------------------------
# Pure comparison utilities (stateless — safe to call from anywhere)
# ---------------------------------------------------------------------------

def compare_schemas(
    previous: list[str],
    current: list[str],
) -> SchemaChangeReport:
    """
    Compare two schema snapshots and return a SchemaChangeReport.

    The comparison is order-independent — [\"a\", \"b\"] and [\"b\", \"a\"] are
    considered the same schema because JSON field order is not meaningful.
    Results are sorted for deterministic output (critical for reproducible
    unit tests).

    Parameters
    ----------
    previous : list[str]
        Feature names from the last accepted batch (may be empty on first run).
    current : list[str]
        Feature names from the incoming batch.

    Returns
    -------
    SchemaChangeReport
        Populated with added/removed lists. Version fields left as None here;
        the caller fills them in after registry lookup.
    """
    prev_set = set(previous)
    curr_set = set(current)

    # Set arithmetic: what's new vs what's gone
    added = sorted(curr_set - prev_set)
    removed = sorted(prev_set - curr_set)

    report = SchemaChangeReport(added=added, removed=removed)

    if report.changed:
        logger.debug(
            "Schema diff — added: %s | removed: %s", added, removed
        )
    else:
        logger.debug("Schema comparison: no change (features=%s).", sorted(current))

    return report


def schemas_are_equal(schema_a: list[str], schema_b: list[str]) -> bool:
    """
    Return True if both schemas contain exactly the same feature names,
    regardless of order.

    Used by the schema registry to avoid re-registering the same schema
    under a new version number.
    """
    return sorted(schema_a) == sorted(schema_b)


# ---------------------------------------------------------------------------
# Schema registry utilities (reads/writes JSON files in schema_registry_dir)
# ---------------------------------------------------------------------------

def load_all_registered_schemas(schema_registry_dir: Path) -> list[dict]:
    """
    Return all registered schemas sorted by version number (ascending).

    Each entry in the returned list is a dict with keys:
        version       : int   — monotonically increasing version number
        features      : list  — feature names at registration time
        registered_at : str   — ISO-8601 UTC timestamp

    Returns an empty list if the directory is empty or does not exist.
    """
    if not schema_registry_dir.exists():
        return []

    schemas: list[dict] = []
    for registry_file in sorted(schema_registry_dir.glob("schema_v*.json")):
        try:
            with open(registry_file, "r", encoding="utf-8") as f:
                schemas.append(json.load(f))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Failed to read schema registry file %s: %s", registry_file, exc
            )
    return schemas


def find_schema_version(
    schema: list[str],
    schema_registry_dir: Path,
) -> Optional[int]:
    """
    Search the registry for a schema that matches the given feature list.
    Returns the version number if found, or None if the schema is new.

    Comparison is order-independent (sorted set comparison).
    """
    for registered in load_all_registered_schemas(schema_registry_dir):
        if schemas_are_equal(registered.get("features", []), schema):
            return registered["version"]
    return None


def register_schema(
    schema: list[str],
    schema_registry_dir: Path,
    next_version: int,
) -> dict:
    """
    Persist a new schema to the registry directory and return the record.

    File name: schema_v<version>.json
    The file stores the version, feature list, and registration timestamp so
    the schema at any point in time can be reconstructed without touching the
    Parquet data files.

    Parameters
    ----------
    schema : list[str]
        Feature names for the new schema version.
    schema_registry_dir : Path
        Directory where schema JSON files are stored.
    next_version : int
        The version number to assign to this schema.

    Returns
    -------
    dict
        The schema record that was written to disk.
    """
    schema_registry_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "version": next_version,
        "features": schema,                            # Preserve original order for auditability
        "features_sorted": sorted(schema),             # Sorted copy for fast equality checks
        "feature_count": len(schema),
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }

    registry_path = schema_registry_dir / f"schema_v{next_version}.json"
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    logger.info(
        "Registered new schema v%d with %d features: %s",
        next_version, len(schema), schema,
    )
    return record


def get_latest_schema_version(schema_registry_dir: Path) -> int:
    """
    Return the highest schema version currently in the registry.
    Returns 0 when no schemas have been registered yet (allows callers
    to derive next_version = get_latest_schema_version(...) + 1).
    """
    registered = load_all_registered_schemas(schema_registry_dir)
    if not registered:
        return 0
    return max(r["version"] for r in registered)


def reconstruct_schema_at_version(
    version: int,
    schema_registry_dir: Path,
) -> Optional[list[str]]:
    """
    Return the feature list for a specific historical schema version.
    Returns None if the version does not exist in the registry.

    Useful for reproducing old training runs or debugging ingestion history.
    """
    registry_path = schema_registry_dir / f"schema_v{version}.json"
    if not registry_path.exists():
        logger.warning("Schema version %d not found in registry.", version)
        return None

    try:
        with open(registry_path, "r", encoding="utf-8") as f:
            record = json.load(f)
        return record.get("features", [])
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Failed to load schema v%d from registry: %s", version, exc)
        return None


# ---------------------------------------------------------------------------
# Stateful schema monitor — tracks the live schema across the polling loop
# ---------------------------------------------------------------------------

class SchemaMonitor:
    """
    Maintains the current and previous schema across polling iterations.

    The monitor is intentionally lightweight: it delegates all file I/O to
    the functions above so it remains easy to unit-test by injecting a
    temporary directory.

    Typical lifecycle:
        monitor = SchemaMonitor(schema_registry_dir=Path("data/schema_registry"))
        ...
        for each batch:
            report = monitor.process_new_schema(batch["schema"])
            if report.changed:
                # fire metrics, send Slack, reset drift baseline, etc.

    State carried across iterations:
        _current_schema   : The last schema that was accepted (may differ
                            from the registry if the monitor was restarted).
        _current_version  : The registry version of _current_schema.
        _total_changes    : Running count of schema transitions observed.
    """

    def __init__(self, schema_registry_dir: Path) -> None:
        self._schema_registry_dir = schema_registry_dir
        self._current_schema: list[str] = []       # Empty until first batch
        self._current_version: Optional[int] = None
        self._total_changes: int = 0

        # On startup, load the most recent schema version from the registry
        # so restarts don't lose state. If the registry is empty, we start
        # fresh — the first batch will establish v1.
        self._restore_from_registry()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _restore_from_registry(self) -> None:
        """
        Attempt to restore the last known schema from the on-disk registry.
        Called once at __init__. Allows the monitor to pick up where it left
        off after a process restart without re-reading all Parquet files.
        """
        latest_version = get_latest_schema_version(self._schema_registry_dir)
        if latest_version > 0:
            features = reconstruct_schema_at_version(
                latest_version, self._schema_registry_dir
            )
            if features is not None:
                self._current_schema = features
                self._current_version = latest_version
                logger.info(
                    "SchemaMonitor restored from registry: v%d (%d features).",
                    latest_version, len(features),
                )
            else:
                logger.warning(
                    "SchemaMonitor: could not restore v%d from registry.", latest_version
                )
        else:
            logger.info("SchemaMonitor: no prior schema in registry — starting fresh.")

    def _register_new_version(self, schema: list[str]) -> int:
        """
        Assign the next version number and persist the schema to the registry.
        Returns the new version number.
        """
        latest = get_latest_schema_version(self._schema_registry_dir)
        next_version = latest + 1
        register_schema(schema, self._schema_registry_dir, next_version)
        return next_version

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_new_schema(self, incoming_schema: list[str]) -> SchemaChangeReport:
        """
        Compare the incoming schema against the current known schema, register
        it if new, and update internal state.

        This is the main entry point called once per polling iteration.

        Returns a SchemaChangeReport. Callers should check report.changed to
        decide whether to fire Prometheus counters, reset the drift baseline,
        or trigger retraining.
        """
        # Check whether the incoming schema is already in the registry
        existing_version = find_schema_version(
            incoming_schema, self._schema_registry_dir
        )

        if existing_version is None:
            # This is a genuinely new schema — register it
            new_version = self._register_new_version(incoming_schema)
        else:
            new_version = existing_version

        # Compute the diff against whatever schema we were tracking before
        report = compare_schemas(self._current_schema, incoming_schema)
        report.previous_version = self._current_version
        report.current_version = new_version

        if report.changed:
            self._total_changes += 1
            logger.warning(
                "Schema change #%d detected: %s",
                self._total_changes, report.summary(),
            )
        elif not self._current_schema:
            # First batch ever — log the initial schema
            logger.info(
                "Initial schema established as v%d (%d features): %s",
                new_version, len(incoming_schema), incoming_schema,
            )

        # Advance state regardless of whether a change occurred
        self._current_schema = incoming_schema
        self._current_version = new_version

        return report

    # ------------------------------------------------------------------
    # Accessors (useful for testing and diagnostic endpoints)
    # ------------------------------------------------------------------

    @property
    def current_schema(self) -> list[str]:
        """Return the most recently accepted schema."""
        return list(self._current_schema)   # Return a copy — avoid external mutation

    @property
    def current_version(self) -> Optional[int]:
        """Return the registry version of the current schema."""
        return self._current_version

    @property
    def total_changes(self) -> int:
        """Return the number of schema transitions observed since startup."""
        return self._total_changes

    def schema_history(self) -> list[dict]:
        """
        Return a list of all registered schema versions from the on-disk registry,
        sorted by version number (ascending).

        Useful for building an audit trail or a /schema-history diagnostic endpoint.
        """
        return load_all_registered_schemas(self._schema_registry_dir)

    def __repr__(self) -> str:
        return (
            f"SchemaMonitor("
            f"current_version={self._current_version}, "
            f"feature_count={len(self._current_schema)}, "
            f"total_changes={self._total_changes})"
        )
