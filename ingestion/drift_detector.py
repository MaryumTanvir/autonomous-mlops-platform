"""
drift_detector.py
-----------------
Detects statistical distribution drift between a baseline and incoming data batches.

Strategy: compare per-feature mean and standard deviation of the current batch
against a stored baseline. If the z-score of the mean shift exceeds the configured
threshold, drift is flagged for that feature.

This module is intentionally stateless — it receives data as plain Python structures
and returns results, making it easy to unit-test in isolation.
"""

import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Threshold configuration
# ---------------------------------------------------------------------------

# Number of standard deviations away from baseline mean that triggers drift.
# A value of 2.0 corresponds roughly to the 95th percentile under a normal
# distribution, which is a reasonable default for production alerting.
DEFAULT_DRIFT_THRESHOLD = 2.0

# Minimum number of records required before drift detection is meaningful.
# Small batches produce unreliable statistics, so we skip detection below this.
MIN_RECORDS_FOR_DETECTION = 10


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------

class FeatureStats:
    """Holds the mean and standard deviation for a single numeric feature."""

    def __init__(self, mean: float, std: float, count: int):
        self.mean = mean
        self.std = std
        self.count = count

    def __repr__(self):
        return f"FeatureStats(mean={self.mean:.4f}, std={self.std:.4f}, count={self.count})"


class DriftResult:
    """Result of a single drift detection run."""

    def __init__(self):
        # True if ANY feature exceeded the drift threshold
        self.drift_detected: bool = False
        # Maps feature name -> drift details for features that drifted
        self.drifted_features: dict[str, dict] = {}
        # Maps feature name -> computed stats for the current batch
        self.current_stats: dict[str, FeatureStats] = {}
        # Informational messages for logging
        self.messages: list[str] = []

    def __repr__(self):
        return (
            f"DriftResult(drift_detected={self.drift_detected}, "
            f"drifted_features={list(self.drifted_features.keys())})"
        )


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _compute_stats(values: list[float]) -> Optional[FeatureStats]:
    """
    Compute mean and population standard deviation for a list of numeric values.
    Returns None if the list is empty or contains no finite numbers.
    """
    # Filter to finite numbers only — API data may contain None or NaN
    clean = [v for v in values if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]

    if len(clean) < 2:
        # Need at least 2 points for a meaningful std
        return None

    n = len(clean)
    mean = sum(clean) / n
    variance = sum((x - mean) ** 2 for x in clean) / n
    std = math.sqrt(variance)

    return FeatureStats(mean=mean, std=std, count=n)


def _extract_column(records: list[dict], feature: str) -> list[float]:
    """
    Pull all values for a given feature name out of a list of record dicts.
    Non-numeric values are silently skipped — schema validation is handled
    separately in ingestion.py.
    """
    values = []
    for record in records:
        val = record.get(feature)
        if isinstance(val, (int, float)) and math.isfinite(val):
            values.append(float(val))
    return values


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class DriftDetector:
    """
    Stateful drift detector that maintains a baseline and compares new batches
    against it.

    Usage:
        detector = DriftDetector(threshold=2.0)
        detector.update_baseline(initial_records, schema)
        result = detector.check_drift(new_records, schema)
    """

    def __init__(self, threshold: float = DEFAULT_DRIFT_THRESHOLD):
        # The z-score threshold above which a feature is considered drifted
        self.threshold = threshold

        # Baseline statistics per feature, set from the first successful batch
        self._baseline: dict[str, FeatureStats] = {}

        # Whether a baseline has been established yet
        self._baseline_ready: bool = False

    # ------------------------------------------------------------------
    # Baseline management
    # ------------------------------------------------------------------

    def update_baseline(self, records: list[dict], schema: list[str]) -> None:
        """
        Compute and store baseline statistics from a batch of records.
        Called once on the first successful ingestion, and again after each
        confirmed retraining so the baseline reflects the new distribution.
        """
        if len(records) < MIN_RECORDS_FOR_DETECTION:
            logger.warning(
                "Baseline update skipped: only %d records available, need at least %d.",
                len(records), MIN_RECORDS_FOR_DETECTION
            )
            return

        new_baseline: dict[str, FeatureStats] = {}

        for feature in schema:
            values = _extract_column(records, feature)
            stats = _compute_stats(values)
            if stats is not None:
                new_baseline[feature] = stats
                logger.debug("Baseline set for '%s': %s", feature, stats)
            else:
                logger.debug("Skipping non-numeric or sparse feature '%s' for baseline.", feature)

        self._baseline = new_baseline
        self._baseline_ready = True
        logger.info("Baseline updated with %d records across %d numeric features.", len(records), len(new_baseline))

    def has_baseline(self) -> bool:
        """Return True once a baseline has been established."""
        return self._baseline_ready

    def reset_baseline(self) -> None:
        """
        Clear the baseline, e.g. after a schema change where the old baseline
        is no longer comparable to the new feature set.
        """
        self._baseline = {}
        self._baseline_ready = False
        logger.info("Drift baseline has been reset due to schema change.")

    # ------------------------------------------------------------------
    # Drift detection
    # ------------------------------------------------------------------

    def check_drift(self, records: list[dict], schema: list[str]) -> DriftResult:
        """
        Compare the distribution of incoming records against the stored baseline.

        Algorithm (per numeric feature):
          1. Compute current batch mean (mu_curr) and std (sigma_curr).
          2. If baseline std == 0, fall back to checking absolute mean difference.
          3. Compute z = |mu_curr - mu_baseline| / sigma_baseline.
          4. If z > threshold, flag the feature as drifted.

        Returns a DriftResult describing what was found.
        """
        result = DriftResult()

        if not self._baseline_ready:
            # No baseline yet — record the current batch as baseline and return
            logger.info("No baseline established yet. Setting current batch as baseline.")
            self.update_baseline(records, schema)
            result.messages.append("Baseline established from current batch; no drift check performed.")
            return result

        if len(records) < MIN_RECORDS_FOR_DETECTION:
            logger.info(
                "Drift check skipped: batch has only %d records (minimum %d).",
                len(records), MIN_RECORDS_FOR_DETECTION
            )
            result.messages.append("Batch too small for drift detection.")
            return result

        for feature in schema:
            # Only check features that exist in the baseline
            if feature not in self._baseline:
                continue

            baseline_stats = self._baseline[feature]
            current_values = _extract_column(records, feature)
            current_stats = _compute_stats(current_values)

            if current_stats is None:
                # Feature present in schema but has no numeric data in this batch
                logger.debug("No numeric data for feature '%s' in current batch.", feature)
                continue

            result.current_stats[feature] = current_stats

            # Compute the z-score of the mean shift relative to baseline std.
            # When baseline std is 0 (constant feature), we compare absolute
            # deviation from baseline mean instead.
            if baseline_stats.std > 1e-9:
                z_score = abs(current_stats.mean - baseline_stats.mean) / baseline_stats.std
            else:
                # Constant feature in baseline: any mean change counts as drift
                z_score = abs(current_stats.mean - baseline_stats.mean)

            if z_score > self.threshold:
                result.drift_detected = True
                result.drifted_features[feature] = {
                    "z_score": round(z_score, 4),
                    "baseline_mean": round(baseline_stats.mean, 4),
                    "baseline_std": round(baseline_stats.std, 4),
                    "current_mean": round(current_stats.mean, 4),
                    "current_std": round(current_stats.std, 4),
                }
                logger.warning(
                    "Drift detected in feature '%s': z=%.3f (threshold=%.1f). "
                    "Baseline mean=%.4f, current mean=%.4f.",
                    feature, z_score, self.threshold,
                    baseline_stats.mean, current_stats.mean
                )
                result.messages.append(
                    f"Feature '{feature}' drifted (z={z_score:.3f} > threshold={self.threshold})."
                )
            else:
                logger.debug(
                    "Feature '%s' within bounds: z=%.3f (threshold=%.1f).",
                    feature, z_score, self.threshold
                )

        if not result.drift_detected:
            result.messages.append("No drift detected in current batch.")
            logger.info("Drift check complete: no drift detected across %d features.", len(schema))
        else:
            logger.warning(
                "Drift check complete: %d feature(s) drifted — %s.",
                len(result.drifted_features),
                list(result.drifted_features.keys())
            )

        return result


# ---------------------------------------------------------------------------
# Standalone helper — useful for one-shot checks without maintaining state
# ---------------------------------------------------------------------------

def detect_drift_between(
    baseline_records: list[dict],
    current_records: list[dict],
    schema: list[str],
    threshold: float = DEFAULT_DRIFT_THRESHOLD,
) -> DriftResult:
    """
    Convenience function: creates a temporary DriftDetector, sets the baseline
    from baseline_records, and immediately checks current_records.
    Useful in unit tests and one-off scripts.
    """
    detector = DriftDetector(threshold=threshold)
    detector.update_baseline(baseline_records, schema)
    return detector.check_drift(current_records, schema)