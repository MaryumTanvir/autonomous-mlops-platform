"""
test_drift.py
-------------
Unit tests for drift_detector.py.

Tests verify:
  - Baseline establishment from first batch
  - No drift when distribution is stable
  - Drift detection when mean shift exceeds z-score threshold
  - Behaviour with small batches (below MIN_RECORDS_FOR_DETECTION)
  - Behaviour with non-numeric (categorical) columns
  - Baseline reset and re-establishment
  - The standalone detect_drift_between() convenience function
"""

import sys
from pathlib import Path

import pytest

# Allow running pytest from the project root
sys.path.insert(0, str(Path(__file__).parent.parent / "ingestion"))

from ingestion.drift_detector import (
    DEFAULT_DRIFT_THRESHOLD,
    MIN_RECORDS_FOR_DETECTION,
    DriftDetector,
    DriftResult,
    FeatureStats,
    detect_drift_between,
    _compute_stats,
    _extract_column,
)


# ---------------------------------------------------------------------------
# Fixtures — reusable record sets
# ---------------------------------------------------------------------------

def _make_records(n: int, mean: float = 0.0, std: float = 1.0) -> list[dict]:
    """
    Generate n records with a single numeric feature 'x' drawn from a
    deterministic pattern (not truly random, but sufficient for unit tests).
    mean and std parameterise the simulated distribution.
    """
    import math
    records = []
    for i in range(n):
        # Deterministic values spaced around `mean` with approximate `std`
        value = mean + std * math.sin(i * 0.5)
        records.append({"x": value, "label": 0})
    return records


STABLE_SCHEMA = ["x", "label"]


# ---------------------------------------------------------------------------
# _compute_stats helper tests
# ---------------------------------------------------------------------------

class TestComputeStats:
    def test_returns_none_for_empty_list(self):
        assert _compute_stats([]) is None

    def test_returns_none_for_single_value(self):
        assert _compute_stats([42.0]) is None

    def test_correct_mean_and_std(self):
        values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        stats = _compute_stats(values)
        assert stats is not None
        assert abs(stats.mean - 5.0) < 1e-6
        assert abs(stats.std - 2.0) < 1e-6
        assert stats.count == 8

    def test_filters_none_values(self):
        values = [1.0, None, 3.0]  # type: ignore[list-item]
        stats = _compute_stats(values)
        assert stats is not None
        assert stats.count == 2

    def test_filters_nan_values(self):
        import math
        values = [1.0, float("nan"), 3.0]
        stats = _compute_stats(values)
        assert stats is not None
        assert stats.count == 2


# ---------------------------------------------------------------------------
# _extract_column helper tests
# ---------------------------------------------------------------------------

class TestExtractColumn:
    def test_extracts_numeric_values(self):
        records = [{"x": 1.0}, {"x": 2.0}, {"x": 3.0}]
        values = _extract_column(records, "x")
        assert values == [1.0, 2.0, 3.0]

    def test_skips_missing_feature(self):
        records = [{"x": 1.0}, {"y": 2.0}]
        values = _extract_column(records, "x")
        assert values == [1.0]  # second record has no "x"

    def test_skips_non_numeric(self):
        records = [{"x": "string"}, {"x": 2.0}]
        values = _extract_column(records, "x")
        assert values == [2.0]


# ---------------------------------------------------------------------------
# DriftDetector — baseline management
# ---------------------------------------------------------------------------

class TestDriftDetectorBaseline:
    def test_no_baseline_on_init(self):
        detector = DriftDetector()
        assert not detector.has_baseline()

    def test_baseline_set_after_update(self):
        detector = DriftDetector()
        records = _make_records(20)
        detector.update_baseline(records, STABLE_SCHEMA)
        assert detector.has_baseline()

    def test_baseline_not_set_for_small_batch(self):
        detector = DriftDetector()
        records = _make_records(MIN_RECORDS_FOR_DETECTION - 1)
        detector.update_baseline(records, STABLE_SCHEMA)
        assert not detector.has_baseline()

    def test_reset_clears_baseline(self):
        detector = DriftDetector()
        records = _make_records(20)
        detector.update_baseline(records, STABLE_SCHEMA)
        assert detector.has_baseline()
        detector.reset_baseline()
        assert not detector.has_baseline()


# ---------------------------------------------------------------------------
# DriftDetector — drift detection
# ---------------------------------------------------------------------------

class TestDriftDetection:
    def test_first_batch_sets_baseline_no_drift(self):
        """First call to check_drift should set baseline and return no drift."""
        detector = DriftDetector(threshold=2.0)
        records = _make_records(20, mean=0.0, std=1.0)
        result = detector.check_drift(records, STABLE_SCHEMA)
        assert isinstance(result, DriftResult)
        assert not result.drift_detected
        assert detector.has_baseline()

    def test_no_drift_on_stable_distribution(self):
        """Same distribution as baseline should not trigger drift."""
        detector = DriftDetector(threshold=2.0)
        baseline = _make_records(30, mean=0.0, std=1.0)
        detector.update_baseline(baseline, STABLE_SCHEMA)

        current = _make_records(30, mean=0.05, std=1.0)  # tiny shift, within threshold
        result = detector.check_drift(current, STABLE_SCHEMA)
        assert not result.drift_detected

    def test_drift_detected_on_large_mean_shift(self):
        """A large mean shift must trigger drift for feature 'x'."""
        detector = DriftDetector(threshold=2.0)
        # Baseline: x centred at 0, std ~1
        baseline = [{"x": float(i % 5 - 2), "label": 0} for i in range(50)]
        detector.update_baseline(baseline, STABLE_SCHEMA)

        # Current batch: x shifted to mean ~50 — z-score >> 2
        current = [{"x": 50.0 + (i % 3), "label": 0} for i in range(30)]
        result = detector.check_drift(current, STABLE_SCHEMA)
        assert result.drift_detected
        assert "x" in result.drifted_features

    def test_drifted_feature_contains_expected_keys(self):
        """Each drifted feature dict should carry the required metadata keys."""
        detector = DriftDetector(threshold=2.0)
        baseline = [{"x": float(i), "label": 0} for i in range(50)]
        detector.update_baseline(baseline, STABLE_SCHEMA)

        current = [{"x": 1000.0, "label": 0} for _ in range(30)]
        result = detector.check_drift(current, STABLE_SCHEMA)
        assert result.drift_detected
        drift_info = result.drifted_features["x"]
        for key in ("z_score", "baseline_mean", "baseline_std", "current_mean", "current_std"):
            assert key in drift_info, f"Missing key: {key}"

    def test_small_batch_skips_drift_detection(self):
        """Batches below MIN_RECORDS_FOR_DETECTION should not raise and return safely."""
        detector = DriftDetector(threshold=2.0)
        baseline = _make_records(30)
        detector.update_baseline(baseline, STABLE_SCHEMA)

        small = _make_records(MIN_RECORDS_FOR_DETECTION - 1)
        result = detector.check_drift(small, STABLE_SCHEMA)
        assert not result.drift_detected

    def test_non_numeric_feature_skipped_gracefully(self):
        """Categorical features should be silently skipped without raising."""
        schema = ["x", "category"]
        detector = DriftDetector(threshold=2.0)
        baseline = [{"x": float(i), "category": "A"} for i in range(30)]
        detector.update_baseline(baseline, schema)

        current = [{"x": float(i), "category": "B"} for i in range(30)]
        result = detector.check_drift(current, schema)
        # "category" should not appear in drifted_features
        assert "category" not in result.drifted_features

    def test_threshold_respected(self):
        """Drift should only fire if z-score exceeds the configured threshold."""
        # Use a very high threshold — no drift should be detected
        detector = DriftDetector(threshold=100.0)
        baseline = [{"x": float(i % 5), "label": 0} for i in range(50)]
        detector.update_baseline(baseline, STABLE_SCHEMA)

        current = [{"x": float(i % 5) + 1.0, "label": 0} for i in range(30)]
        result = detector.check_drift(current, STABLE_SCHEMA)
        assert not result.drift_detected


# ---------------------------------------------------------------------------
# Standalone detect_drift_between() function
# ---------------------------------------------------------------------------

class TestDetectDriftBetween:
    def test_no_drift_same_distribution(self):
        baseline = _make_records(30, mean=0.0, std=1.0)
        current = _make_records(30, mean=0.1, std=1.0)
        result = detect_drift_between(baseline, current, STABLE_SCHEMA, threshold=2.0)
        assert not result.drift_detected

    def test_drift_large_shift(self):
        baseline = [{"x": float(i % 5), "label": 0} for i in range(50)]
        current = [{"x": 100.0, "label": 0} for _ in range(30)]
        result = detect_drift_between(baseline, current, STABLE_SCHEMA, threshold=2.0)
        assert result.drift_detected

    def test_result_type_is_drift_result(self):
        baseline = _make_records(20)
        current = _make_records(20)
        result = detect_drift_between(baseline, current, STABLE_SCHEMA)
        assert isinstance(result, DriftResult)
