"""
test_schema.py
--------------
Unit tests for schema_monitor.py.

Tests cover:
  - compare_schemas() pure comparison logic
  - schemas_are_equal() equality utility
  - SchemaMonitor.process_new_schema() — first batch, no change, add, remove
  - Schema registry persistence (version numbering, file creation)
  - SchemaMonitor state restoration from on-disk registry
  - History/accessors
"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

# Allow running pytest from the project root
sys.path.insert(0, str(Path(__file__).parent.parent / "ingestion"))

from ingestion.schema_monitor import (
    SchemaChangeReport,
    SchemaMonitor,
    compare_schemas,
    find_schema_version,
    get_latest_schema_version,
    load_all_registered_schemas,
    reconstruct_schema_at_version,
    register_schema,
    schemas_are_equal,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_registry(tmp_path: Path) -> Path:
    """Provide a fresh temporary schema registry directory for each test."""
    registry = tmp_path / "schema_registry"
    registry.mkdir()
    return registry


@pytest.fixture
def monitor(tmp_path: Path) -> SchemaMonitor:
    """Provide a fresh SchemaMonitor backed by a temporary registry."""
    registry = tmp_path / "schema_registry"
    registry.mkdir()
    return SchemaMonitor(schema_registry_dir=registry)


# ---------------------------------------------------------------------------
# compare_schemas() — pure function tests
# ---------------------------------------------------------------------------

class TestCompareSchemas:
    def test_no_change_returns_empty_lists(self):
        report = compare_schemas(["a", "b", "c"], ["a", "b", "c"])
        assert report.added == []
        assert report.removed == []
        assert not report.changed

    def test_feature_added(self):
        report = compare_schemas(["a", "b"], ["a", "b", "c"])
        assert report.added == ["c"]
        assert report.removed == []
        assert report.changed

    def test_feature_removed(self):
        report = compare_schemas(["a", "b", "c"], ["a", "b"])
        assert report.added == []
        assert report.removed == ["c"]
        assert report.changed

    def test_feature_added_and_removed_simultaneously(self):
        report = compare_schemas(["a", "b"], ["b", "c"])
        assert report.added == ["c"]
        assert report.removed == ["a"]
        assert report.changed

    def test_order_independent(self):
        """Schema comparison must ignore field order."""
        report = compare_schemas(["b", "a"], ["a", "b"])
        assert not report.changed

    def test_results_are_sorted(self):
        """Added and removed lists must be sorted for deterministic output."""
        report = compare_schemas(["z", "y", "x"], ["z", "w", "v"])
        assert report.added == sorted(report.added)
        assert report.removed == sorted(report.removed)

    def test_empty_previous_schema(self):
        """First batch: all features are 'added' vs empty previous schema."""
        report = compare_schemas([], ["a", "b"])
        assert report.added == ["a", "b"]
        assert report.removed == []


# ---------------------------------------------------------------------------
# schemas_are_equal() tests
# ---------------------------------------------------------------------------

class TestSchemasAreEqual:
    def test_same_schemas_equal(self):
        assert schemas_are_equal(["a", "b"], ["a", "b"])

    def test_different_order_equal(self):
        assert schemas_are_equal(["b", "a"], ["a", "b"])

    def test_different_content_not_equal(self):
        assert not schemas_are_equal(["a", "b"], ["a", "c"])

    def test_different_length_not_equal(self):
        assert not schemas_are_equal(["a"], ["a", "b"])

    def test_empty_schemas_equal(self):
        assert schemas_are_equal([], [])


# ---------------------------------------------------------------------------
# Schema registry utility functions
# ---------------------------------------------------------------------------

class TestSchemaRegistry:
    def test_register_schema_creates_file(self, tmp_registry: Path):
        register_schema(["a", "b"], tmp_registry, next_version=1)
        assert (tmp_registry / "schema_v1.json").exists()

    def test_registered_schema_file_content(self, tmp_registry: Path):
        register_schema(["x", "y"], tmp_registry, next_version=1)
        with open(tmp_registry / "schema_v1.json") as f:
            record = json.load(f)
        assert record["version"] == 1
        assert set(record["features"]) == {"x", "y"}
        assert "registered_at" in record

    def test_find_schema_version_returns_none_if_not_found(self, tmp_registry: Path):
        assert find_schema_version(["a", "b"], tmp_registry) is None

    def test_find_schema_version_returns_version_if_found(self, tmp_registry: Path):
        register_schema(["a", "b"], tmp_registry, next_version=1)
        assert find_schema_version(["a", "b"], tmp_registry) == 1

    def test_find_schema_version_order_independent(self, tmp_registry: Path):
        register_schema(["a", "b"], tmp_registry, next_version=1)
        # Look up with reversed order — should still find v1
        assert find_schema_version(["b", "a"], tmp_registry) == 1

    def test_get_latest_schema_version_empty_registry(self, tmp_registry: Path):
        assert get_latest_schema_version(tmp_registry) == 0

    def test_get_latest_schema_version(self, tmp_registry: Path):
        register_schema(["a"], tmp_registry, next_version=1)
        register_schema(["a", "b"], tmp_registry, next_version=2)
        assert get_latest_schema_version(tmp_registry) == 2

    def test_load_all_registered_schemas_sorted_by_version(self, tmp_registry: Path):
        register_schema(["z"], tmp_registry, next_version=2)
        register_schema(["a"], tmp_registry, next_version=1)
        schemas = load_all_registered_schemas(tmp_registry)
        versions = [s["version"] for s in schemas]
        assert versions == sorted(versions)

    def test_reconstruct_schema_at_version(self, tmp_registry: Path):
        register_schema(["x", "y"], tmp_registry, next_version=3)
        features = reconstruct_schema_at_version(3, tmp_registry)
        assert set(features) == {"x", "y"}

    def test_reconstruct_nonexistent_version_returns_none(self, tmp_registry: Path):
        assert reconstruct_schema_at_version(99, tmp_registry) is None


# ---------------------------------------------------------------------------
# SchemaMonitor — stateful tests
# ---------------------------------------------------------------------------

class TestSchemaMonitor:
    def test_initial_state(self, monitor: SchemaMonitor):
        assert monitor.current_schema == []
        assert monitor.current_version is None
        assert monitor.total_changes == 0

    def test_first_batch_no_change(self, monitor: SchemaMonitor):
        report = monitor.process_new_schema(["a", "b"])
        # First batch has no "previous" schema — but since previous is empty
        # and we compare against empty, "a" and "b" appear as added.
        # However, total_changes should be 1 because it IS a change from empty.
        assert monitor.current_version == 1
        assert set(monitor.current_schema) == {"a", "b"}

    def test_same_schema_no_increment(self, monitor: SchemaMonitor):
        monitor.process_new_schema(["a", "b"])
        monitor.process_new_schema(["a", "b"])
        assert monitor.current_version == 1     # Still v1
        # total_changes includes the first-batch "change" from empty schema
        assert monitor.total_changes == 1

    def test_feature_added_increments_version(self, monitor: SchemaMonitor):
        monitor.process_new_schema(["a", "b"])
        report = monitor.process_new_schema(["a", "b", "c"])
        assert report.changed
        assert "c" in report.added
        assert monitor.current_version == 2

    def test_feature_removed_increments_version(self, monitor: SchemaMonitor):
        monitor.process_new_schema(["a", "b", "c"])
        report = monitor.process_new_schema(["a", "b"])
        assert report.changed
        assert "c" in report.removed
        assert monitor.current_version == 2

    def test_report_carries_version_info(self, monitor: SchemaMonitor):
        monitor.process_new_schema(["a", "b"])
        report = monitor.process_new_schema(["a", "b", "c"])
        assert report.previous_version == 1
        assert report.current_version == 2

    def test_schema_history_grows(self, monitor: SchemaMonitor):
        monitor.process_new_schema(["a"])
        monitor.process_new_schema(["a", "b"])
        history = monitor.schema_history()
        assert len(history) == 2
        assert history[0]["version"] == 1
        assert history[1]["version"] == 2

    def test_monitor_restores_from_registry(self, tmp_path: Path):
        """A restarted monitor should restore the latest schema from disk."""
        registry = tmp_path / "schema_registry"
        registry.mkdir()

        # First monitor instance — writes v1 to disk
        m1 = SchemaMonitor(schema_registry_dir=registry)
        m1.process_new_schema(["x", "y"])

        # Second monitor instance — should restore v1 from disk
        m2 = SchemaMonitor(schema_registry_dir=registry)
        assert m2.current_version == 1
        assert set(m2.current_schema) == {"x", "y"}

    def test_schema_change_report_summary(self):
        report = SchemaChangeReport(
            added=["new_feat"],
            removed=["old_feat"],
            previous_version=1,
            current_version=2,
        )
        summary = report.summary()
        assert "new_feat" in summary
        assert "old_feat" in summary
        assert "v1" in summary
        assert "v2" in summary

    def test_unchanged_report_summary(self):
        report = SchemaChangeReport()
        assert "No schema change" in report.summary()
