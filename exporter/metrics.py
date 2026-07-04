"""
metrics.py
----------
Centralized Prometheus metrics definitions for the entire MLOps project.

This module acts as the SINGLE source of truth for all Prometheus metrics.
Centralizing metrics prevents duplicate timeseries errors, ensures consistency
across microservices, and simplifies Grafana dashboard integration.

These metrics track:
- Ingestion data volumes
- Model performance & lifecycle
- Data drift and schema evolution
- API health and latency
"""

# Final metrics file

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# ML Model Metrics
# ---------------------------------------------------------------------------

# What it tracks: The validation accuracy of the currently active model.
# Why it matters: A core KPI for the ML system. If this drops below the target threshold,
# retraining should be triggered. Alerts can be set on this value dropping.
MODEL_ACCURACY = Gauge(
    "model_accuracy",
    "Validation accuracy of the currently active model."
)

# What it tracks: The total number of times model retraining has been triggered.
# Why it matters: High retraining frequency might indicate unstable data distributions
# or an overly sensitive retraining trigger.
RETRAIN_COUNT_TOTAL = Counter(
    "retrain_count_total",
    "Total number of times model retraining has been triggered."
)

# ---------------------------------------------------------------------------
# Data Ingestion & Quality Metrics
# ---------------------------------------------------------------------------

# What it tracks: The total volume of records successfully ingested.
# Why it matters: Ensures the data pipeline is actively processing data.
# A flatlining counter indicates a silent pipeline failure.
RECORDS_PROCESSED_TOTAL = Counter(
    "records_processed_total",
    "Total number of records ingested from the upstream API."
)

# What it tracks: Whether distribution drift was detected in the most recent batch.
# Why it matters: 1 indicates drift, 0 indicates healthy distributions.
# This gauge is used to trigger retraining and alert the data science team.
DISTRIBUTION_DRIFT_DETECTED = Gauge(
    "distribution_drift_detected",
    "1 if distribution drift was detected in the most recent batch, 0 otherwise."
)

# What it tracks: Number of times a new feature appeared in the upstream schema.
# Why it matters: Schema evolution can break downstream models if unhandled.
FEATURE_ADDED = Counter(
    "feature_added",
    "Number of features added to the upstream schema since process start."
)

# What it tracks: Number of times a feature disappeared from the upstream schema.
# Why it matters: Missing features will break model inference if not caught during ingestion.
FEATURE_REMOVED = Counter(
    "feature_removed",
    "Number of features removed from the upstream schema since process start."
)

# What it tracks: Number of times the upstream API was unavailable (e.g. HTTP 503).
# Why it matters: Measures the reliability of the external data source.
DATALAKE_UNAVAILABLE = Counter(
    "datalake_unavailable",
    "Number of times the upstream datalake endpoint returned HTTP 503."
)

# ---------------------------------------------------------------------------
# Inference API Metrics
# ---------------------------------------------------------------------------

# What it tracks: The latency (in seconds) of inference requests.
# Why it matters: Real-time APIs must respond quickly. Histograms allow us to
# measure P95/P99 latencies to ensure SLA compliance.
RESPONSE_DELAY_SECONDS = Histogram(
    "response_delay_seconds",
    "Latency of prediction requests in seconds."
)

# What it tracks: Total number of prediction requests received.
# Why it matters: Measures API throughput and load.
PREDICTION_REQUESTS_TOTAL = Counter(
    "prediction_requests_total",
    "Total number of prediction requests served."
)

# What it tracks: Total number of failed prediction requests.
# Why it matters: Used to calculate API error rates (errors / total requests).
PREDICTION_ERRORS_TOTAL = Counter(
    "prediction_errors_total",
    "Total number of prediction requests that resulted in errors."
)