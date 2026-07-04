
---
# MLOps Project — Part 1: Data Ingestion & Schema Monitoring
  
---

## Overview

Part 1 implements a **production-grade data ingestion and monitoring subsystem** that continuously polls a live HTTP API endpoint (`http://149.40.228.124:6500/records`). The API intentionally:

- **Changes its schema over time** — features are added and removed to simulate real-world data evolution.
- **Returns HTTP 503 errors** — simulating transient data source unavailability.

The system must detect these changes, store data safely, alert stakeholders, expose metrics, and signal when the ML model needs retraining — all without manual intervention.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  Ingestion Service (Python)                  │
│                                                             │
│  ┌─────────────┐   poll every N secs   ┌──────────────────┐│
│  │ fetch_batch │ ─────────────────────► │ API /records     ││
│  └──────┬──────┘   HTTP GET            └──────────────────┘│
│         │ HTTP 200                                          │
│         ▼                                                   │
│  ┌──────────────┐   ┌───────────────┐   ┌───────────────┐  │
│  │SchemaMonitor │   │ DriftDetector │   │ save_batch()  │  │
│  │  (schema     │   │ (z-score per  │   │ (Parquet +    │  │
│  │  registry)   │   │  feature)     │   │  manifest)    │  │
│  └──────┬───────┘   └──────┬────────┘   └──────┬────────┘  │
│         │ schema changed?  │ drift detected?    │           │
│         └──────────────────┴────────────────────┘           │
│                            │                                │
│         ┌──────────────────▼────────────────────────────┐   │
│         │          Alert & Metrics Layer                │   │
│         │  Prometheus counters/gauges  Slack webhooks   │   │
│         └───────────────────────────────────────────────┘   │
│                            │                                │
│         ┌──────────────────▼───────────────┐                │
│         │       Retraining Trigger Hook    │                │
│         │  (schema change | drift | volume)│                │
│         └──────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
```

**Key modules:**

| File | Responsibility |
|---|---|
| `ingestion/ingestion.py` | Polling loop, orchestration, metrics, Slack, retraining hook |
| `ingestion/drift_detector.py` | Stateful z-score drift detection per numeric feature |
| `ingestion/schema_monitor.py` | Schema comparison, registry, versioning, state tracking |

---

## Folder Structure

```
mlops-project/
├── ingestion/
│   ├── ingestion.py          # Main polling loop and orchestration
│   ├── drift_detector.py     # Distribution drift detection (z-score)
│   └── schema_monitor.py     # Schema change detection and registry
│
├── data/
│   ├── batches/              # Immutable versioned Parquet batch files
│   │   ├── batch_0001_20260516T120000Z.parquet
│   │   ├── batch_0002_20260516T120030Z.parquet
│   │   └── ...
│   ├── schema_registry/      # One JSON file per discovered schema version
│   │   ├── schema_v1.json
│   │   ├── schema_v2.json
│   │   └── ...
│   └── manifest.json         # Metadata index for all batches
│
├── logs/
│   └── ingestion.log         # Rotating log file (5 MB, 3 backups)
│
├── tests/
│   ├── conftest.py           # Shared pytest path setup
│   ├── test_drift.py         # Unit tests for DriftDetector
│   ├── test_schema.py        # Unit tests for SchemaMonitor
│   └── test_predict.py       # (Part 2/3 — model serving tests)
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## Storage Strategy

### Why Parquet instead of CSV?

| Concern | CSV | Parquet (chosen) |
|---|---|---|
| Schema evolution | Appending different schemas corrupts the file | Each file embeds its own schema in footer |
| Type safety | All values stored as strings | Native int/float/bool/datetime types |
| Read performance | Full file scan always | Column projection — read only needed columns |
| Compression | None by default | Snappy: ~60% size, fast decompress |
| Auditability | Overwrite risks data loss | Immutable files — never overwritten |

### Why Immutable Batches?

Each API response is written to a **new, independent file** (`batch_0001_...parquet`, `batch_0002_...parquet`, etc.). This means:

- **No data loss** — a partially failed write cannot corrupt prior data.
- **Reproducibility** — training runs can be pinned to a specific set of batches.
- **Safe schema evolution** — batches with v1 schema coexist with v2 schema batches.
- **Audit trail** — every record can be traced back to the exact poll cycle that produced it.

### Manifest (`data/manifest.json`)

The manifest is a lightweight JSON index that tracks every stored batch:

```json
{
  "current_schema_version": 2,
  "total_records": 1540,
  "batches": [
    {
      "batch_number": 1,
      "filename": "batch_0001_20260516T120000Z.parquet",
      "schema_version": 1,
      "record_count": 100,
      "timestamp": "2026-05-16T12:00:00+00:00",
      "drift_detected": false,
      "schema_changed": false
    }
  ]
}
```


### Provenance Columns

Every stored batch contains three system columns:

| Column | Value | Purpose |
|---|---|---|
| `__batch_number` | int | Correlates Parquet rows back to manifest entry |
| `__schema_version` | int | Allows training to filter by schema version |
| `__ingested_at` | ISO-8601 UTC | Exact ingestion timestamp for auditing |

---

## Schema Evolution Strategy

### Why a Schema Registry?

The registry (`data/schema_registry/`) stores one JSON file per discovered schema version:

```json
// schema_v2.json
{
  "version": 2,
  "features": ["age", "income", "credit_score", "new_feature"],
  "features_sorted": ["age", "credit_score", "income", "new_feature"],
  "feature_count": 4,
  "registered_at": "2026-05-16T12:05:00+00:00"
}
```

Benefits:
- **Historical reconstruction** — "What features did the model see in week 3?" is answered by reading `schema_v3.json`.
- **Restart recovery** — `SchemaMonitor` reloads the latest schema from disk on startup; state is never lost.
- **Deduplication** — the same schema (regardless of field order) always maps to the same version number.

### Change Detection Flow

```
Incoming schema ──► compare_schemas() ──► SchemaChangeReport
                         │
              ┌──────────┴──────────┐
              │                     │
        added features        removed features
              │                     │
         FEATURE_ADDED.inc()   FEATURE_REMOVED.inc()
         Slack alert           Slack alert
              │                     │
              └──────────┬──────────┘
                         │
                  reset drift baseline
                  trigger retraining
```

---

## Drift Detection Methodology

**Algorithm: Per-Feature Z-Score Test**

For each numeric feature in the current batch:

1. Compute `current_mean` and `current_std` from the batch.
2. Compare to `baseline_mean` and `baseline_std` (set from the first batch).
3. Calculate: `z = |current_mean - baseline_mean| / baseline_std`
4. If `z > threshold` (default: **2.0**), flag the feature as drifted.

**Why z-score?**
- Interpretable: z=2.0 ≈ 95th percentile under a normal distribution.
- Requires only mean and std — no distribution assumptions beyond that.
- Configurable threshold via `DRIFT_THRESHOLD` env var — can be tuned per feature.

**Special case:** If `baseline_std == 0` (constant feature), absolute mean deviation is used instead of z-score to avoid division by zero.

**Baseline lifecycle:**
- Set automatically from the first successful batch.
- Reset after any schema change (old stats are invalid for new features).
- Updated after confirmed retraining (new model = new baseline distribution).

---

## Prometheus Metrics

Metrics are exposed at `http://localhost:8001/metrics` (configurable via `PROMETHEUS_PORT`).

| Metric | Type | Description |
|---|---|---|
| `records_processed_total` | Counter | Total records ingested since process start |
| `datalake_unavailable` | Counter | Number of HTTP 503 responses received |
| `feature_added` | Counter | Schema features added since process start |
| `feature_removed` | Counter | Schema features removed since process start |
| `distribution_drift_detected` | Gauge | 1 if drift detected in last batch, 0 otherwise |

> **Why a Gauge for drift?** A counter would accumulate indefinitely. Grafana dashboards need to show the *current* drift state (binary: yes/no). A gauge that resets to 0 on each non-drifted batch gives the correct real-time view.

---


## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env — set SLACK_WEBHOOK_URL if you want Slack alerts
```

Key variables:

```ini
API_URL=http://149.40.228.124:6500/records
POLL_INTERVAL_SECONDS=30
DATA_DIR=data
DRIFT_THRESHOLD=2.0
MIN_RETRAIN_RECORDS=100
PROMETHEUS_PORT=8001
SLACK_WEBHOOK_URL=   # optional
```

### 3. Run the Ingestion Service

```bash
# From the project root
python ingestion/ingestion.py
```

The service will:
- Create `data/batches/`, `data/schema_registry/`, and `logs/` automatically.
- Poll the API every 30 seconds (configurable).
- Print structured logs to stdout and `logs/ingestion.log`.
- Expose Prometheus metrics at `http://localhost:8001/metrics`.

### 4. Verify Metrics

```bash
curl http://localhost:8001/metrics
```

Expected output includes:
```
# HELP records_processed_total Total number of records ingested from the upstream API.
# TYPE records_processed_total counter
records_processed_total 350.0
...
```

### 5. Inspect Stored Data

```bash
# View manifest
cat data/manifest.json

# List batches
ls data/batches/

# Inspect a batch with Python
python -c "
import pandas as pd
df = pd.read_parquet('data/batches/batch_0001_*.parquet')
print(df.head())
print(df.dtypes)
"

# View registered schemas
ls data/schema_registry/
cat data/schema_registry/schema_v1.json
```

---

## Running Tests

```bash
# From the project root
pytest tests/test_drift.py tests/test_schema.py -v
```

Expected: all tests pass without network access (tests are fully offline — no API calls).

---

## Ingestion Loop Running 

![Ingestion Running](screenshots/ingestion/01_ingestion_running.png)

## Prometheus Metrics Endpoint

The ingestion service exposes operational metrics through a Prometheus-compatible `/metrics` endpoint running on port `8001`.

This allows Prometheus to continuously scrape ingestion statistics and enables downstream monitoring and visualization in Grafana.

The following metrics are currently exposed:

| Metric | Description |
|---|---|
| `records_processed_total` | Total number of ingested records |
| `datalake_unavailable_total` | Number of HTTP 503 failures from the upstream API |
| `feature_added_total` | Number of newly detected schema features |
| `feature_removed_total` | Number of removed schema features |
| `distribution_drift_detected` | Indicates whether drift was detected in the latest batch |

### Metrics Endpoint
![Ingestion Running](screenshots/ingestion/metrics.png)


## Slack Webhook Configured
![Slack Webhook](screenshots/alerts/slack-webhook.png)

## Schema Channel Change Schema Slack Alert During Ingestion
![Slack Alert Schema Change](screenshots/alerts/schema_change_slack_alert.png)

### Example Metrics Output

![Prometheus Metrics — HTTP 503 Handling](screenshots/metrics/prometheus_503_metrics.png)

### Important Metrics

| Metric | Description |
|---|---|
| `records_processed_total` | Total successfully ingested records |
| `datalake_unavailable_total` | Total detected HTTP 503 failures |
| `feature_added_total` | Number of schema features added |
| `feature_removed_total` | Number of schema features removed |
| `distribution_drift_detected` | Indicates whether drift was detected in the latest batch |

The screenshot above shows the ingestion pipeline successfully detecting and recording five simulated upstream downtime events (`datalake_unavailable_total 5.0`).

---

````markdown id="q7m3vx"
## Distribution Drift Detection

The ingestion pipeline continuously monitors incoming data distributions using a z-score based drift detection mechanism.

For each numeric feature, the current batch statistics (mean and standard deviation) are compared against a stored baseline distribution:

```text
z = |μ_current − μ_baseline| / σ_baseline
````

If the computed z-score exceeds the configured drift threshold (`DRIFT_THRESHOLD`), the feature is considered drifted.

When drift is detected, the system automatically:

* logs the event,
* updates Prometheus metrics,
* sends a Slack alert,
* and triggers the retraining orchestration hook.

During testing, the drift threshold was temporarily reduced to intentionally simulate drift events and validate the monitoring and alerting pipeline.

---

## Screenshot Placeholders

### Drift Detection — Terminal Logs

```text id="m4q8pk"
screenshots/alerts/drift_terminal_output.png
```

![Drift Detection Terminal Output](screenshots/alerts/drift_terminal_output.png)

---

### Slack Alert — Drift Detection

```text id="u7m3qx"
screenshots/alerts/drift_slack_alert.png
```

![Slack Drift Alert](screenshots/alerts/drift_slack_alert.png)

---

### Prometheus Metrics — Drift Detection

```text id="n4q8vr"
screenshots/metrics/prometheus_drift_metrics.png
```

![Prometheus Drift Metrics](screenshots/metrics/prometheus_drift_metrics.png)

```
```

# Part 2 — ML Model Training and Auto-Retraining

## Overview

Part 2 extends the ingestion pipeline by introducing a complete machine learning training and auto-retraining workflow. The system trains a binary classification model using the ingested Parquet batches generated in Part 1 and automatically retrains the model whenever drift, schema changes, or sufficient new data are detected.

The implementation focuses on:

* automated model training
* validation monitoring
* model versioning
* retraining orchestration
* Prometheus observability
* Slack-based operational alerting

---

# Training Pipeline

The training pipeline uses the Parquet batches collected during Part 1.

## Workflow

1. Load all Parquet batches from:

```text
data/batches/
```

2. Validate schema consistency across all batches.

3. Handle missing values using median imputation.

4. Separate:

* features (`feature_*`)
* target label (`label`)

5. Perform:

* train/validation split

6. Train a `RandomForestClassifier`.

7. Monitor validation accuracy until:

```text
validation accuracy >= 0.80
```

8. Save:

* trained model artifacts
* evaluation metrics
* plots
* registry metadata

---

# Training Execution

The training pipeline can be executed using:

```bash
python -m model.train
```

---

# Training Logs

The training pipeline logs:

* dataset loading
* preprocessing
* train/validation split
* training attempts
* validation accuracy
* model saving
* registry updates

![Training Terminal Logs](screenshots/training/training_logs.png)

---

# Model Versioning

Each trained model is automatically versioned and stored as:

```text
model/artifacts/model_v1.pkl
model/artifacts/model_v2.pkl
...
```

![Training Terminal Logs](screenshots/training/model_versioning.png)

This enables:

* rollback support
* reproducibility
* model lineage tracking

---

# Model Registry

The system maintains:

```text
model/model_registry.json
```

The registry stores:

* model version
* validation accuracy
* timestamp
* dataset size
* algorithm
* hyperparameters

This acts as the single source of truth for deployed models.

![Model Registry](screenshots/training/model_registry.png)

---

# Evaluation Artifacts

The training pipeline automatically generates evaluation artifacts.

## Confusion Matrix

Visualizes:

* true positives
* false positives
* true negatives
* false negatives

![Confusion Matrix](screenshots/training/confusion_matrix.png)

---

## Classification Report

Exports:

* precision
* recall
* f1-score
* support

Stored at:

```text
model/metrics/classification_report.json
```

![Classification Report](screenshots/training/classification_report.png)

---


# Auto-Retraining Workflow

The retraining orchestration layer automatically triggers retraining when:

## 1. Schema Changes

Triggered when:

* new features appear
* existing features disappear

---

## 2. Distribution Drift

Triggered when incoming feature distributions significantly deviate from baseline statistics.

---

## 3. Sufficient New Data

Triggered when:

```text
MIN_RETRAIN_RECORDS
```

threshold is exceeded.

---

# Retraining Orchestration

The ingestion pipeline dynamically invokes:

```text
model/retrain_trigger.py
```

in case of retraining.


# Part 3 — ML Inference API + Docker Containerization + AWS Deployment

## Overview

Part 3 focuses on deploying the trained machine learning model as a production-style inference API using FastAPI and Docker. The inference service loads the latest trained model artifact, exposes prediction endpoints, integrates Prometheus monitoring, and runs inside a Docker container for portability and deployment readiness.

The deployed inference service exposes:

* `/predict`
* `/health`
* `/metrics`

---

# Inference Service Architecture

The inference pipeline works as follows:

```text id="q8m2vx"
Client Request
    ↓
FastAPI Inference API
    ↓
Load Latest Model Artifact
    ↓
Apply Saved Preprocessing Pipeline
    ↓
Generate Prediction
    ↓
Return Prediction + Confidence
```

The service automatically loads:

* latest trained model
* preprocessing imputer
* feature ordering
* model metadata

from the serialized artifact generated during Part 2.

---

# FastAPI Inference Service

The inference API was implemented using:

```text id="m4q7pk"
FastAPI
```

The application automatically:

* loads the latest model from the registry
* validates incoming requests using Pydantic
* applies preprocessing
* performs inference
* exposes Prometheus metrics

---

# API Endpoints

| Endpoint   | Method | Purpose                       |
| ---------- | ------ | ----------------------------- |
| `/predict` | POST   | Generate model prediction     |
| `/health`  | GET    | Health check endpoint         |
| `/metrics` | GET    | Prometheus metrics endpoint   |
| `/docs`    | GET    | Swagger/OpenAPI documentation |

---

# Health Endpoint

Example response:

```json id="r2m8vz"
{
  "status": "ok"
}
```

![Health Endpoint](screenshots/serving/health_endpoint.png)

---

# Prediction Endpoint (Postman Check)

The prediction endpoint accepts feature values in JSON format.

Example request:

```json id="w7q3pk"
{
  "feature_0": 1.2,
  "feature_1": -0.5
}
```

Example response:

```json id="h5m9qx"
{
  "prediction": 1,
  "confidence": 0.93,
  "model_version": 1
}
```

The inference pipeline:

1. validates request schema
2. preserves training feature ordering
3. applies the saved imputer
4. performs model inference
5. returns prediction confidence

![Prediction Request](screenshots/serving/predict_request.png)

---


# Prometheus Metrics Integration

The inference API exposes live Prometheus metrics at:

```text id="u3m8pk"
/metrics
```

Metrics currently include:

* prediction request count
* prediction failures
* response latency
* ingestion metrics
* retraining metrics
* drift metrics

The metrics architecture was centralized using:

```text id="p9q2vx"
exporter/metrics.py
```

to avoid duplicate metric definitions and ensure consistent observability across all services.

![Prometheus Metrics Output](screenshots/serving/inference_metrics.png)

---

# Docker Containerization

The inference service was containerized using Docker.

The Docker container includes:

* FastAPI inference server
* trained model artifacts
* preprocessing pipeline
* Prometheus instrumentation
* model registry

---

# Dockerfile

The Dockerfile:

* uses a lightweight Python base image
* installs project dependencies
* copies application source code
* exposes port 8000
* launches the FastAPI server using Uvicorn

![Docker Build](screenshots/docker/docker_build.png)

---

# Docker Build

The Docker image was built using:

```bash id="e4m7qx"
docker build -t mlops-inference-api .
```

---

# Docker Run

The container was started using:

```bash id="n6q2pk"
docker run -p 8000:8000 mlops-inference-api
```

This maps:

* container port `8000`
* to local machine port `8000`

---

# Container Validation

The Docker container was validated by testing:

* `/health`
* `/predict`
* `/metrics`
* Postman

All endpoints successfully functioned inside the containerized environment.

![Running Docker Container](screenshots/docker/running_container.png)

---

# Model Artifact Loading

The inference service dynamically loads the latest model using:

```text id="z8m4vx"
model/model_registry.json
```

This ensures:

* automatic latest-model loading

# AWS Deployment Preparation



# AWS CLI Configuration

An IAM user was created for programmatic AWS access.

AWS CLI was configured using:

```bash id="x7m2vx"
aws configure
```

Configured values included:

* Access Key ID
* Secret Access Key
* AWS region (`us-east-1`)
* output format (`json`)

AWS authentication was verified using:

```bash id="n4q8pk"
aws sts get-caller-identity
```

![AWS CLI Verification](screenshots/aws/aws_cli_identity.png)

### IAM User on Console

![AWS IAM user](screenshots/aws/aws_iam_user.png)


---

# Amazon ECR Repository

A private Amazon ECR repository was created to store Docker images for the inference service.

Repository creation command:

```bash id="m5v1zr"
aws ecr create-repository --repository-name mlops-inference-api
```

Repository URI:

```text id="x8m3pk"
567119267489.dkr.ecr.us-east-1.amazonaws.com/mlops-inference-api
```

![ECR Repository](screenshots/aws/ecr_repository.png)

### ECR Repository on Console

![ECR Repository Console](screenshots/aws/ecr_repository_console.png)

---

# Docker Authentication With ECR

Docker was authenticated with AWS ECR using:

```bash id="f2q7vx"
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 567119267489.dkr.ecr.us-east-1.amazonaws.com
```

This allowed secure image pushes from the local environment to AWS ECR.

![Docker ECR Login](screenshots/aws/docker_ecr_login.png)

---

# Docker Image Tagging

The local Docker image was tagged for ECR using:

```bash id="k9v4pk"
docker tag mlops-inference-api:latest 567119267489.dkr.ecr.us-east-1.amazonaws.com/mlops-inference-api:latest
```

---

# Docker Image Push

The inference container image was pushed to AWS ECR using:

```bash id="r6v2pk"
docker push 567119267489.dkr.ecr.us-east-1.amazonaws.com/mlops-inference-api:latest
```

This makes the container accessible for deployment on EC2 instances.

![Docker Push](screenshots/aws/docker_push_ecr.png)

### MLOPs Inference Image on ECR Console

![Docker Push](screenshots/aws/docker_push_ecr_console.png)

---

# Current Deployment Status

At this stage:

* FastAPI inference service is fully containerized
* Prometheus metrics are exposed
* Docker image is cloud-ready
* AWS authentication is configured
* ECR repository is operational

The next phase will provision:

* EC2 infrastructure
* Security Groups
* Elastic IP
* Terraform automation
* container deployment on AWS

# Part 3 — AWS Infrastructure Deployment

## Overview

This phase focused on deploying the ML inference system to AWS using:

* Terraform (Infrastructure as Code)
* Amazon EC2
* Elastic IP
* Amazon ECR
* Docker

The goal was to provision a production-style cloud environment for hosting the FastAPI inference API.

---

# Terraform Setup

Terraform was installed and configured inside WSL to automate AWS infrastructure provisioning.

Terraform configuration files created:

* `main.tf`
* `variables.tf`
* `outputs.tf`

Infrastructure provisioning included:

* EC2 instance
* Security Group
* Elastic IP
* SSH key pair

![Terraform Installation](screenshots/terraform/terraform_installation.png)

---

# SSH Key Generation

An SSH key pair was generated for secure EC2 access using:

```bash id="d7m2qx"
ssh-keygen -t rsa -b 4096 -f ~/.ssh/mlops-key
```

The public key was automatically uploaded to AWS using Terraform.

![SSH Key Generation](screenshots/terraform/ssh_key_generation.png)

---

# AWS Infrastructure Provisioning

Terraform successfully provisioned the following AWS resources:

| Resource       | Purpose                        |
| -------------- | ------------------------------ |
| EC2 Instance   | Hosts Dockerized inference API |
| Security Group | Allows inbound traffic         |
| Elastic IP     | Static public IP               |
| Key Pair       | SSH authentication             |

Infrastructure deployment command:

```bash id="n4q8pk"
terraform apply
```

![Terraform Apply Success](screenshots/terraform/terraform_apply_success1.png)

![Terraform Apply Success](screenshots/terraform/terraform_apply_success2.png)

---

# EC2 Instance

A free-tier eligible Ubuntu 24.04 LTS EC2 instance (`t3.micro`) was deployed in the `us-east-1` region.

Instance configuration:

* Ubuntu Server 24.04 LTS
* t3.micro
* Elastic IP attached
* public DNS enabled

![EC2 Running Instance](screenshots/aws/ec2_running_instance.png)

---

# Security Group Configuration

Inbound ports configured:

| Port | Purpose    |
| ---- | ---------- |
| 22   | SSH        |
| 8000 | FastAPI    |
| 9090 | Prometheus |
| 3000 | Grafana    |

![Security Group Rules](screenshots/aws/security_group_rules.png)

---

# Elastic IP

A static Elastic IP was allocated and associated with the EC2 instance to ensure stable public access.

Public IP:

```text id="m5v1zr"
18.235.188.12
```

![Elastic IP](screenshots/aws/elastic_ip.png)

---

# Terraform Outputs

Terraform successfully returned:

* EC2 public IP
* EC2 public DNS

Example output:

```text id="x8m3pk"
ec2_public_dns = "ec2-98-81-132-27.compute-1.amazonaws.com"
public_ip = "18.235.188.12"
```

---

# Current Deployment Status

At this stage:

* AWS infrastructure is fully provisioned
* EC2 instance is live
* Elastic IP is attached
* Security groups are configured
* ECR repository is operational
* Docker image is ready for deployment

The next phase will:

* SSH into EC2
* install Docker
* pull image from ECR
* run the inference container
* expose live API endpoints on AWS

# EC2 Deployment and Live Inference API

## Overview

This phase focused on deploying the Dockerized ML inference service onto AWS EC2. The deployed container exposes:

* `/predict`
* `/health`
* `/metrics`

The deployment uses:

* Docker
* AWS ECR
* Ubuntu EC2
* Elastic IP
* Terraform-provisioned infrastructure

---

# EC2 Server Access

The EC2 instance was accessed securely using SSH and the Terraform-generated key pair.

SSH command:

```bash id="j7m2qx"
ssh -i ~/.ssh/mlops-key ubuntu@18.235.188.12
```

![SSH Into EC2](screenshots/aws/ssh_into_ec2.png)

---

# Docker Installation on EC2

Docker was installed and configured on the Ubuntu EC2 server.

Docker services were:

* started
* enabled on boot

Docker verification:

```bash id="n4q8pk"
docker --version
```

![Docker Installed on EC2](screenshots/aws/docker_installed_ec2.png)

---

# AWS CLI Installation on EC2

AWS CLI v2 was installed manually on the EC2 instance to enable ECR authentication and container pulls.

Verification command:

```bash id="m5v1zr"
aws --version
```

![AWS CLI on EC2](screenshots/aws/aws_cli_ec2.png)

---

# Amazon ECR Authentication

The EC2 instance authenticated successfully with Amazon ECR using:

```bash id="x8m3pk"
aws ecr get-login-password --region us-east-1 | sudo docker login --username AWS --password-stdin 567119267489.dkr.ecr.us-east-1.amazonaws.com
```

This enabled secure pulling of the private inference image.

![ECR Login on EC2](screenshots/aws/ecr_login_ec2.png)

---

# Pulling Docker Image From ECR

The inference container image was successfully pulled from Amazon ECR onto the EC2 server.

Docker pull command:

```bash id="f2q7vx"
sudo docker pull 567119267489.dkr.ecr.us-east-1.amazonaws.com/mlops-inference-api:latest
```

![Docker Image Pulled](screenshots/aws/docker_image_ec2.png)

---

# Running the Inference Container

The inference service container was launched using:

```bash id="k9v4pk"
sudo docker run -d -p 8000:8000 --name mlops-api 567119267489.dkr.ecr.us-east-1.amazonaws.com/mlops-inference-api:latest
```

Container verification:

```bash id="r6v2pk"
sudo docker ps
```

![Running Docker Container](screenshots/aws/running_container_ec2.png)

---

# Live Inference API

The FastAPI inference service is now publicly accessible through the EC2 Elastic IP.

Public API Base URL:

```text id="w3m8qv"
http://18.235.188.12:8000
```

---

# Health Endpoint

The health endpoint confirms the API is operational.

Endpoint:

```text id="c7q1zr"
/health
```

![Health Endpoint](screenshots/api/health_live_api.png)

---

# Prediction Endpoint

The prediction endpoint was tested successfully using Postman.

Endpoint:

```text id="x2m9pk"
/predict
```

The API returns:

* prediction
* confidence
* model version

![Prediction API](screenshots/api/predict_live_api.png)

---

# Prometheus Metrics Endpoint

The deployed service exposes live Prometheus metrics through:

```text id="p4v7qx"
/metrics
```

Metrics include:

* prediction request count
* latency histogram
* ingestion metrics
* retraining metrics
* drift metrics

![Metrics Endpoint](screenshots/api/metrics_live_api.png)

---

# Automated Deployment Script

A deployment automation script was implemented:

```text id="u7m2qx"
deploy/deploy.sh
```

The script automates:

* Docker image build
* image tagging
* AWS ECR authentication
* Docker image push to ECR
* EC2 deployment
* container replacement and restart

This enables one-command deployment of the latest inference service to AWS EC2.

---

# Deployment Script Execution

The deployment script was successfully executed from WSL and completed the full deployment pipeline automatically.

Execution steps included:

* local Docker build
* ECR push
* remote EC2 SSH deployment
* container restart

![Deploy Script Execution 1](screenshots/deploy/deploy_sh_1.png)

![Deploy Script Execution 2](screenshots/deploy/deploy_sh_2.png)

![Deploy Script Execution 3](screenshots/deploy/deploy_sh_3.png)

---

# Container Verification After Automated Deployment

After deployment, the EC2 instance was verified to ensure the updated container was running successfully.

Verification command:

```bash id="n4q8pk"
sudo docker ps
```

![Docker PS After Deployment](screenshots/deploy/docker_ps_ec2_after_deploy_sh.png)

---

# Current Deployment Status

At this stage:

* AWS infrastructure is fully operational
* Dockerized inference API is deployed on EC2
* automated deployment pipeline is functional
* ECR integration is working
* public API endpoints are accessible
* Prometheus metrics are exposed successfully

The next phase will focus on:

* Prometheus container deployment
* Grafana dashboards
* Docker Compose orchestration
* GitHub Actions CI/CD pipeline

# Part 4 — Prometheus Metrics Exporter

## Overview

This phase focused on implementing live Prometheus monitoring for the MLOps system. The inference API exposes a `/metrics` endpoint in the standard Prometheus text format using the `prometheus-client` Python library.

The metrics system was designed to monitor:

* model performance
* inference latency
* prediction traffic
* retraining activity
* schema evolution
* data drift
* ingestion pipeline health

All metrics were centralized inside:

```text id="u7m2qx"
exporter/metrics.py
```

to ensure consistent metric definitions across the project.

---

# Metrics Architecture

The Prometheus metrics exporter was integrated into the FastAPI inference service and exposed publicly on EC2 through:

```text id="n4q8pk"
http://18.235.188.12:8000/metrics
```

The metrics are live and dynamically updated during runtime.

---

# Implemented Metrics

The following required metrics were implemented:

| Metric                        | Type      | Purpose                                    |
| ----------------------------- | --------- | ------------------------------------------ |
| `model_accuracy`              | Gauge     | Current deployed model validation accuracy |
| `records_processed_total`     | Counter   | Total ingested records                     |
| `retrain_count_total`         | Counter   | Number of retraining events                |
| `distribution_drift_detected` | Gauge     | Indicates detected data drift              |
| `feature_added`               | Counter   | Tracks schema additions                    |
| `feature_removed`             | Counter   | Tracks schema removals                     |
| `datalake_unavailable`        | Counter   | Tracks upstream API failures               |
| `response_delay_seconds`      | Histogram | Prediction API latency                     |

Additional API monitoring metrics were also implemented:

* `prediction_requests_total`
* `prediction_errors_total`

---

# Live Metrics Endpoint

The `/metrics` endpoint was successfully exposed on the deployed AWS EC2 inference service.

The endpoint dynamically reflects:

* prediction request volume
* inference latency
* current deployed model accuracy
* runtime API statistics

---

# Metrics Endpoint Screenshots

The following screenshots show the live Prometheus metrics exposed from the deployed EC2 instance.

![Metrics Endpoint 1](screenshots/metrics/ec2-metrics-1.png)

![Metrics Endpoint 2](screenshots/metrics/ec2-metrics-2.png)

![Metrics Endpoint 3](screenshots/metrics/ec2-metrics-3.png)

---

# Model Accuracy Monitoring

The deployed service dynamically loads the latest model validation accuracy from the model registry during startup and exposes it through:

```text id="m5v1zr"
model_accuracy
```

Current deployed model accuracy:

```text id="x8m3pk"
0.93
```

---

# Inference Latency Monitoring

Prediction latency is monitored using a Prometheus Histogram:

```text id="f2q7vx"
response_delay_seconds
```

This allows:

* request latency tracking
* API performance monitoring

---

# Current Monitoring Status

At this stage:

* Prometheus metrics are fully integrated
* metrics are exposed publicly on AWS
* live inference monitoring is operational
* latency tracking is functional
* model accuracy monitoring is active
* API request monitoring is implemented

The next phase will focus on:

* Prometheus container deployment
* Grafana dashboards
* Docker Compose orchestration
* GitHub Actions CI/CD pipeline

# Part 5 — Prometheus, Grafana, and Alertmanager Stack

## Overview

In this phase, the complete observability stack was deployed using Docker Compose. The stack consists of:

* Prometheus — collects and scrapes metrics from the deployed ML inference API.
* Grafana — visualizes metrics through interactive dashboards.
* Alertmanager — manages alert routing and notification delivery.

The monitoring stack runs locally through Docker containers while scraping metrics from the deployed AWS EC2 inference service.

---

# Docker Compose Stack

A centralized Docker Compose setup was implemented to orchestrate all monitoring services.

Implemented services:

* Prometheus
* Grafana
* Alertmanager

Files created:

```text id="u7m2qx"
docker-compose.yml
prometheus/prometheus.yml
prometheus/alert_rules.yml
alertmanager/alertmanager.yml
```

---

# Prometheus Configuration

Prometheus was configured to:

* scrape the EC2-hosted inference API every 15 seconds,
* collect live Prometheus metrics from the `/metrics` endpoint,
* integrate with Alertmanager,
* load alert rule definitions.

Configured scrape target:

```text id="n4q8pk"
http://<EC2_PUBLIC_IP>:8000/metrics
```

---

# Grafana Dashboard

Grafana was connected to Prometheus as a data source and a monitoring dashboard was created to visualize live ML system metrics.

The dashboard includes:

* model accuracy over time,
* records processed rate,
* retrain count,
* distribution drift detection,
* datalake failure count,
* p95 prediction latency,
* inference API availability.

---

# Dashboard Metrics Implemented

| Metric                       | Visualization Type |
| ---------------------------- | ------------------ |
| model_accuracy               | Line Chart         |
| records_processed_total rate | Counter-Rate Graph |
| retrain_count_total          | Stat Panel         |
| distribution_drift_detected  | Status Indicator   |
| datalake_unavailable_total   | Stat Panel         |
| response_delay_seconds p95   | Histogram Quantile |

---

# Docker Containers

The following monitoring containers were successfully deployed:

| Container    | Purpose                 |
| ------------ | ----------------------- |
| Prometheus   | Metrics scraping        |
| Grafana      | Dashboard visualization |
| Alertmanager | Alert routing           |

---

# Current Monitoring Status

At this stage:

* Prometheus successfully scrapes EC2 metrics.
* Grafana dashboards display live monitoring data.
* Docker Compose orchestration is operational.
* EC2 inference API monitoring is fully integrated.
* Prometheus targets are in `UP` state.
* Histogram quantile latency monitoring is functioning correctly.

---

# Screenshots

## Docker Compose Stack Running

![docker compose running](screenshots/docker-compose/docker-compose-running.png)

---

## Prometheus Targets (UP State)

![prometheus_target_up](screenshots/prometheus/prometheus_target_up.png)

---

## Grafana Dashboard

![prometheus_target_up](screenshots/grafana/grafana_dashboard_full.png)
---

# Up Next

The following components will be implemented in the next phase:

* Prometheus alert rules,
* Alertmanager routing rules,
* Slack webhook integration,
* alert simulation and firing,
* Grafana dashboard JSON export,
* alert screenshots and Slack notifications.

---

# Part 6 — Alerting via Slack

## Overview

A complete alerting pipeline was implemented using:

* Prometheus
* Alertmanager
* Slack Webhooks
* Docker Compose

Prometheus continuously evaluates live ML metrics and routes fired alerts through Alertmanager to Slack notifications.

---

# Implemented Alerts

The following alerts were configured:

* DataLakeUnavailable
* FeatureAdded
* FeatureRemoved
* DistributionDrift
* FeatureDriftDetected
* HighResponseLatency
* LowModelAccuracy

All alert rules were implemented in:

```text id="u7m2qx"
prometheus/alert_rules.yml
```

Slack routing configuration was implemented in:

```text id="n4q8pk"
alertmanager/alertmanager.yml
```

---

## Slack Integration

Slack alerting was integrated using Alertmanager webhooks. Prometheus forwards fired alerts to Alertmanager, which then routes formatted notifications to the configured Slack channel in real time. This enables immediate visibility into model degradation, drift detection, API failures, and latency issues within the deployed MLOps monitoring pipeline.

![Insert Screenshot1](screenshots/alerts/slack-webhook.png)


# Monitoring Stack Status

Current implementation status:

* Prometheus monitoring operational
* Grafana dashboards operational
* Alertmanager operational
* Slack integration configured
* All 7 alert rules loaded successfully
* Prometheus ↔ Alertmanager communication verified

The next phase focuses on:

* alert simulation,
* Slack notification validation,
* CI/CD integration.

---


## Prometheus Alerts Page

Shows:

* all 7 alert rules loaded successfully,
* alert evaluation functioning correctly,
* alerts currently inactive before simulation.

![Insert Screenshot](screenshots/prometheus/prometheus_alerts_defined.png)


---

## Alertmanager Dashboard

Shows:

* Alertmanager successfully deployed,
* Prometheus connected correctly,
* alert routing pipeline operational.

![Insert Screenshot](screenshots/alerts/alertmanager_ui.png)

Updated version with corrected screenshot paths for all alerts: 

# Part 6 — Alert Simulation & Slack Notification Validation

## Overview

All Prometheus alert rules were successfully simulated and validated using temporary metric injection endpoints exposed through the FastAPI inference service. Each alert was verified end-to-end across:

* Prometheus
* Alertmanager
* Grafana
* Slack

This confirmed that the monitoring and alerting pipeline is fully operational and capable of detecting and reporting both infrastructure and ML-related issues in real time.

---

# Alert Simulation Architecture

The alert validation workflow used the following flow:

```text
FastAPI Simulation Endpoint
        ↓
Prometheus Metric Changes
        ↓
Prometheus Alert Evaluation
        ↓
Alertmanager Routing
        ↓
Slack Notification
```

Temporary simulation endpoints were added to the deployed FastAPI service to artificially trigger metric conditions required by the assignment.

---

# Simulated Alerts

The following alerts were successfully tested:
* DistributionDrift
* FeatureDriftDetected
* FeatureAdded
* FeatureRemoved
* DataLakeUnavailable
* HighResponseLatency
* LowModelAccuracy
* Retraining After Enough Records

---



# DistributionDrift Alert

Validated components:

* drift detection monitoring
* alert routing
* Slack integration
* Grafana drift visualization

### Screenshots

![Insert Screenshot](screenshots/7_alerts/drift_prometheus_firing.png)

![Insert Screenshot](screenshots/7_alerts/drift_alertmanager.png)

![Insert Screenshot](screenshots/7_alerts/drift_grafana.png)

![Insert Screenshot](screenshots/7_alerts/drift_slack.png)

---

# FeatureDriftDetected Alert

This alert was automatically triggered alongside the distribution drift simulation, validating feature-level drift detection logic.

### Screenshots

![Insert Screenshot](screenshots/7_alerts/drift_prometheus_firing.png)

![Insert Screenshot](screenshots/7_alerts/drift_alertmanager.png)

![Insert Screenshot](screenshots/7_alerts/drift_grafana.png)

![Insert Screenshot](screenshots/7_alerts/drift_slack.png)

---

# FeatureAdded Alert


### Screenshots

![Insert Screenshot](screenshots/7_alerts/feature_added_prometheus.png)

![Insert Screenshot](screenshots/7_alerts/feature_added_alertmanager.png)

![Insert Screenshot](screenshots/7_alerts/feature-added-grafana.png)

![Insert Screenshot](screenshots/7_alerts/feature_added_slack.png)

---

# FeatureRemoved Alert

This alert was triggered by incrementing the `feature_removed_total` Prometheus counter.

### Screenshots


![Insert Screenshot](screenshots/7_alerts/feature_removed_prometheus.png)

![Insert Screenshot](screenshots/7_alerts/feature_removed_alertmanager.png)

![Insert Screenshot](screenshots/7_alerts/feature-removed-grafana.png)

![Insert Screenshot](screenshots/7_alerts/feature_removed_slack.png)

---

# DataLakeUnavailable Alert

This alert was triggered by incrementing the `datalake_unavailable_total` metric to simulate upstream API failures.

Validated components:

* availability monitoring
* infrastructure alerting
* Grafana visualization
* Slack notification routing

### Screenshots


![Insert Screenshot](screenshots/7_alerts/datalake_prometheus.png)

![Insert Screenshot](screenshots/7_alerts/datalake_alertmanager.png)

![Insert Screenshot](screenshots/7_alerts/datalake_grafana.png)

![Insert Screenshot](screenshots/7_alerts/datalake_slack.png)

---

# HighResponseLatency Alert

This alert was triggered by artificially generating slow API responses using delayed FastAPI simulation endpoints.

Validated components:

* histogram-based latency monitoring
* p95 latency alerting
* Grafana latency visualization
* Slack notification delivery

### Screenshots


![Insert Screenshot](screenshots/7_alerts/latency_prometheus.png)

![Insert Screenshot](screenshots/7_alerts/latency_alertmanager.png)

![Insert Screenshot](screenshots/7_alerts/latency_grafana.png)

![Insert Screenshot](screenshots/7_alerts/latency_slack.png)

---

# LowModelAccuracy Alert

This alert was triggered by temporarily lowering the exported `model_accuracy` metric below the configured threshold.

Validated components:

* Prometheus alert firing
* Alertmanager alert reception
* Grafana metric visualization
* Slack notification delivery

### Screenshots


![Insert Screenshot](screenshots/7_alerts/low_accuracy_firing.png)

![Insert Screenshot](screenshots/7_alerts/low_accuracy_alertmanager.png)

![Insert Screenshot](screenshots/7_alerts/low_accuracy_grafana.png)

![Insert Screenshot](screenshots/7_alerts/low_accuracy_slack.png)

---

# Retraining Trigerred After Enough Records Collected (100 Records In this Case)

![Insert Screenshot](screenshots/7_alerts/enough-records-retrain.png)

---

# Final Alerting Status

At this stage:

* All 7 Prometheus alerts are operational
* Alertmanager routing is functional
* Slack notifications are working successfully
* Grafana dashboards reflect live alert states
* Alert simulation endpoints are operational
* End-to-end monitoring validation completed successfully

## Part 7 — GitHub Actions CI/CD Pipeline

A complete GitHub Actions CI/CD pipeline was implemented to automate testing, containerization, deployment, and production verification of the MLOps inference service.

The pipeline is triggered automatically on every push to the `main` branch and performs the following stages:

* Linting and unit testing using `flake8` and `pytest`
* Docker image build automation
* Amazon ECR authentication and Docker image push
* Automated deployment to AWS EC2 through SSH
* Public endpoint deployment verification using the `/health` API

The workflow was implemented in:

```text id="u7m2pk"
.github/workflows/mlops-ci.yml
```

---

### Unit Testing

A comprehensive test suite was implemented using `pytest` and FastAPI `TestClient`.

The tests validate:

* Schema change detection
* Data drift detection
* FastAPI inference endpoints
* Metrics endpoint availability
* Health endpoint validation

Test files:

```text id="n4q8zr"
tests/test_schema.py
tests/test_drift.py
tests/test_predict.py
```

A total of **57 passing test cases** were executed successfully through both local execution and GitHub Actions CI.

---

### GitHub Repository Secrets

Sensitive credentials were securely configured using GitHub Actions repository secrets.

Configured secrets include:

* `AWS_ACCESS_KEY_ID`
* `AWS_SECRET_ACCESS_KEY`
* `EC2_HOST`
* `EC2_USER`
* `EC2_SSH_KEY`
* `SLACK_WEBHOOK_URL`

No credentials or private keys were hardcoded in the repository.

---

### CI/CD Workflow Stages

#### 1. Lint and Test

The pipeline first installs dependencies, runs flake8 linting, and executes all unit tests.

![Insert Screenshot](screenshots/cicd/github_actions_lint_test.png)

![Insert Screenshot](screenshots/cicd/github_actions_lint_test2.png)
---

#### 2. Docker Build and ECR Push

The workflow automatically builds the inference API Docker image and pushes it to Amazon ECR using both:

* `latest`
* Git commit SHA tags

![Insert Screenshot](screenshots/cicd/github_actions_build_push.png)

---

#### 3. Automated EC2 Deployment

The deployment stage SSHes into the EC2 instance, pulls the latest Docker image from ECR, restarts the container, and verifies the deployment through the public EC2 endpoint.

![Insert Screenshot](screenshots/cicd/github_actions_deploy.png)

![Insert Screenshot](screenshots/cicd/github_actions_deploy2.png)

---

### Successful Workflow Execution

The complete GitHub Actions workflow executed successfully with all jobs passing.

![Insert Screenshot](screenshots/cicd/github_actions_pipeline_success.png)

---

### GitHub Actions Secrets Configuration

The repository secrets page showing secure CI/CD secret management.

![Insert Screenshot](screenshots/cicd/github_actions_secrets.png)

---

### Latest Image Pushed to ECR After "Deploy" in GitHub Actions

![Insert Screenshot](screenshots/cicd/ecr-deployed-image.png)


---
### CI/CD Pipeline Outcome

The final CI/CD pipeline now provides:

* Automated testing
* Automated Docker image generation
* Automated ECR publishing
* Automated EC2 deployment
* Deployment health verification
* Production-ready continuous delivery workflow

This completes the end-to-end automated MLOps deployment lifecycle for the project.

# Project Video Demo Google Drive Link

https://drive.google.com/file/d/1OGC0EKu1wmd_r-y6To-bN1PWn5h--uNd/view?usp=sharing
