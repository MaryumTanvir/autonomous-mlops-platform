import json
import logging
import time
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST
)

from exporter.metrics import (
    RESPONSE_DELAY_SECONDS,
    PREDICTION_REQUESTS_TOTAL,
    PREDICTION_ERRORS_TOTAL,
    MODEL_ACCURACY
)

from serving.alert_simulation_routes import router as simulation_router


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MODEL_DIR = Path("model")
REGISTRY_PATH = MODEL_DIR / "model_registry.json"

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)

logger = logging.getLogger("serving")

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="MLOps Inference API",
    version="1.0.0"
)

## alert simulation routes for testing monitoring/alerting
app.include_router(simulation_router)

# ---------------------------------------------------------------------------
# Global Model Objects
# ---------------------------------------------------------------------------

# These are loaded once during application startup.
# Keeping them global avoids reloading the model for every request,
# which significantly improves inference performance.

model = None
imputer = None
feature_columns = None
model_version = None

# ---------------------------------------------------------------------------
# Request Schema
# ---------------------------------------------------------------------------

# Pydantic validates incoming JSON automatically.
# This ensures invalid requests are rejected before inference begins.

class PredictionRequest(BaseModel):
    feature_0: float
    feature_1: float

# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_latest_model():
    """
    Load the latest trained model artifact using the model registry.

    Why the registry exists:
    The registry acts as the single source of truth for deployed models.
    It allows the serving layer to automatically load the newest model
    without hardcoding filenames.
    """

    global model, imputer, feature_columns, model_version

    if not REGISTRY_PATH.exists():
        raise FileNotFoundError("Model registry not found.")

    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    if not registry:
        raise ValueError("Model registry is empty.")

    # Load latest version
    latest_model = max(
        registry,
        key=lambda x: x["version"]
    )

    model_path = MODEL_DIR / "artifacts" / latest_model["filename"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    model = artifact["model"]
    imputer = artifact["imputer"]
    feature_columns = artifact["feature_columns"]
    model_version = artifact["version"]
    MODEL_ACCURACY.set(latest_model["validation_accuracy"])

    logger.info(
        f"Loaded model v{model_version} from {model_path}"
    )

# ---------------------------------------------------------------------------
# Startup Event
# ---------------------------------------------------------------------------

@app.on_event("startup")
def startup_event():
    """
    Load the latest model during FastAPI startup.

    This ensures the model is ready before any prediction
    requests are received.
    """

    logger.info("Starting inference service...")
    load_latest_model()
    logger.info("Inference service ready.")

# ---------------------------------------------------------------------------
# Root Endpoint
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    """
    Basic welcome endpoint.
    """

    return {
        "message": "Welcome to the MLOps Inference API!"
    }

# ---------------------------------------------------------------------------
# Health Check Endpoint
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """
    Health endpoint used for:
    - Docker health checks
    - EC2 monitoring
    - Load balancers
    - Kubernetes readiness/liveness probes
    """

    return {
        "status": "ok"
    }

# ---------------------------------------------------------------------------
# Prediction Endpoint
# ---------------------------------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):
    """
    Run model inference on incoming feature values.

    Workflow:
    1. Validate request
    2. Convert JSON to DataFrame
    3. Preserve feature ordering
    4. Apply preprocessing/imputation
    5. Run inference
    6. Return prediction + confidence
    """

    start_time = time.time()

    # Increment total prediction requests
    PREDICTION_REQUESTS_TOTAL.inc()

    try:

        # Convert request to DataFrame
        input_df = pd.DataFrame([request.dict()])

        # Preserve training feature order
        input_df = input_df[feature_columns]

        # Apply saved preprocessing pipeline
        transformed = imputer.transform(input_df)

        # Run prediction
        prediction = model.predict(transformed)[0]

        # Get confidence score
        confidence = float(
            max(model.predict_proba(transformed)[0])
        )

        # Track inference latency
        latency = time.time() - start_time
        RESPONSE_DELAY_SECONDS.observe(latency)

        logger.info(
            f"Prediction successful | "
            f"Prediction={prediction} | "
            f"Confidence={confidence:.4f} | "
            f"Latency={latency:.4f}s"
        )

        return {
            "prediction": int(prediction),
            "confidence": round(confidence, 4),
            "model_version": model_version
        }

    except Exception as e:

        # Increment failure counter
        PREDICTION_ERRORS_TOTAL.inc()

        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ---------------------------------------------------------------------------
# Prometheus Metrics Endpoint
# ---------------------------------------------------------------------------

@app.get("/metrics")
def metrics():
    """
    Expose Prometheus metrics in standard text format.

    Prometheus periodically scrapes this endpoint
    to collect live system and application metrics.
    """

    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )