from fastapi import APIRouter
import time
import threading

from exporter.metrics import (
    MODEL_ACCURACY,
    DISTRIBUTION_DRIFT_DETECTED,
    FEATURE_ADDED,
    FEATURE_REMOVED,
    DATALAKE_UNAVAILABLE,
    RESPONSE_DELAY_SECONDS,
)
from model.retrain_trigger import trigger_retraining

router = APIRouter(prefix="/simulate", tags=["Simulation"])


@router.post("/accuracy-low")
def simulate_low_accuracy():
    """
    Simulate severe model accuracy degradation.
    Triggers:
    - Prometheus alert
    - Slack alert
    - automatic retraining
    - deployment orchestration
    """
    # Artificially lower metric below alert threshold
    MODEL_ACCURACY.set(0.50)

    # Run retraining asynchronously so the endpoint returns immediately
    threading.Thread(
        target=trigger_retraining,
        args=("low_accuracy",),
        daemon=True,
    ).start()

    return {
        "status": "success",
        "message": "Low accuracy simulated. Retraining and deployment triggered.",
    }


@router.post("/accuracy-normal")
def simulate_normal_accuracy():
    MODEL_ACCURACY.set(0.93)
    return {"message": "Accuracy restored"}


@router.post("/drift")
def simulate_drift():
    DISTRIBUTION_DRIFT_DETECTED.set(1)
    return {"message": "Distribution drift simulated"}


@router.post("/drift-reset")
def reset_drift():
    DISTRIBUTION_DRIFT_DETECTED.set(0)
    return {"message": "Distribution drift reset"}


@router.post("/feature-added")
def simulate_feature_added():
    FEATURE_ADDED.inc()
    return {"message": "Feature added simulated"}


@router.post("/feature-removed")
def simulate_feature_removed():
    FEATURE_REMOVED.inc()
    return {"message": "Feature removed simulated"}


@router.post("/datalake-error")
def simulate_datalake_error():
    DATALAKE_UNAVAILABLE.inc()
    return {"message": "Datalake unavailable simulated"}


@router.post("/high-latency")
def simulate_high_latency():
    with RESPONSE_DELAY_SECONDS.time():
        time.sleep(2)
    return {"message": "High latency simulated"}