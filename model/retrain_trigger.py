"""
retrain_trigger.py
------------------
Orchestrates the model retraining process when triggered by the ingestion pipeline.
Logs the event, sends Slack notifications, invokes the training pipeline,
and reports the outcome using Prometheus metrics.
"""

import os
import sys
import json
import logging
import requests
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from exporter.metrics import RETRAIN_COUNT_TOTAL

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_DIR = Path(os.getenv("MODEL_DIR", "model"))
REGISTRY_PATH = MODEL_DIR / "model_registry.json"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEPLOY_SCRIPT = PROJECT_ROOT / "deploy" / "deploy.sh"
# SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")
SLACK_WEBHOOK_URL=""

# Prometheus Metric
# Tracks how many times retraining was triggered during the lifecycle
# of the ingestion process.
# Metric imported from exporter.metrics

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
def setup_logging():
    logger = logging.getLogger("retrain_trigger")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

logger = setup_logging()

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def windows_to_wsl_path(windows_path: Path) -> str:
    """
    Convert a Windows absolute path to a WSL-compatible /mnt/<drive>/... path.

    Example:
        C:\\Users\\foo\\project  ->  /mnt/c/Users/foo/project
    """
    posix = windows_path.as_posix()          # C:/Users/foo/project
    # Strip the drive letter and colon, e.g. "C:" -> "c"
    drive, rest = posix.split(":", 1)        # drive="C", rest="/Users/foo/project"
    return f"/mnt/{drive.lower()}{rest}"
def send_slack_notification(message: str):
    """
    Send a plain-text message to Slack. 
    Failures are caught gracefully to prevent crashing the orchestration flow.
    """
    if not SLACK_WEBHOOK_URL:
        logger.warning("SLACK_WEBHOOK_URL not set — Slack alert suppressed.")
        return
    
    payload = {"text": message}
    try:
        resp = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=5)
        if resp.status_code == 200:
            logger.info("Slack notification sent successfully.")
        else:
            logger.warning(f"Slack webhook returned HTTP {resp.status_code}: {resp.text}")
    except Exception as e:
        logger.warning(f"Failed to send Slack alert: {e}")

def get_latest_model_metadata() -> dict:
    """
    Read the model registry to extract metadata of the latest model.
    This is used to enrich the success Slack notification with actual results.
    """
    if not REGISTRY_PATH.exists():
        logger.warning(f"Registry not found at {REGISTRY_PATH}")
        return {}
        
    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            registry = json.load(f)
            if registry:
                # The registry appends sequentially, so the last entry is the newest model
                return registry[-1]
    except Exception as e:
        logger.error(f"Error reading model registry: {e}")
        
    return {}

    ## Placeholder function 

def evaluate_model_performance() -> float:
    """
    Placeholder evaluation hook.

    In production, this would evaluate the latest deployed model
    against newly labeled validation data.
    """
    metadata = get_latest_model_metadata()

    return metadata.get("validation_accuracy", 1.0)

def deploy_latest_model() -> bool:
    """
    Deploy the latest trained model using deploy.sh via WSL.
    """

    if not DEPLOY_SCRIPT.exists():
        logger.error(f"Deployment script not found at {DEPLOY_SCRIPT}")
        return False

    try:

        logger.info(
            f"Invoking deployment script via WSL: {DEPLOY_SCRIPT}"
        )

        # Convert Windows path to WSL/Linux-compatible /mnt/<drive>/... path
        #project_root_wsl = windows_to_wsl_path(PROJECT_ROOT)

                # -------------------------------------------------
        # Windows local environment
        # -------------------------------------------------
        if os.name == "nt":

            project_root_wsl = windows_to_wsl_path(PROJECT_ROOT)

            result = subprocess.run(
                [
                    "wsl",
                    "bash",
                    "-c",
                    f"cd {project_root_wsl} && ./deploy/deploy.sh"
                ],
                check=True,
                capture_output=True,
                text=True
            )

        # -------------------------------------------------
        # Linux / EC2 environment
        # -------------------------------------------------
        else:

            result = subprocess.run(
                [
                    "bash",
                    str(DEPLOY_SCRIPT)
                ],
                check=True,
                capture_output=True,
                text=True
            )

        logger.info("Deployment completed successfully.")

        logger.info(f"Deployment stdout:\n{result.stdout}")

        return True

    except subprocess.CalledProcessError as e:

        logger.error(
            f"Deployment failed with exit code {e.returncode}"
        )

        logger.error(f"Deployment stderr:\n{e.stderr}")

        return False

def verify_deployment(
    retries: int = 10,
    delay_seconds: float = 5.0,
    startup_wait: float = 10.0,
) -> bool:
    """
    Verify deployed inference service health endpoint.

    Docker containers take several seconds to start after deploy.sh returns.
    This function waits `startup_wait` seconds first, then polls the /health
    endpoint up to `retries` times (with `delay_seconds` between attempts)
    before giving up.
    """
    logger.info(
        f"Waiting {startup_wait}s for service to start before health check..."
    )
    time.sleep(startup_wait)

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(
                "http://localhost:8000/health",
                timeout=10
            )
            if response.status_code == 200:
                logger.info(
                    f"Deployment verification succeeded on attempt {attempt}."
                )
                return True
            else:
                logger.warning(
                    f"Health check attempt {attempt}/{retries}: "
                    f"HTTP {response.status_code}"
                )
        except Exception as e:
            logger.warning(
                f"Health check attempt {attempt}/{retries} failed: {e}"
            )

        if attempt < retries:
            time.sleep(delay_seconds)

    logger.error(
        f"Deployment verification failed after {retries} attempts."
    )
    return False
# ---------------------------------------------------------------------------
# Core Orchestration Function
# ---------------------------------------------------------------------------
def run(reason: str):
    """
    Main entry point invoked programmatically by the ingestion pipeline.
    Orchestrates the model retraining process safely without crashing the caller.
    """
    logger.info(f"Retraining orchestrated. Reason: {reason}")
    
    # 1. Increment Prometheus counter
    RETRAIN_COUNT_TOTAL.inc()
    
    # 2. Send 'Retraining Started' Slack alert
    # The ingestion pipeline sends the initial detection alert. 
    # We send an explicit "started" notification here to indicate the orchestrator took over.
    start_msg = (
        f":rocket: *[MLOps Retraining]* Model retraining started.\n"
        f"*Reason:* {reason}\n"
        f"*Timestamp:* {datetime.now(timezone.utc).isoformat()}"
    )
    send_slack_notification(start_msg)
    
    # -------------------------------------------------------------------
    # Capture currently deployed model accuracy
    # -------------------------------------------------------------------
    previous_metadata = get_latest_model_metadata()

    previous_accuracy = previous_metadata.get(
        "validation_accuracy",
        0.0
    )

    logger.info(
        f"Current deployed model validation accuracy: {previous_accuracy}"
    )
    
    # 3. Trigger Model Retraining Programmatically
    
    # We use subprocess to isolate the heavy ML training memory from the 
    # long-running ingestion polling loop, and to avoid Prometheus port collisions.
    train_script = Path(__file__).parent / "train.py"
    
    try:
        logger.info("Invoking training pipeline via subprocess...")
        result = subprocess.run(
            [sys.executable, str(train_script)],
            check=True,
            capture_output=True,
            text=True
        )
        logger.info("Training pipeline completed successfully.")
        logger.debug(f"Training stdout:\n{result.stdout}")
        
        # 4. Extract latest model metadata from registry
        metadata = get_latest_model_metadata()

        version = metadata.get("version", "Unknown")

        new_accuracy = metadata.get("validation_accuracy", 0.0)

        logger.info(
            f"Previous accuracy: {previous_accuracy} | "
            f"New accuracy: {new_accuracy}"
        )
        
        # -------------------------------------------------------------------
        # Compare model performance
        # Deploy ONLY if new model performs better
        # -------------------------------------------------------------------
        if new_accuracy > previous_accuracy:

            logger.info(
                "New model outperformed existing model. "
                "Starting deployment..."
            )

            deployment_success = deploy_latest_model()

            if deployment_success:

                success_msg = (
                    f":white_check_mark: *[MLOps Retraining]* "
                    f"Retraining and deployment completed successfully.\n"
                    f"*New Model Version:* v{version}\n"
                    f"*Previous Accuracy:* {previous_accuracy}\n"
                    f"*New Accuracy:* {new_accuracy}\n"
                    f"*Deployment:* Successful\n"
                    f"*Timestamp:* "
                    f"{datetime.now(timezone.utc).isoformat()}"
                )

            else:

                success_msg = (
                    f":warning: *[MLOps Retraining]* "
                    f"Retraining succeeded but deployment FAILED.\n"
                    f"*New Model Version:* v{version}\n"
                    f"*Previous Accuracy:* {previous_accuracy}\n"
                    f"*New Accuracy:* {new_accuracy}\n"
                    f"*Timestamp:* "
                    f"{datetime.now(timezone.utc).isoformat()}"
                )

        else:

            logger.info(
                "New model did not outperform deployed model. "
                "Skipping deployment."
            )

            success_msg = (
                f":warning: *[MLOps Retraining]* "
                f"Retraining completed but deployment skipped.\n"
                f"*Reason:* New model accuracy did not improve.\n"
                f"*Previous Accuracy:* {previous_accuracy}\n"
                f"*New Accuracy:* {new_accuracy}\n"
                f"*Timestamp:* "
                f"{datetime.now(timezone.utc).isoformat()}"
            )
            
        send_slack_notification(success_msg)
        
    except subprocess.CalledProcessError as e:
        # 6. Gracefully handle training script failures
        logger.error(f"Training pipeline failed with exit code {e.returncode}")
        logger.error(f"Training stderr:\n{e.stderr}")
        
        failure_msg = (
            f":x: *[MLOps Retraining]* Model retraining FAILED.\n"
            f"*Reason:* Training script exited with code {e.returncode}\n"
            f"*Timestamp:* {datetime.now(timezone.utc).isoformat()}\n"
            f"Check logs for details."
        )
        send_slack_notification(failure_msg)
        
    except Exception as e:
        # Catch any other unexpected orchestration errors
        logger.error(f"An unexpected error occurred during retraining orchestration: {e}")
        
        error_msg = (
            f":x: *[MLOps Retraining]* Model retraining FAILED.\n"
            f"*Error:* {str(e)}\n"
            f"*Timestamp:* {datetime.now(timezone.utc).isoformat()}"
        )
        send_slack_notification(error_msg)

def trigger_retraining(reason: str):
    """
    Public alias for run().

    Importable entry point so the ingestion pipeline and FastAPI /retrain
    endpoint can call retraining without going through argparse.

    Args:
        reason: One of 'low_accuracy', 'distribution_drift', 'schema_change',
                or any free-text string when called programmatically.
    """
    run(reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Manually trigger the MLOps model retraining pipeline."
    )
    parser.add_argument(
        "--reason",
        choices=["low_accuracy", "distribution_drift", "schema_change"],
        default="low_accuracy",
        help="Reason for triggering retraining.",
    )
    args = parser.parse_args()
    run(reason=args.reason)