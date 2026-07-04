"""
train.py
--------
Core ML Training Pipeline for Part 2 of the MLOps project.
Loads Parquet batches, handles preprocessing, trains a binary classifier,
and manages model versioning, registry, and evaluation artifacts.
"""

import os
import glob
import json
import logging
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.impute import SimpleImputer
from prometheus_client import start_http_server
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from exporter.metrics import MODEL_ACCURACY

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
BATCHES_DIR = DATA_DIR / "batches"

MODEL_DIR = Path(os.getenv("MODEL_DIR", "model"))
ARTIFACTS_DIR = MODEL_DIR / "artifacts"
METRICS_DIR = MODEL_DIR / "metrics"
PLOTS_DIR = MODEL_DIR / "plots"
REGISTRY_PATH = MODEL_DIR / "model_registry.json"
HISTORY_PATH = METRICS_DIR / "training_history.csv"

# Configurable thresholds
TARGET_ACCURACY = float(os.getenv("TARGET_ACCURACY", "0.80"))
MAX_ATTEMPTS = int(os.getenv("MAX_TRAINING_ATTEMPTS", "10"))

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------
# Metrics are now centrally imported from exporter.metrics
# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
def setup_logging():
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

logger = setup_logging()

# ---------------------------------------------------------------------------
# Core Pipeline Functions
# ---------------------------------------------------------------------------

def ensure_directories():
    """Ensure all required output directories exist."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Output directories verified.")

def load_and_validate_data() -> pd.DataFrame:
    """
    Loads all Parquet batch files, validates schema consistency,
    and returns a concatenated DataFrame.
    """
    logger.info(f"Loading Parquet files from {BATCHES_DIR}")
    files = sorted(glob.glob(str(BATCHES_DIR / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {BATCHES_DIR}")
    
    dfs = []
    base_columns = None
    
    for f in files:
        try:
            df = pd.read_parquet(f)
            cols = set(df.columns)
            
            # Validate schema consistency
            if base_columns is None:
                base_columns = cols
            else:
                if cols != base_columns:
                    logger.warning(f"Schema inconsistency found in {f}. Expected {base_columns}, got {cols}.")
                    
            dfs.append(df)
        except Exception as e:
            logger.error(f"Failed to read file {f}: {e}")
            
    combined_df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Loaded {len(dfs)} batches. Total records: {len(combined_df)}")
    return combined_df

def preprocess_data(df: pd.DataFrame):
    """
    Handles missing values safely and separates features from labels.
    
    Why preprocessing is done: ML models require clean, numeric data. Missing values
    can cause training to fail, and we must ensure no system/provenance columns 
    (like '__batch_number') leak into the feature set.
    """
    logger.info("Preprocessing data...")
    
    # Separate features and labels
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if "label" not in df.columns:
        raise ValueError("Target column 'label' not found in dataset.")
        
    X = df[feature_cols].copy()
    y = df["label"].copy()
    
    # Handle missing values: median imputation for continuous features
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    logger.info(f"Features extracted: {X_imputed.columns.tolist()}")
    return X_imputed, y, imputer, feature_cols


def get_next_version() -> int:
    """Read the model registry to determine the next sequential model version."""
    if REGISTRY_PATH.exists():
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                registry = json.load(f)
                if registry:
                    # Registry is a list of dicts, get the max version
                    last_version = max([entry.get("version", 0) for entry in registry])
                    return last_version + 1
        except json.JSONDecodeError:
            logger.warning("Model registry is corrupt or empty. Starting from version 1.")
    return 1

def save_plots(history_records, y_val, y_pred, model, X_val):
    """
    Generate and save evaluation plots.
    """
    logger.info("Generating evaluation plots...")
    
    # 1. Accuracy Curve Plot
    # What this plot represents: Shows how training and validation accuracy evolve across 
    # different training attempts. Helps identify underfitting or overfitting trends.
    plt.figure(figsize=(8, 5))
    attempts = [r["attempt"] for r in history_records]
    val_accs = [r["val_accuracy"] for r in history_records]
    train_accs = [r["train_accuracy"] for r in history_records]
    
    plt.plot(attempts, train_accs, marker='o', label='Train Accuracy')
    plt.plot(attempts, val_accs, marker='s', label='Validation Accuracy')
    plt.axhline(y=TARGET_ACCURACY, color='r', linestyle='--', label=f'Target ({TARGET_ACCURACY})')
    plt.title('Accuracy Curve over Training Attempts')
    plt.xlabel('Attempt')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOTS_DIR / "accuracy_curve.png", bbox_inches='tight')
    plt.close()
    
    # 2. Confusion Matrix Plot
    # What this plot represents: Shows the counts of true positive, false positive, 
    # true negative, and false negative predictions. Helps understand model classification errors.
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_val, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix (Best Model)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", bbox_inches='tight')
    plt.close()
    
    

def main():
    # Start Prometheus metrics endpoint
    start_http_server(8002)
    logger.info("Prometheus metrics endpoint started on port 8002")

    ensure_directories()
    
    # Load and preprocess
    df = load_and_validate_data()
    X, y, imputer, feature_cols = preprocess_data(df)
    
    # Why train/validation split is used: To evaluate the model on unseen data
    # and ensure it actually generalizes to real-world scenarios instead of just 
    # memorizing the training dataset.
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    logger.info(f"Data split - Train: {X_train.shape[0]}, Validation: {X_val.shape[0]}")
    
    best_model = None
    best_val_acc = 0.0
    best_train_acc = 0.0
    best_params = {}
    best_y_pred = None
    
    history_records = []
    
    logger.info(f"Starting training loop. Target Accuracy: {TARGET_ACCURACY}, Max Attempts: {MAX_ATTEMPTS}")
    
    # Training Loop
    for attempt in range(1, MAX_ATTEMPTS + 1):
        # Varying hyperparameters slightly per attempt to simulate a grid search
        # and improve chances of crossing the accuracy threshold.
        n_estimators = 50 + (attempt * 25)
        max_depth = 5 + attempt
        params = {"n_estimators": n_estimators, "max_depth": max_depth, "random_state": 42 * attempt}
        
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        
        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)
        
        logger.info(f"Attempt {attempt}/{MAX_ATTEMPTS} - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        # Record training history
        record = {
            "attempt": attempt,
            "val_accuracy": round(val_acc, 4),
            "train_accuracy": round(train_acc, 4),
            "hyperparameters": str(params),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        history_records.append(record)
        
        # Keep track of the best performing model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_train_acc = train_acc
            best_model = model
            best_params = params
            best_y_pred = val_pred
            
        # CRITICAL FIX: Stopping Condition
        # Why validation accuracy is used: Validation accuracy measures how well the model generalizes 
        # to unseen data. Training accuracy is unreliable because a model can simply memorize the training 
        # set (overfitting) while performing poorly in reality. 
        # Therefore, the stopping condition MUST explicitly use val_acc >= TARGET_ACCURACY.
        if val_acc >= TARGET_ACCURACY:
            logger.info(f"Target validation accuracy (>= {TARGET_ACCURACY}) reached! Stopping training.")
            break
            
    if best_val_acc < TARGET_ACCURACY:
        logger.warning(
            f"Failed to reach target validation accuracy {TARGET_ACCURACY} after {MAX_ATTEMPTS} attempts. "
            f"Continuing using the best achieved model with Val Acc: {best_val_acc:.4f}"
        )
        
    # Safety Check: ensure a model was trained
    if best_model is None:
        logger.error("Training completely failed. No model was generated.")
        raise RuntimeError("Training completely failed. No model was generated.")
        
    # Save History CSV
    history_df = pd.DataFrame(history_records)
    
    # Append to existing history if it exists
    if HISTORY_PATH.exists():
        existing_history = pd.read_csv(HISTORY_PATH)
        history_df = pd.concat([existing_history, history_df], ignore_index=True)
        
    history_df.to_csv(HISTORY_PATH, index=False)
    logger.info(f"Training history saved to {HISTORY_PATH}")
    
    # Export Classification Report
    report_dict = classification_report(y_val, best_y_pred, output_dict=True)
    report_path = METRICS_DIR / "classification_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    # Save human-readable classification report
    report_text = classification_report(y_val, best_y_pred)

    report_text_path = METRICS_DIR / "classification_report.txt"

    with open(report_text_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    logger.info(f"Text classification report saved to {report_text_path}")
    logger.info(f"Classification report saved to {report_path}")
    
    # Save Evaluation Plots
    save_plots(history_records, y_val, best_y_pred, best_model, X_val)
    
    # Why model versioning matters: Versioning allows us to safely roll back to previous 
    # models if a deployment fails. It provides traceability for what model ran when.
    version = get_next_version()
    model_filename = f"model_v{version}.pkl"
    model_filepath = ARTIFACTS_DIR / model_filename
    
    # Save the full model pipeline artifact
    # This is required so inference later uses the exact same preprocessing pipeline.
    artifact = {
        "model": best_model,
        "imputer": imputer,
        "feature_columns": feature_cols,
        "version": version,
        "validation_accuracy": best_val_acc
    }
    joblib.dump(artifact, model_filepath)
    logger.info(f"Full model pipeline artifact successfully saved to {model_filepath}")
    
    # Why model registry exists: It acts as a single source of truth for all trained models.
    # The serving layer relies on this registry to automatically load the latest and best model.
    registry_entry = {
        "version": version,
        "filename": model_filename,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "validation_accuracy": round(best_val_acc, 4),
        "train_accuracy": round(best_train_acc, 4),
        "algorithm": best_model.__class__.__name__,
        "dataset_size": len(df),
        "hyperparameters": best_params
    }
    
    registry = []
    if REGISTRY_PATH.exists():
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                registry = json.load(f)
        except json.JSONDecodeError:
            pass
            
    registry.append(registry_entry)
    
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    logger.info(f"Model registry updated at {REGISTRY_PATH}")
    
    # Expose model metrics using Prometheus
    MODEL_ACCURACY.set(best_val_acc)
    logger.info(f"Prometheus metrics exposed: Accuracy={best_val_acc:.4f}")
    logger.info("Model training pipeline completed successfully.")

if __name__ == "__main__":
    main()
