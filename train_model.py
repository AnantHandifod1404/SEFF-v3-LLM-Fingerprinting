"""
CLI entry point to train and serialize the SEFF v3 LLM Fingerprinting classifier.

Usage:
    python train_model.py
"""

import os
import pandas as pd

from backend.classifier import train_pipeline
from backend.demo_data import build_benchmark_dataset

DATA_CSV = os.path.join("data", "seff_v3_dataset.csv")
BUNDLE_PATH = os.path.join("models", "seff_v3_bundle.joblib")


def main():
    if os.path.exists(DATA_CSV):
        print(f"Loading existing dataset from {DATA_CSV}...")
        df = pd.read_csv(DATA_CSV)
    else:
        print("Generating SEFF v3 calibrated benchmark dataset via backend.extract_features()...")
        df = build_benchmark_dataset(csv_path=DATA_CSV)

    print(f"Training SEFF v3 classifiers on {len(df)} samples...")
    bundle = train_pipeline(df, save_path=BUNDLE_PATH)

    best = bundle["best_classifier_name"]
    cv_mean = bundle["cv_summary"][best]["mean"]
    cv_std = bundle["cv_summary"][best]["std"]
    test_acc = bundle["test_metrics"][best]["accuracy"]

    print("-" * 60)
    print(f"Best Classifier : {best}")
    print(f"7-Fold CV Acc   : {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"Unseen Test Acc : {test_acc:.4f}")
    print(f"Saved Bundle    : {BUNDLE_PATH}")
    print("-" * 60)


if __name__ == "__main__":
    main()
