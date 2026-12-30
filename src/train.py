"""Model training, comparison, threshold tuning, and artifact serialization."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.features import build_feature_union

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "sample_messages.csv"
DEFAULT_ARTIFACT_DIR = BASE_DIR / "artifacts"


def load_dataset(path: Path, text_col: str, label_col: str) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Expected columns '{text_col}' and '{label_col}', found {list(df.columns)}")
    df = df[[text_col, label_col]].dropna()
    texts = df[text_col].astype(str).tolist()
    labels_raw = df[label_col]
    if labels_raw.dtype == object:
        mapping = {"ham": 0, "legit": 0, "legitimate": 0, "0": 0, "spam": 1, "phishing": 1, "1": 1}
        labels = labels_raw.astype(str).str.strip().str.lower().map(mapping)
        if labels.isna().any():
            raise ValueError("Unrecognized string labels; use 0/1 or ham/spam/phishing.")
        y = labels.astype(int).to_numpy()
    else:
        y = labels_raw.astype(int).to_numpy()
    return texts, y


def build_candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("features", build_feature_union()),
                ("scaler", StandardScaler(with_mean=False)),
                ("clf", LogisticRegression(C=1.5, class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "calibrated_linear_svc": Pipeline(
            [
                ("features", build_feature_union()),
                ("scaler", StandardScaler(with_mean=False)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, class_weight="balanced", random_state=42),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
    }


def tune_threshold(y_true: np.ndarray, probs: np.ndarray, min_precision: float = 0.90) -> dict[str, float]:
    """Select the lowest threshold achieving at least `min_precision` to maximize recall."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    best_threshold = 0.5
    best_f1 = -1.0
    best_precision = 0.0
    best_recall = 0.0

    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if p >= min_precision:
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(t)
                best_precision = float(p)
                best_recall = float(r)

    if best_f1 < 0:
        for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(t)
                best_precision = float(p)
                best_recall = float(r)

    return {
        "threshold": round(best_threshold, 4),
        "precision": round(best_precision, 4),
        "recall": round(best_recall, 4),
        "f1": round(best_f1, 4),
    }


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    text_col: str = "text",
    label_col: str = "label",
    min_precision: float = 0.90,
) -> dict[str, Any]:
    texts, y = load_dataset(data_path, text_col, label_col)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.25, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates()
    cv_summary: dict[str, dict[str, float]] = {}

    best_name = ""
    best_score = -1.0
    best_pipeline: Pipeline | None = None

    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="average_precision")
        mean_ap = float(np.mean(scores))
        std_ap = float(np.std(scores))
        cv_summary[name] = {"cv_pr_auc_mean": round(mean_ap, 4), "cv_pr_auc_std": round(std_ap, 4)}
        if mean_ap > best_score:
            best_score = mean_ap
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None
    # Tune decision threshold on out-of-fold CV probabilities to avoid test-set leakage.
    oof_probs = cross_val_predict(
        best_pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    tuned = tune_threshold(y_train, oof_probs, min_precision=min_precision)
    threshold = tuned["threshold"]

    best_pipeline.fit(X_train, y_train)
    probs = best_pipeline.predict_proba(X_test)[:, 1]

    y_pred_tuned = (probs >= threshold).astype(int)
    y_pred_default = (probs >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_tuned).ravel()

    metrics: dict[str, Any] = {
        "model_version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(data_path),
        "samples": {"total": len(texts), "train": len(X_train), "test": len(X_test)},
        "positive_rate": round(float(np.mean(y)), 4),
        "selected_model": best_name,
        "cv_comparison": cv_summary,
        "threshold": threshold,
        "target_min_precision": min_precision,
        "test_metrics_at_default_0_5": {
            "precision": round(float(precision_score(y_test, y_pred_default, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred_default, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred_default, zero_division=0)), 4),
        },
        "test_metrics": {
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "precision": round(float(precision_score(y_test, y_pred_tuned, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred_tuned, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred_tuned, zero_division=0)), 4),
            "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        },
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best_pipeline, "metrics": metrics}, artifact_dir / "pipeline.joblib")
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PhishGuard detector.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--min-precision", type=float, default=0.90)
    args = parser.parse_args()

    metrics = train_and_evaluate(
        data_path=args.data,
        artifact_dir=args.artifacts,
        text_col=args.text_col,
        label_col=args.label_col,
        min_precision=args.min_precision,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
