"""Per-prediction explainability helpers for linear and calibrated pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from src.features import extract_signal_flags


def _extract_linear_coefs(pipeline: Pipeline) -> np.ndarray | None:
    clf = pipeline.named_steps.get("clf")
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_[0], dtype=np.float64)
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = []
        for cc in clf.calibrated_classifiers_:
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coefs.append(np.asarray(est.coef_[0], dtype=np.float64))
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def explain_text(pipeline: Pipeline, text: str, top_k: int = 5) -> dict[str, Any]:
    """Return top contributing terms and triggered security flags for one message."""
    flags = extract_signal_flags(text)
    triggered = [name for name, active in flags.items() if active]

    coefs = _extract_linear_coefs(pipeline)
    if coefs is None:
        return {"top_terms": [], "triggered_flags": triggered}

    feature_union = pipeline.named_steps["features"]
    scaler = pipeline.named_steps.get("scaler")
    vec = feature_union.transform([text])
    if scaler is not None:
        vec = scaler.transform(vec)

    feature_names = feature_union.get_feature_names_out()
    contributions = vec.multiply(coefs).tocsr()
    row_indices = contributions.indices
    row_values = contributions.data

    if len(row_values) == 0:
        return {"top_terms": [], "triggered_flags": triggered}

    order = np.argsort(row_values)[::-1]
    top_terms: list[str] = []
    seen: set[str] = set()
    for idx in order:
        if row_values[idx] <= 0:
            break
        raw_name = str(feature_names[row_indices[idx]])
        clean_name = raw_name.split("__", 1)[-1].strip()
        if clean_name and clean_name not in seen:
            seen.add(clean_name)
            top_terms.append(clean_name)
        if len(top_terms) >= top_k:
            break

    return {"top_terms": top_terms, "triggered_flags": triggered}
