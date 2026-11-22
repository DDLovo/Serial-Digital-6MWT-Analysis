"""Metrics, percentile intervals, and aligned paired contrasts."""

import numpy as np
import pandas as pd
from sklearn import metrics


def score_predictions(y, scores, binary, cutoff):
    if not binary:
        return {
            "rmse": float(np.sqrt(metrics.mean_squared_error(y, scores))),
            "r2": float(metrics.r2_score(y, scores, force_finite=False)) if np.ptp(y) else np.nan,
        }
    tn, fp, fn, tp = metrics.confusion_matrix(y, scores >= cutoff, labels=[0, 1]).ravel()
    return {
        "auroc": float(metrics.roc_auc_score(y, scores)),
        "average_precision": float(metrics.average_precision_score(y, scores)),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        "npv": tn / (tn + fn) if tn + fn else np.nan,
    }


def point_summary(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else np.nan


def percentile_interval(values, confidence):
    valid = np.asarray(values)[np.isfinite(values)]
    tail = (1 - confidence) / 2
    low, high = np.quantile(valid, [tail, 1 - tail]) if len(valid) else (np.nan, np.nan)
    return {"lower": float(low), "upper": float(high), "valid_draws": int(len(valid))}


def summarize_intervals(points, draws, pairs, confidence, attempted=None):
    """Construct marginal and paired intervals from matching draw and fold IDs."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence level must lie in (0, 1).")
    models = list(points.model.unique())
    metrics = list(points.metric.unique())
    if any(a == b or a not in models or b not in models for a, b in pairs):
        raise ValueError("Each contrast must specify two distinct models present in this run.")
    if draws.plan_id.isna().any() or draws.groupby(["resampling", "replicate"]).plan_id.nunique().ne(1).any():
        raise ValueError("Models within a replicate must share a resampling and fold plan.")
    if not set(draws.model) <= set(models) or not set(draws.metric) <= set(metrics):
        raise ValueError("The draw table contains unknown models or metrics.")

    marginal, paired = [], []
    modes = attempted if attempted is not None else draws.resampling.unique()
    for mode in modes:
        records = draws[draws.resampling == mode]
        successful = records.replicate.nunique()
        count = attempted[mode] if attempted is not None else successful
        if successful > count:
            raise ValueError("More successful draws were recorded than attempts.")
        if len(records) != successful * len(models) * len(metrics):
            raise ValueError("Every model and metric must have a record for each successful replicate.")
        for metric in metrics:
            table = records[records.metric == metric].pivot(index="replicate", columns="model", values="value")
            table = table.reindex(columns=models)
            original = points[points.metric == metric].pivot(index="repeat", columns="model", values="value")
            identity = dict(resampling=mode, metric=metric, attempted_draws=count)
            for model, values in table.items():
                marginal.append(dict(**identity, model=model, estimate=point_summary(original[model]),
                                     **percentile_interval(values, confidence)))
            for left, right in pairs:
                paired.append(dict(**identity, model_a=left, model_b=right,
                                   estimate=point_summary(original[left] - original[right]),
                                   **percentile_interval(table[left] - table[right], confidence)))
    statistics = ["estimate", "lower", "upper", "valid_draws", "attempted_draws"]
    return (
        pd.DataFrame(marginal, columns=["resampling", "metric", "model", *statistics]),
        pd.DataFrame(paired, columns=["resampling", "metric", "model_a", "model_b", *statistics]),
    )
