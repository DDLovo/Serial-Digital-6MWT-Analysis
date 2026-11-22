"""Exercise all configured analyses without storing or loading study data."""

import numpy as np
import pandas as pd
import pytest

from serial_6mwt.analysis import evaluate
from serial_6mwt.design import draw_rows, make_plan
from serial_6mwt.metrics import summarize_intervals


@pytest.fixture
def synthetic_settings():
    logistic = {"family": "logistic", "grid": {"C": [0.4]}}
    tuning = {
        "inner_repeats": 1,
        "inner_score": "mean_fold",
        "selection_rule": "highest_score",
        "near_best_tolerance": 0.0,
        "score_scale": "probability",
    }
    comparison = {"models": ["a", "b"], "pairs": [["b", "a"]]}
    return {
        "data": {"participant_id": "id", "baseline": "baseline", "followup": "followup", "excluded_columns": []},
        "thresholds": {"primary": 2.0, "secondary": 4.0},
        "metrics": {"classification_cutoff": 0.5},
        "cv": {"outer_folds": 3, "inner_folds": 2, "outer_seeds": [2, 7],
               "inner_seed_base": 100, "inner_repeat_stride": 10},
        "bootstrap": {"bootstrap_replicates": 3, "refit_replicates": 3, "confidence_level": 0.95,
                      "prediction_seed_base": 51, "refit_seed_base": 61,
                      "refit_outer_seed_base": 71, "refit_inner_seed_base": 81},
        "execution": {"workers": 1, "threads_per_worker": 1},
        "preprocessing": {"clinical_block": "baseline_features", "max_missing_fraction": 0.5,
                          "max_within_block_correlation": 0.95, "constant_tolerance": 1e-9,
                          "margin_scale_floor": 1e-9, "pca_solver": "full", "ridge_ranker": {"C": 0.4}},
        "feature_blocks": {"baseline_features": ["x1", "x2"], "test_features": ["x3", "x4"]},
        "fixed_features": {"a": ["x1", "x2"], "b": ["x1", "x3"]},
        "model_blocks": {"a": ["baseline_features"], "b": ["baseline_features", "test_features"]},
        "search": {
            "prespecified": {"inner_repeats": 0, "score_scale": "probability", "estimators": [logistic]},
            "fixed": {**tuning, "estimators": [logistic]},
            "nested": {**tuning, "inner_score": "pooled_repeat", "score_scale": "normalized_margin",
                       "rankers": ["anova", "univariate_auc", "ridge_coefficients"], "feature_counts": [1, 2],
                       "pca_components": [1], "clinical_digital_quotas": [[1, 1]], "include_all": True,
                       "estimators": [logistic, {"family": "lda", "grid": {"solver": ["lsqr"], "shrinkage": [0.2]}}]},
            "regression": {**tuning, "score_scale": "response",
                           "estimators": [{"family": "ridge", "grid": {"alpha": [2.0]}}]},
        },
        "tasks": {
            "fixed": {**comparison, "endpoint": "primary", "search": "prespecified"},
            "fixed_tuned": {**comparison, "endpoint": "primary", "search": "fixed"},
            "nested": {**comparison, "endpoint": "primary", "search": "nested"},
            "secondary": {**comparison, "endpoint": "secondary", "search": "fixed"},
            "continuous": {**comparison, "endpoint": "continuous", "search": "regression"},
        },
    }


def test_both_resampling_paths_for_all_tasks(synthetic_settings):
    config = synthetic_settings
    rng = np.random.default_rng(62)
    n = 120
    frame = pd.DataFrame({name: rng.normal(size=n) for names in config["feature_blocks"].values() for name in names})
    frame["id"] = np.arange(n)
    frame["baseline"] = 50
    frame["followup"] = 50 + rng.permutation(np.tile([0.0, 2.0, 4.0], n // 3))
    frame.loc[frame.index[:3], "x1"] = np.nan
    for task, settings in config["tasks"].items():
        result = evaluate(frame, config, task, ["bootstrap", "refit"])
        assert set(result["intervals"].resampling) == {"bootstrap", "refit"}
        assert set(result["intervals"].model) == set(settings["models"])
        assert set(zip(result["paired_intervals"].model_a, result["paired_intervals"].model_b)) == set(map(tuple, settings["pairs"]))
        metrics = result["metric_draws"]
        assert set(metrics.resampling) == {"bootstrap", "refit"}
        assert metrics.groupby(["resampling", "replicate"]).plan_id.nunique().eq(1).all()


def test_resampled_subjects_never_cross_folds():
    outcomes = np.repeat([0, 1], 80)
    draw = draw_rows(outcomes, True, 12)
    assert len(np.unique(draw)) < len(draw)
    cv = {"outer_folds": 3, "inner_folds": 2, "inner_repeat_stride": 10}
    plan = make_plan(outcomes[draw], draw, True, cv, 4, 9, 2, grouped=True)
    for fold in plan:
        assert not set(draw[fold.train]) & set(draw[fold.test])
        for repeat in fold.inner:
            for train, test in repeat:
                assert not set(draw[fold.train[train]]) & set(draw[fold.train[test]])


def test_paired_interval_uses_matched_differences():
    points = pd.DataFrame({"repeat": [0, 0], "metric": "auroc", "model": ["a", "b"], "value": [0.7, 0.6]})
    draws = pd.DataFrame({"resampling": "refit", "metric": "auroc",
                         "replicate": [0, 0, 1, 1], "plan_id": ["p", "p", "q", "q"],
                         "model": ["a", "b", "a", "b"], "value": [0.6, 0.5, 0.8, 0.7]})
    _, paired = summarize_intervals(points, draws, [["a","b"]], .95)
    assert np.allclose(paired[["estimate","lower","upper"]], .1)
    draws.loc[1, "plan_id"] = "different"
    with pytest.raises(ValueError, match="share"):
        summarize_intervals(points, draws, [["a","b"]], .95)


def test_invalid_draws_preserve_interval_rows():
    points = pd.DataFrame({"repeat": [0, 0], "metric": "auroc", "model": ["a", "b"], "value": [0.7, 0.6]})
    draws = pd.DataFrame(columns=["resampling", "metric", "replicate", "plan_id", "model", "value"])
    marginal, paired = summarize_intervals(points, draws, [["a", "b"]], .95, {"refit": 3})
    assert len(marginal) == 2
    assert paired.loc[0, "valid_draws"] == 0
    assert paired.loc[0, "attempted_draws"] == 3
    assert np.isnan(paired.loc[0, "lower"])
