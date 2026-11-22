"""Exercise all configured analyses without storing or loading study data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from serial_6mwt.analysis import evaluate, load_config
from serial_6mwt.design import draw_rows, make_plan
from serial_6mwt.metrics import summarize_intervals


def test_both_resampling_paths_for_all_tasks():
    config = load_config(Path(__file__).parents[1] / "analysis.toml")
    config["cv"].update(outer_folds=3, inner_folds=2, outer_seeds=[2, 7])
    config["bootstrap"].update(bootstrap_replicates=3, refit_replicates=3)
    config["execution"]["workers"] = 1
    for name, search in config["search"].items():
        if search["inner_repeats"]:
            search["inner_repeats"] = 1
        for estimator in search["estimators"]:
            estimator["grid"] = {key: values[:1] for key, values in estimator["grid"].items()}
        if name == "nested":
            search.update(feature_counts=[4], pca_components=[3],
                          clinical_digital_quotas=[[2, 2]], include_all=False)
    rng = np.random.default_rng(62)
    n = 120
    frame = pd.DataFrame({name: rng.normal(size=n) for names in config["feature_blocks"].values() for name in names})
    frame["participant_id"] = np.arange(n)
    frame["baseline_lvef_percent"] = 45
    frame["followup_lvef_percent"] = 47 + rng.permutation(np.tile([0.0, 2.0, 4.0], n // 3))
    frame.loc[frame.index[:3], config["fixed_features"]["M1"][0]] = np.nan
    for task, settings in config["tasks"].items():
        result = evaluate(frame, config, task, ["bootstrap", "refit"])
        assert set(result["intervals"].resampling) == {"bootstrap", "refit"}
        assert set(result["intervals"].model) == set(settings["models"])
        assert set(zip(result["paired_intervals"].model_a, result["paired_intervals"].model_b)) == set(map(tuple, settings["pairs"]))
        metrics = result["metric_draws"]
        assert metrics.groupby(["resampling","replicate"]).plan_id.nunique().eq(1).all()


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
