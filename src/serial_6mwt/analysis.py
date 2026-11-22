"""Run repeated validation and both forms of participant bootstrap."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .design import SplitError, draw_rows, make_plan, plan_digest
from .metrics import score_predictions, summarize_intervals
from .modeling import candidates, out_of_fold


@dataclass(frozen=True)
class ModelInputs:
    names: tuple[str, ...]
    x: np.ndarray
    blocks: tuple[str, ...]
    grid: list


def load_config(path: Path):
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _numeric(series):
    converted = pd.to_numeric(series, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(converted).any():
        raise ValueError(f"Infinite value in {series.name}.")
    return converted


def _inputs(frame, config, task, section):
    data = config["data"]
    identifiers = frame[data["participant_id"]]
    if identifiers.isna().any() or identifiers.duplicated().any():
        raise ValueError("Input must contain one uniquely identified row per participant.")
    baseline = _numeric(frame[data["baseline"]])
    followup = _numeric(frame[data["followup"]])
    delta = followup - baseline
    if not np.isfinite(delta).all():
        raise ValueError("Complete baseline and follow-up outcomes are required.")
    outcome = config["tasks"][task]
    binary = outcome["endpoint"] != "continuous"
    y = (delta >= config["thresholds"][outcome["endpoint"]]).astype(int) if binary else delta
    by_block = config["feature_blocks"]
    registered = [column for block in by_block.values() for column in block]
    protected = {data["participant_id"], data["baseline"], data["followup"], *data["excluded_columns"]}
    if len(registered) != len(set(registered)) or protected.intersection(registered):
        raise ValueError("Predictors must belong to exactly one block and exclude identifiers and outcome fields.")
    block_for = {column: b for b, columns in by_block.items() for column in columns}
    nested = outcome["search"] == "nested"
    inputs = {}
    for model in outcome["models"]:
        source = outcome.get("feature_sources", {}).get(model, model)
        columns = ([column for b in config["model_blocks"][model] for column in by_block[b]]
                   if nested else config["fixed_features"][source])
        if not columns or len(columns) != len(set(columns)) or not set(columns) <= set(block_for):
            raise ValueError(f"Invalid predictor list for {model}.")
        blocks = tuple(block_for[column] for column in columns)
        x = np.column_stack([_numeric(frame[column]) for column in columns])
        model_section = section
        if model in section.get("estimator_grids_by_model", {}):
            if len(section["estimators"]) != 1:
                raise ValueError("Model-specific parameter grids require a single estimator family.")
            estimator = section["estimators"][0]
            grid_override = section["estimator_grids_by_model"][model]
            model_section = {**section, "estimators": [{**estimator, "grid": {**estimator["grid"], **grid_override}}]}
        grid = candidates(model_section, set(blocks), config["preprocessing"]["clinical_block"], nested)
        if not grid:
            raise ValueError(f"The search grid for {model} is empty.")
        inputs[model] = ModelInputs(tuple(columns), x, blocks, grid)
    return y, binary, nested, inputs


def _fit_models(inputs, rows, y, plan, config, section, binary, nested):
    predictions = {}
    audit = []
    for model, supply in inputs.items():
        predictions[model], choices = out_of_fold(
            supply.x[rows], y, plan, supply.grid, supply.blocks,
            config["preprocessing"], section, binary, nested,
        )
        for fold, chosen, indices in choices:
            audit.append({
                "model": model, "outer_fold": fold, "estimator": chosen.family,
                "parameters": chosen.params, "ranking": chosen.representation.method,
                "requested_count": chosen.representation.count, "quota": chosen.representation.quota,
                "predictors": [supply.names[j] for j in indices],
            })
    return predictions, audit


def _rows(values, **metadata):
    return [dict(**metadata, model=model, metric=metric, value=value)
            for model, metrics in values.items() for metric, value in metrics.items()]


def _fixed_draw(y, idx, predictions, binary, cutoff):
    output = {}
    for model, repetitions in predictions.items():
        metrics = [score_predictions(y[idx], scores[idx], binary, cutoff) for scores in repetitions]
        output[model] = {key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]}
    return output


def one_draw(mode, replicate, y, binary, nested, predictions, inputs, config, section, cutoff):
    """Run one shared draw, including one grouped nested CV design for a refit."""
    execution = config["bootstrap"]
    seed_key = "prediction_seed_base" if mode == "bootstrap" else "refit_seed_base"
    rows = draw_rows(y, binary, execution[seed_key] + replicate)
    try:
        if mode == "bootstrap":
            plan_id = plan_digest(rows)
            values = _fixed_draw(y, rows, predictions, binary, cutoff)
        else:
            settings = config["cv"]
            inner_seed = execution["refit_inner_seed_base"] + replicate * settings["outer_folds"]
            outer_seed = execution["refit_outer_seed_base"] + replicate
            plan = make_plan(y[rows], rows, binary, settings, outer_seed, inner_seed, section["inner_repeats"], grouped=True)
            plan_id = plan_digest(rows, plan)
            refitted, _ = _fit_models(inputs, rows, y[rows], plan, config, section, binary, nested)
            values = {m: score_predictions(y[rows], p, binary, cutoff) for m, p in refitted.items()}
    except SplitError as error:
        return [], {"resampling": mode, "replicate": replicate, "reason": str(error)}
    return _rows(values, resampling=mode, replicate=replicate, plan_id=plan_id), None


def evaluate(frame, config, task, modes):
    job = config["tasks"][task]
    section = config["search"][job["search"]]
    y, binary, nested, inputs = _inputs(frame, config, task, section)
    settings = config["cv"]
    resampling = config["bootstrap"]
    modes = tuple(modes)
    if not modes or len(modes) != len(set(modes)) or not set(modes) <= {"bootstrap", "refit"}:
        raise ValueError("Choose distinct resampling modes from bootstrap and refit.")
    attempted = {mode: resampling[f"{mode}_replicates"] for mode in modes}
    if any(count < 1 for count in attempted.values()):
        raise ValueError("Set a positive number of replicates for each requested resampling mode.")
    cutoff = config["metrics"]["classification_cutoff"]
    if not settings["outer_seeds"] or len(set(settings["outer_seeds"])) != len(settings["outer_seeds"]):
        raise ValueError("Specify at least one distinct outer seed.")
    if not 0 < resampling["confidence_level"] < 1:
        raise ValueError("Confidence level must lie in (0, 1).")
    groups = np.arange(len(y))
    points, selections = [], []
    predictions = {m: [] for m in inputs}
    for repeat, seed in enumerate(settings["outer_seeds"]):
        inner_seed = settings["inner_seed_base"] + seed * settings["outer_folds"]
        plan = make_plan(
            y, groups, binary, settings, seed, inner_seed, section["inner_repeats"],
            grouped=job.get("grouped_point_cv", False),
        )
        with threadpool_limits(config["execution"]["threads_per_worker"]):
            fitted, chosen = _fit_models(inputs, groups, y, plan, config, section, binary, nested)
        values = {m: score_predictions(y, p, binary, cutoff) for m, p in fitted.items()}
        points.extend(_rows(values, repeat=repeat, outer_seed=seed))
        selections.extend(dict(repeat=repeat, outer_seed=seed, **a) for a in chosen)
        for model, p in fitted.items():
            predictions[model].append(p)
    point_frame = pd.DataFrame(points)
    draws, failures = [], []
    for mode, count in attempted.items():
        options = {"n_jobs": config["execution"]["workers"], "backend": "loky"}
        with threadpool_limits(config["execution"]["threads_per_worker"]):
            batches = Parallel(**options)(
                delayed(_bounded_draw)(mode, replicate, y, binary, nested, predictions, inputs, config, section, cutoff)
                for replicate in range(count)
            )
        failures.extend(error for _, error in batches if error is not None)
        draws.extend(row for records, _ in batches for row in records)
    draw_frame = pd.DataFrame(draws, columns=["resampling", "replicate", "plan_id", "model", "metric", "value"])
    failure_frame = pd.DataFrame(failures, columns=["resampling", "replicate", "reason"])
    estimates, contrasts = summarize_intervals(
        point_frame, draw_frame, job["pairs"], resampling["confidence_level"], attempted,
    )
    return {
        "point_metrics": point_frame,
        "metric_draws": draw_frame,
        "intervals": estimates,
        "paired_intervals": contrasts,
        "fold_selections": pd.DataFrame(selections),
        "invalid_draws": failure_frame,
    }


def _bounded_draw(mode, replicate, y, binary, nested, predictions, inputs, config, section, cutoff):
    with threadpool_limits(config["execution"]["threads_per_worker"]):
        return one_draw(mode, replicate, y, binary, nested, predictions, inputs, config, section, cutoff)
