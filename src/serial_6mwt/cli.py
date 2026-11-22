"""Command-line entry points. Data and outputs are supplied outside the checkout."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .analysis import evaluate, load_config
from .metrics import summarize_intervals


def _outside_checkout(path):
    path = path.resolve()
    if any((ancestor / ".git").exists() for ancestor in [path,*path.parents]):
        raise ValueError(f"Use a location outside a Git checkout: {path}")
    return path


def _write(directory, tables):
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in tables.items():
        output = data.copy()
        for field in ("predictors","parameters","quota"):
            if field in output:
                output[field] = output[field].map(json.dumps)
        output.to_csv(directory / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Fit and evaluate one or all configured tasks.")
    run.add_argument("--input", required=True, type=Path)
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--task", action="append", help="Repeat to request multiple configured tasks.")
    run.add_argument("--resampling", choices=["bootstrap","refit","both"], default="both")
    paired = commands.add_parser("paired", help="Recompute paired intervals from externally saved run tables.")
    paired.add_argument("--config", required=True, type=Path)
    paired.add_argument("--task", required=True)
    paired.add_argument("--run-directory", required=True, type=Path)
    paired.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    try:
        config = load_config(arguments.config)
        output = _outside_checkout(arguments.output)
        if output.exists():
            raise ValueError(f"Output directory already exists: {output}")
        if arguments.command == "paired":
            source = _outside_checkout(arguments.run_directory)
            points = pd.read_csv(source / "point_metrics.csv")
            draws = pd.read_csv(source / "metric_draws.csv")
            failures = pd.read_csv(source / "invalid_draws.csv")
            attempts = pd.concat([draws, failures]).groupby("resampling").replicate.nunique().to_dict()
            task = config["tasks"][arguments.task]
            _, contrasts = summarize_intervals(
                points, draws, task["pairs"], config["bootstrap"]["confidence_level"], attempts,
            )
            _write(output, {"paired_intervals":contrasts})
            return
        tasks = arguments.task or list(config["tasks"])
        if len(tasks) != len(set(tasks)) or not set(tasks) <= set(config["tasks"]):
            raise ValueError("Task names must be distinct keys in the configuration.")
        if any(not name.isidentifier() for name in tasks):
            raise ValueError("Task names must be simple identifiers.")
        identifier = config["data"]["participant_id"]
        frame = pd.read_csv(_outside_checkout(arguments.input), dtype={identifier: "string"})
        modes = ["bootstrap","refit"] if arguments.resampling == "both" else [arguments.resampling]
        for task in tasks:
            tables = evaluate(frame, config, task, modes)
            _write(output/task, tables)
            for mode in modes:
                successes = tables["metric_draws"].query("resampling == @mode").replicate.nunique()
                print(f"{task} {mode}: {successes}/{config['bootstrap'][f'{mode}_replicates']} successful draws")
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
