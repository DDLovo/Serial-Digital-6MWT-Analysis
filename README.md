# DDL Serial 6MWT Analysis

Research software for evaluating models that combine clinical information and serial
six-minute walk tests. Supply the analysis configuration from outside the repository.

## Analyses

| Task | Outcome | Training procedure |
|---|---|---|
| `fixed` | Improvement of at least the primary LVEF threshold | Original fixed predictors and model-specific regularization for M1–M7. M5 uses the original clinical predictor list. |
| `fixed_tuned` | Same primary outcome | Fixed predictors with estimator tuning inside the training folds. Includes the revised M5 and the D1 and D2 walking-distance comparators for paired intervals. |
| `nested` | Same primary outcome | M1–M7 search their full modality-specific candidate pools. Feature screening, ranking, feature-count or quota selection, and estimator tuning are performed inside the validation design. |
| `secondary` | Improvement of at least 5 LVEF percentage points | Fixed-feature classification for the configured M1 and M7 comparators. |
| `continuous` | Follow-up minus baseline LVEF in percentage points | Fixed-feature ridge regression, with the regularization parameter chosen by inner validation mean squared error. |

The evaluation uses all input participants in every task. Missing predictor values
are imputed using training-fold medians. Predictor identities in the fixed lists
remain fixed. In the nested task, each inner training fold learns its own screening
and transformation, which are then fitted again using the entire outer training
fold for the selected configuration. Outer outcomes enter only performance
evaluation. The search is exhaustive over the configured grid of selection rules,
predictor counts, modal quotas, and estimators.

## Inputs and configuration

- Python 3.11 or newer. Install locally with `python -m pip install -e .`.
- Supply your own numeric CSV outside the checkout, with one row per participant,
  a unique identifier, baseline and follow-up LVEF on a 0–100 scale, and the
  required predictors. The two walk measurements occupy distinct predictor
  blocks in the same row.
- Pass a private TOML file with `--config`. The `data` table names the identifier
  and outcome columns. The `feature_blocks`, `fixed_features`, and `model_blocks`
  tables define the candidate pools and model inputs. Each entry in `tasks`
  names its endpoint, search procedure, models, and paired comparisons.
  Set run parameters in `thresholds`, `metrics`, `cv`, `bootstrap`, `execution`,
  `preprocessing`, and `search`. Match predictor names to your CSV and derive
  change predictors using measurements available at the intended prediction time.
- Freeze the cohort and candidate lists before evaluating any models. Validate
  the missingness and timing of the outcome and predictors for your study. The
  program requires complete outcome measurements and unique identifiers.

## Running the analysis

```text
serial-6mwt run --config PATH_TO_EXTERNAL_TOML --input PATH_TO_EXTERNAL_CSV --output PATH_TO_NEW_EXTERNAL_DIRECTORY
```

Add `--task fixed`, `--task fixed_tuned`, `--task nested`, `--task secondary`,
or `--task continuous` to limit the run. Repeat the option to select several tasks. The default
resampling mode runs both methods. Choose `--resampling bootstrap` or
`--resampling refit` to run one.

Each task writes point metrics by repeat, outer-fold selections, bootstrap
metric draws, marginal and paired intervals, and invalid-draw records. The
output directory must be outside any Git checkout. Save inputs and approved
results in your own controlled location.

## Uncertainty and paired comparisons

The point estimate averages metrics across repeated outer CV partitions.

- **Fixed-prediction bootstrap.** Each draw samples participants with replacement
  and evaluates the saved out-of-fold scores for all repeats. The draw is shared
  across models and repeats. Confidence intervals are conditional on the saved
  predictions.
- **Refit bootstrap.** Each draw samples participants with replacement and
  refits the validation procedure, including fold-local preprocessing, any
  feature selection, tuning and outer-fold estimation. All copies of a
  participant remain together within every inner and outer split. Multiplicity
  contributes to both fitting and scoring. Each draw uses one grouped outer
  partition. Draws whose splits cannot support the requested design are
  recorded as invalid without replacement.

Both methods stratify binary draws by outcome and resample continuous outcomes
without stratification. The percentile interval for a configured comparison is
computed from the model difference within each shared draw. The export reports
the number of valid draws per metric alongside the requested number. PPV or NPV
with a zero denominator is undefined. The classifier uses the configured score
cutoff. When margin normalization is requested, the cutoff applies to the
normalized score scale.

You can recalculate paired intervals using saved external tables.

```text
serial-6mwt paired --config PATH_TO_EXTERNAL_TOML --task fixed_tuned --run-directory PATH_TO_EXTERNAL_FIXED_TUNED_OUTPUT --output PATH_TO_NEW_EXTERNAL_DIRECTORY
```

The implementation uses grouped bootstrap splitting and the current
scikit-learn estimators. Exact numerical reproduction of any earlier analysis
requires matching its data mapping, selection rules, seeds, library versions
and numerical environment.

## Tests

```text
python -m pip install -e ".[test]"
python -m pytest
```

Tests generate numeric inputs in memory. Classification metrics include AUROC,
average precision, sensitivity, specificity, PPV and NPV. Continuous metrics
include RMSE and R².
