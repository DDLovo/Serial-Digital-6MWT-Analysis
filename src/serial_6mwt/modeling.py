"""Fit preprocessing, predictor selection, and estimators within training folds."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score


@dataclass(frozen=True)
class Representation:
    method: str
    count: int | None = None
    quota: tuple[int, int] | None = None


@dataclass(frozen=True)
class Candidate:
    representation: Representation
    family: str
    params: dict


def _estimators(section):
    for spec in section["estimators"]:
        fields = list(spec["grid"])
        for values in product(*(spec["grid"][field] for field in fields)):
            params = dict(zip(fields, values))
            if params.get("class_weight") == "none":
                params["class_weight"] = None
            yield spec["family"], params


def candidates(section, block_names, clinical_block, nested):
    if not nested:
        reps = [Representation("fixed")]
    else:
        reps = [Representation(method, k) for method in section["rankers"] for k in section["feature_counts"]]
        if clinical_block in block_names and any(block != clinical_block for block in block_names):
            reps += [Representation(method, sum(q), tuple(q))
                     for method in section["rankers"] for q in section["clinical_digital_quotas"]]
        reps += [Representation("pca", k) for k in section["pca_components"]]
        if section["include_all"]:
            reps.append(Representation("all"))
    return [Candidate(rep, family, params) for rep, (family, params) in product(reps, _estimators(section))]


def _impute(training, testing):
    median = np.zeros(training.shape[1])
    available = ~np.isnan(training).all(axis=0)
    median[available] = np.nanmedian(training[:, available], axis=0)
    a = np.where(np.isnan(training), median, training)
    b = np.where(np.isnan(testing), median, testing)
    return a, b


class FoldFeatures:
    """Train-only preprocessing with lazily cached predictor rankings."""

    def __init__(self, x_train, x_test, y, blocks, settings, nested):
        self.settings = settings
        self.y = y
        self.cache = {}
        self.ranks = {}
        eps = settings["constant_tolerance"]
        indices = np.arange(x_train.shape[1])
        missingness = np.isnan(x_train).mean(axis=0)
        if nested:
            indices = indices[missingness <= settings["max_missing_fraction"]]
        a, b = _impute(x_train[:, indices], x_test[:, indices])
        mean, scale = a.mean(axis=0), a.std(axis=0)
        if nested:
            keep = scale > eps
            a, b, mean, scale, indices = a[:, keep], b[:, keep], mean[keep], scale[keep], indices[keep]
        scale[scale <= eps] = 1
        a, b = (a - mean) / scale, (b - mean) / scale
        block = np.asarray(blocks)[indices]
        if nested and a.shape[1]:
            corr = np.abs(a.T @ a / len(a))
            survivors = []
            for j in sorted(range(len(indices)), key=lambda j: (missingness[indices[j]], indices[j])):
                peers = [i for i in survivors if block[i] == block[j]]
                if not peers or corr[j, peers].max() < settings["max_within_block_correlation"]:
                    survivors.append(j)
            keep = sorted(survivors)
            a, b, indices, block = a[:, keep], b[:, keep], indices[keep], block[keep]
        self.train, self.test, self.indices, self.blocks = a, b, indices, block

    def _rank(self, method):
        if method not in self.ranks:
            y = self.y
            if method == "anova":
                values = np.abs(self.train.T @ (y - y.mean()))
            elif method == "univariate_auc":
                values = np.array([abs(roc_auc_score(y, col) - 0.5) for col in self.train.T])
            elif method == "ridge_coefficients":
                params = dict(self.settings["ridge_ranker"])
                if params.get("class_weight") == "none":
                    params["class_weight"] = None
                ranker = LogisticRegression(**params).fit(self.train, y)
                values = np.abs(ranker.coef_[0])
            else:
                raise ValueError(f"Unknown ranking method: {method}")
            self.ranks[method] = np.argsort(-values, kind="stable")
        return self.ranks[method]

    def transform(self, spec):
        if spec not in self.cache:
            if not self.train.shape[1]:
                raise ValueError("No predictors survived training-fold screening.")
            if spec.method == "pca":
                count = min(spec.count, self.train.shape[1], len(self.train)-1)
                pca = PCA(n_components=count, svd_solver=self.settings["pca_solver"])
                self.cache[spec] = pca.fit_transform(self.train), pca.transform(self.test), self.indices
            else:
                if spec.method in {"all", "fixed"}:
                    indices = np.arange(self.train.shape[1])
                else:
                    order = self._rank(spec.method)
                    if spec.quota:
                        clinical = self.blocks == self.settings["clinical_block"]
                        left, right = spec.quota
                        indices = np.r_[order[clinical[order]][:left], order[~clinical[order]][:right]]
                    else:
                        indices = order[:spec.count]
                if not len(indices):
                    raise ValueError("The selected representation has no predictors.")
                self.cache[spec] = self.train[:, indices], self.test[:, indices], self.indices[indices]
        return self.cache[spec]


def _predict(features, candidate, binary, score_scale):
    train, test, selected = features.transform(candidate.representation)
    estimators = {"logistic": LogisticRegression, "lda": LinearDiscriminantAnalysis, "ridge": Ridge}
    estimator = estimators[candidate.family](**candidate.params).fit(train, features.y)
    if binary and score_scale == "normalized_margin":
        training_margin = estimator.decision_function(train)
        lo, hi = np.quantile(training_margin, [0.25, 0.75])
        scale = max(hi - lo, features.settings["margin_scale_floor"])
        scores = expit((estimator.decision_function(test) - np.median(training_margin)) / scale)
    elif binary:
        scores = estimator.predict_proba(test)[:, 1]
    else:
        scores = estimator.predict(test)
    if not np.isfinite(scores).all():
        raise ValueError("An estimator returned nonfinite predictions.")
    return scores, selected


def _inner_score(y, prediction, binary):
    return roc_auc_score(y, prediction) if binary else -mean_squared_error(y, prediction)


def _choose(scores, grid, section):
    valid = np.flatnonzero(np.isfinite(scores))
    if not len(valid):
        raise ValueError("No valid candidate in inner cross-validation.")
    best = max(scores[valid])
    tolerance = section["near_best_tolerance"]
    if section["selection_rule"] == "highest_score":
        return min(j for j in valid if scores[j] >= best-tolerance)
    eligible = [j for j in valid if scores[j] >= best-tolerance]
    def preference(j):
        candidate = grid[j]
        return (candidate.representation.count or np.inf,
                candidate.params.get("C", np.inf),
                candidate.params.get("class_weight") is not None, j)
    return min(eligible, key=preference)


def out_of_fold(x, y, plan, grid, blocks, config, section, binary, nested):
    scores = np.full(len(y), np.nan)
    choices = []
    scale = section["score_scale"]
    for outer, fold in enumerate(plan):
        tx, ty = x[fold.train], y[fold.train]
        if not fold.inner:
            if len(grid) != 1 or nested:
                raise ValueError("Running without inner validation requires one fixed configuration.")
            context = FoldFeatures(tx, x[fold.test], ty, blocks, config, nested)
            scores[fold.test], names = _predict(context, grid[0], binary, scale)
            choices.append((outer, grid[0], names))
            continue
        objective = np.zeros(len(grid))
        for repeat in fold.inner:
            inner_scores = np.full((len(grid), len(ty)), np.nan)
            for train, test in repeat:
                context = FoldFeatures(tx[train], tx[test], ty[train], blocks, config, nested)
                for j, candidate in enumerate(grid):
                    if not np.isfinite(objective[j]):
                        continue
                    try:
                        prediction, _ = _predict(context, candidate, binary, scale)
                    except (ValueError, np.linalg.LinAlgError):
                        objective[j] = -np.inf
                        continue
                    inner_scores[j, test] = prediction
                    if section["inner_score"] == "mean_fold":
                        objective[j] += _inner_score(ty[test], prediction, binary) / len(repeat)
            if section["inner_score"] == "pooled_repeat":
                for j in np.flatnonzero(np.isfinite(objective)):
                    objective[j] += _inner_score(ty, inner_scores[j], binary)
        best = _choose(objective / len(fold.inner), grid, section)
        context = FoldFeatures(tx, x[fold.test], ty, blocks, config, nested)
        scores[fold.test], names = _predict(context, grid[best], binary, scale)
        choices.append((outer, grid[best], names))
    if not np.isfinite(scores).all():
        raise ValueError("Out-of-fold predictions did not cover the full cohort.")
    return scores, choices
