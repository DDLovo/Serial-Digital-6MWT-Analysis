"""Shared participant resampling and fold plans."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold


class SplitError(ValueError):
    """A resample cannot support the specified validation design."""


@dataclass(frozen=True)
class OuterFold:
    train: np.ndarray
    test: np.ndarray
    inner: tuple


def _split(y, groups, folds, seed, binary, grouped):
    x = np.empty((len(y), 0))
    if binary:
        splitter_type = StratifiedGroupKFold if grouped else StratifiedKFold
    else:
        splitter_type = GroupKFold if grouped else KFold
    splitter = splitter_type(n_splits=folds, shuffle=True, random_state=seed)
    try:
        splits = tuple(splitter.split(x, y, groups if grouped else None))
    except ValueError as error:
        raise SplitError(str(error)) from error
    if sorted(np.concatenate([test for _, test in splits])) != list(range(len(y))):
        raise SplitError("Validation rows must be covered exactly once.")
    for train, test in splits:
        if not len(train) or not len(test) or np.intersect1d(groups[train], groups[test]).size:
            raise SplitError("An empty fold or a participant split across folds was detected.")
        if binary and (np.unique(y[train]).size != 2 or np.unique(y[test]).size != 2):
            raise SplitError("Every training and validation fold needs both outcome classes.")
    return splits


def make_plan(y, groups, binary, settings, outer_seed, inner_seed, repeats, grouped=False):
    outer = _split(y, groups, settings["outer_folds"], outer_seed, binary, grouped)
    plan = []
    for fold, (train, test) in enumerate(outer):
        inner = []
        for repeat in range(repeats):
            seed = inner_seed + fold + repeat * settings["inner_repeat_stride"]
            inner.append(_split(y[train], groups[train], settings["inner_folds"], seed, binary, grouped))
        plan.append(OuterFold(train, test, tuple(inner)))
    return tuple(plan)


def draw_rows(y, binary, seed):
    """Return expanded row indices; repeated indices preserve multiplicity."""
    rng = np.random.default_rng(seed)
    if not binary:
        return rng.integers(len(y), size=len(y))
    strata = [np.flatnonzero(y == value) for value in np.unique(y)]
    return np.concatenate([rng.choice(rows, size=len(rows), replace=True) for rows in strata])


def plan_digest(rows, plans=()):
    digest = sha256()
    for indices in [rows, *(fold.test for fold in plans),
                    *(val for fold in plans for repeat in fold.inner for _, val in repeat)]:
        values = np.asarray(indices, dtype="<i8")
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values.tobytes())
    return digest.hexdigest()
