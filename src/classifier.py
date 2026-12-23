"""
The LightGBM classifier used by every tier, with optional reuse of fitted models.

All stages train the same configuration, so it is defined once here. `subsample=0.8` is
kept from the original configuration, but LightGBM ignores it while `subsample_freq` is 0;
seeds therefore differ only through the 80% column sampling.

Set RADNET_MODEL_CACHE to a directory to store fitted models there. A model is reused only
when the training data, sample weights, parameters and LightGBM version are identical, so
the cache changes run time, not results. RADNET_SEED_WORKERS is the number of seeds fitted at
once. Together with RADNET_N_JOBS (threads per fit) it limits the total number of threads.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.runtime_config import LGBM_DETERMINISTIC, N_JOBS

SEED_WORKERS = max(1, int(os.environ.get("RADNET_SEED_WORKERS", "1")))
SCORE_WORKERS = SEED_WORKERS * N_JOBS


def _row_keys(values: np.ndarray) -> np.ndarray:
    """64-bit hash of every row, with all NaN bit patterns treated as equal."""
    bits = np.where(np.isnan(values), np.nan, values).view(np.uint64)
    offsets = np.arange(1, values.shape[1] + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    bits = bits + offsets  # splitmix64 of (value + column constant), summed over columns
    bits = (bits ^ (bits >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    bits = (bits ^ (bits >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return (bits ^ (bits >> np.uint64(31))).sum(axis=1, dtype=np.uint64)


class SharedClassifier(lgb.LGBMClassifier):
    """LightGBM classifier that scores each distinct feature row only once.

    Clean and plume-injected series are identical outside the plumes, so most rows are
    requested several times. New rows are scored in parallel blocks.
    """

    def fit(self, *args: Any, **kwargs: Any) -> "SharedClassifier":
        self._known = None
        return super().fit(*args, **kwargs)

    def predict_proba(self, X: Any, **kwargs: Any) -> np.ndarray:
        if kwargs or not isinstance(X, pd.DataFrame) or not len(X):
            return super().predict_proba(X, **kwargs)
        keys = _row_keys(X.to_numpy(dtype=np.float64))
        known_keys, known_scores = getattr(self, "_known", None) or (np.empty(0, np.uint64), np.empty((0, 3)))
        new_keys, first = np.unique(keys, return_index=True)
        is_new = ~np.isin(new_keys, known_keys, assume_unique=True)
        new_keys, first = new_keys[is_new], first[is_new]
        if len(first):
            blocks = np.array_split(first, max(1, len(first) // 5000))
            score = super().predict_proba
            with ThreadPoolExecutor(max_workers=SCORE_WORKERS) as pool:
                new_scores = np.vstack(list(pool.map(lambda rows: score(X.iloc[rows], num_threads=1), blocks)))
            known_keys = np.concatenate([known_keys, new_keys])
            order = np.argsort(known_keys)
            known_keys = known_keys[order]
            known_scores = np.vstack([known_scores.reshape(-1, new_scores.shape[1]), new_scores])[order]
            self._known = (known_keys, known_scores)
        return known_scores[np.searchsorted(known_keys, keys)]

    def forget_scores(self) -> None:
        """Releases the stored scores, about 7 MB for the five primary stations."""
        self._known = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        state.pop("_known", None)  # scores are not part of the model
        return state


def make_classifier(seed: int = 42, class_weight: Any = "balanced") -> SharedClassifier:
    """Three-class LightGBM model (normal, radon washout, fission product)."""
    return SharedClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=N_JOBS,
        **LGBM_DETERMINISTIC,
        verbose=-1,
    )


def _cache_path(clf: lgb.LGBMClassifier, X: pd.DataFrame, y: np.ndarray, weight: np.ndarray | None) -> Path | None:
    root = os.environ.get("RADNET_MODEL_CACHE")
    if not root:
        return None
    params = {k: v for k, v in clf.get_params().items() if k != "n_jobs"}
    digest = hashlib.blake2b(digest_size=16)
    digest.update(repr((lgb.__version__, sorted(params.items()), list(X.columns), X.shape)).encode())
    values = X.to_numpy(dtype=np.float64)
    for start in range(0, len(values), 20000):  # in blocks, to avoid a second copy of the table
        digest.update(np.ascontiguousarray(values[start : start + 20000]))
    digest.update(np.ascontiguousarray(y, dtype=np.int64))
    if weight is not None:
        digest.update(np.ascontiguousarray(weight, dtype=np.float64))
    return Path(root) / f"{digest.hexdigest()}.pkl"


def fit_classifier(
    clf: lgb.LGBMClassifier, X: pd.DataFrame, y: Any, sample_weight: np.ndarray | None = None
) -> lgb.LGBMClassifier:
    """Fits `clf`, or returns the stored model for exactly the same inputs."""
    y = np.asarray(y).astype(np.int64)
    path = _cache_path(clf, X, y, sample_weight)
    if path is not None and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    clf.fit(X, y, sample_weight=sample_weight)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(clf, f)
        os.replace(tmp, path)
    return clf


def fit_seeds(seeds: Sequence[int], X: pd.DataFrame, y: Any) -> list[lgb.LGBMClassifier]:
    """Fits the standard classifier once per seed, in the order of `seeds`."""
    with ThreadPoolExecutor(max_workers=SEED_WORKERS) as pool:
        return list(pool.map(lambda seed: fit_classifier(make_classifier(seed), X, y), seeds))


def fission_scores(
    models: Sequence[lgb.LGBMClassifier],
    frames: dict[str, pd.DataFrame],
    rows: dict[str, np.ndarray] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Fission-product probability of every model on every frame: one {frame key: scores} per model.

    With `rows`, only the rows selected by the boolean masks are scored; the others are NaN.
    """
    out = []
    for model in models:
        scores = {}
        for key, frame in frames.items():
            if rows is None:
                scores[key] = model.predict_proba(frame)[:, 2]
            else:
                scores[key] = np.full(len(frame), np.nan)
                if rows[key].any():
                    scores[key][rows[key]] = model.predict_proba(frame[rows[key]])[:, 2]
        out.append(scores)
    return out
