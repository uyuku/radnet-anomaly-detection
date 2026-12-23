"""
Shared runtime settings and lazily loaded frozen baselines.

`N_JOBS` is the LightGBM thread count. It defaults to a fixed value instead of
"all cores" so a rerun on another machine uses the same setting; override it with the
RADNET_N_JOBS environment variable. `LGBM_DETERMINISTIC` makes a fit independent of
the thread count.

The dry-baseline file is read on first use, not at import, so download and merge
scripts can be imported from a fresh checkout before any processed data exist.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINES_FILE = PROJECT_ROOT / "data" / "processed" / "station_dry_baselines_train_only.json"

N_JOBS = max(1, int(os.environ.get("RADNET_N_JOBS", "2")))
LGBM_DETERMINISTIC = {"deterministic": True, "force_col_wise": True}


class LazyBaselines(dict):
    """Station dry baselines loaded from `path` the first time the mapping is read or changed."""

    def __init__(self, path: Path = BASELINES_FILE) -> None:
        super().__init__()
        self._path = path
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        if not self._path.exists():
            raise FileNotFoundError(
                f"Required training-only baseline file not found: {self._path}. "
                "Run: python src/compute_train_only_baselines.py"
            )
        self._loaded = True
        super().update(json.loads(self._path.read_text(encoding="utf-8")))

    def __getitem__(self, key):
        self._load()
        return super().__getitem__(key)

    def __setitem__(self, key, value) -> None:
        self._load()
        super().__setitem__(key, value)

    def __contains__(self, key) -> bool:
        self._load()
        return super().__contains__(key)

    def __iter__(self):
        self._load()
        return super().__iter__()

    def __len__(self) -> int:
        self._load()
        return super().__len__()

    def get(self, key, default=None):
        self._load()
        return super().get(key, default)

    def keys(self):
        self._load()
        return super().keys()

    def items(self):
        self._load()
        return super().items()

    def values(self):
        self._load()
        return super().values()

    def update(self, *args, **kwargs) -> None:
        self._load()
        super().update(*args, **kwargs)
