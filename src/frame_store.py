"""
Feature tables on disk instead of in memory.

Some stages need up to 4 GB when all feature tables are held in memory, and less than 2 GB this way.
`FrameStore.put` writes the floating-point columns of a table to a temporary file and returns
the same table with read-only access to that file. Values and column names do not change.
"""

from __future__ import annotations

import atexit
import gc
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd


class FrameStore:
    """Memory-mapped tables in a temporary folder that is deleted when the program ends.

    Folders left by an aborted run are deleted after a day.
    """

    PREFIX = "radnet_frames_"

    def __init__(self) -> None:
        for old in Path(tempfile.gettempdir()).glob(f"{self.PREFIX}*"):
            if time.time() - old.stat().st_mtime > 86400:
                shutil.rmtree(old, ignore_errors=True)
        self.folder = Path(tempfile.mkdtemp(prefix=self.PREFIX))
        self._count = 0
        atexit.register(self.close)

    def put(self, frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        if columns is not None:
            frame = frame[columns]
        numeric = [name for name in frame.columns if frame[name].dtype == np.float64]
        path = self.folder / f"{self._count:04d}.npy"
        self._count += 1
        target = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(len(numeric), len(frame)))
        for i, name in enumerate(numeric):
            target[i] = frame[name].to_numpy()
        target.flush()
        del target
        stored = pd.DataFrame(np.load(path, mmap_mode="r").T, columns=numeric, index=frame.index, copy=False)
        other = frame[[name for name in frame.columns if name not in set(numeric)]].copy()
        return pd.concat([stored, other], axis=1) if other.shape[1] else stored

    def close(self) -> None:
        gc.collect()
        shutil.rmtree(self.folder, ignore_errors=True)
