"""Restart checkpoints: written to a temporary name, then atomically renamed.

os.replace on one filesystem is atomic, so `checkpoint.h5` is always either the
previous complete checkpoint or the new one, never a mixture.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np

from .frames import get_mapping, h5open, now, put_mapping


def _fsync(path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_checkpoint(path, *, fields: Mapping[str, np.ndarray], step: int,
                     time: float | None, params: Mapping[str, Any],
                     stage_index: int, stage_name: str, n_frames: int,
                     extra: Mapping[str, Any] | None = None) -> None:
    path = os.fspath(path)
    tmp = path + ".tmp"
    with h5open(tmp, "w") as f:
        f.attrs["stage_index"] = int(stage_index)
        f.attrs["stage_name"] = stage_name
        f.attrs["step"] = int(step)
        f.attrs["time"] = np.nan if time is None else float(time)
        f.attrs["n_frames"] = int(n_frames)
        f.attrs["written"] = now()
        g = f.create_group("fields")
        for name, arr in fields.items():
            g.create_dataset(name, data=np.asarray(arr, dtype=np.float64))
        put_mapping(f.create_group("params"), params)
        put_mapping(f.create_group("extra"), extra or {})
    _fsync(tmp)
    os.replace(tmp, path)
    try:                                   # make the rename itself durable
        _fsync(os.path.dirname(path) or ".")
    except OSError:
        pass


def read_checkpoint(path) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    with h5open(path, "r") as f:
        name = f.attrs["stage_name"]
        return {
            "stage_index": int(f.attrs["stage_index"]),
            "stage_name": name.decode() if isinstance(name, bytes) else name,
            "step": int(f.attrs["step"]),
            "time": float(f.attrs["time"]),
            "n_frames": int(f.attrs["n_frames"]),
            "fields": {k: v[()] for k, v in f["fields"].items()},
            "params": get_mapping(f["params"]),
            "extra": get_mapping(f["extra"]) if "extra" in f else {},
        }


def remove_checkpoint(path) -> None:
    for p in (os.fspath(path), os.fspath(path) + ".tmp"):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
