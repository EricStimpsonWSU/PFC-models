"""Stage files: one HDF5 file per experiment stage (docs/EXPERIMENTS.md).

Layout
------
    /                attrs: schema, experiment_id, index, name, parent, evolution,
                            method, model, status, created, completed, note, varying,
                            fields, code_*
    /params          the full parameter set at stage start (attrs; large arrays as datasets)
    /geometry        attrs Nx, Ny, Lx, Ly, dx, dy
    /initial/<f>     float64 start state (restart point when no checkpoint exists)
    /initial_extra   attrs: the model's extra stepper state at stage start
    /frames/<f>      (n, Ny, Nx) frames, float32 unless asked otherwise
    /frames/step     (n,) int64, dimension scale on axis 0
    /frames/time     (n,) float64 (dynamics stages)
    /frames/<name>   (n,) float64 varying parameters and per-frame observables
    /frames/x, y     coordinates, dimension scales on the spatial axes
    /final/<f>       float64 end state, written on completion (+ /final/extra)

/frames attrs["n_frames"] is written *after* a frame's data, so it always counts
whole frames; anything past it (a crash between resize and commit) is ignored by
readers and cut off when the stage resumes.

Every open uses locking=False: HDF5 file locking is unreliable on network drives
(Z: through WSL) and on Lustre, and there is only ever one writer.
"""
from __future__ import annotations

import datetime as _dt
import os
from typing import Any, Iterable, Mapping

import h5py
import numpy as np

SCHEMA = 1
COMPRESSION = {"compression": "gzip", "compression_opts": 1, "shuffle": True}
_ATTR_ARRAY_MAX = 4096
_RESERVED = {"step", "time", "x", "y"}


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def h5open(path, mode="r") -> h5py.File:
    return h5py.File(path, mode, locking=False)


# attribute encoding ---------------------------------------------------------
def put_mapping(group: h5py.Group, values: Mapping[str, Any]) -> None:
    """Store a parameter-like mapping: scalars, strings, None and arrays."""
    for key, value in values.items():
        if value is None:
            group.attrs[key] = h5py.Empty("f8")
        elif isinstance(value, str):
            group.attrs[key] = value
        elif isinstance(value, (bool, np.bool_)):
            group.attrs[key] = np.bool_(value)
        elif isinstance(value, (int, float, complex, np.generic)):
            group.attrs[key] = value
        elif isinstance(value, (np.ndarray, list, tuple)):
            arr = np.asarray(value)
            if arr.size > _ATTR_ARRAY_MAX:
                group.create_dataset(key, data=arr)
            else:
                group.attrs[key] = arr
        else:
            group.attrs[key] = repr(value)


def get_mapping(group: h5py.Group) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in group.attrs.items():
        if isinstance(value, h5py.Empty):
            out[key] = None
        elif isinstance(value, bytes):
            out[key] = value.decode()
        else:
            out[key] = value
    for key, ds in group.items():
        if isinstance(ds, h5py.Dataset):
            out[key] = ds[()]
    return out


def _str_list(values: Iterable[str]) -> np.ndarray:
    return np.array(list(values), dtype=h5py.string_dtype())


def _decode_list(value) -> list[str]:
    if isinstance(value, h5py.Empty):
        return []
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.atleast_1d(value)]


# writing ----------------------------------------------------------------------
def create_stage(path, *, attrs: Mapping[str, Any], params: Mapping[str, Any],
                 geometry: Mapping[str, Any], initial: Mapping[str, np.ndarray],
                 dtype=np.float32, with_time: bool = True,
                 varying: Iterable[str] = (), extra: Mapping[str, Any] | None = None) -> None:
    """Create a stage file with its metadata and float64 start state, no frames yet."""
    varying = tuple(varying)
    clash = _RESERVED.intersection(varying) | _RESERVED.intersection(initial)
    if clash:
        raise ValueError(f"names reserved by the stage layout: {sorted(clash)}")
    tmp = os.fspath(path) + ".tmp"
    with h5open(tmp, "w") as f:
        f.attrs["schema"] = SCHEMA
        for key, value in attrs.items():
            f.attrs[key] = "" if value is None else value
        f.attrs["status"] = "running"
        f.attrs["created"] = now()
        f.attrs["completed"] = ""
        f.attrs["fields"] = _str_list(initial)
        f.attrs["varying"] = _str_list(varying) if varying else h5py.Empty(h5py.string_dtype())
        put_mapping(f.create_group("params"), params)
        put_mapping(f.create_group("geometry"), geometry)

        g = f.create_group("initial")
        for name, arr in initial.items():
            g.create_dataset(name, data=np.asarray(arr, dtype=np.float64))
        put_mapping(f.create_group("initial_extra"), extra or {})

        fr = f.create_group("frames")
        fr.attrs["n_frames"] = 0
        step = fr.create_dataset("step", shape=(0,), maxshape=(None,), dtype=np.int64,
                                 chunks=(1024,))
        step.make_scale("step")
        if with_time:
            time = fr.create_dataset("time", shape=(0,), maxshape=(None,), dtype=np.float64,
                                     chunks=(1024,))
            time.dims[0].attach_scale(step)

        Nx, Ny = int(geometry["Nx"]), int(geometry["Ny"])
        x = fr.create_dataset("x", data=np.arange(Nx) * float(geometry["dx"]))
        y = fr.create_dataset("y", data=np.arange(Ny) * float(geometry["dy"]))
        x.make_scale("x")
        y.make_scale("y")
        for name, arr in initial.items():
            shape = np.shape(arr)
            ds = fr.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape),
                                   dtype=np.dtype(dtype) if not np.iscomplexobj(arr)
                                   else np.result_type(dtype, np.complex64),
                                   chunks=(1, *shape), **COMPRESSION)
            ds.dims[0].attach_scale(step)
            if len(shape) == 2:                   # arrays are indexed [y, x]
                ds.dims[1].attach_scale(y)
                ds.dims[2].attach_scale(x)
        for name in varying:
            _scalar_dataset(fr, name, 0)
    os.replace(tmp, path)                       # a stage file exists whole or not at all


def _scalar_dataset(frames: h5py.Group, name: str, n: int) -> h5py.Dataset:
    ds = frames.create_dataset(name, shape=(n,), maxshape=(None,), dtype=np.float64,
                               chunks=(1024,), fillvalue=np.nan)
    ds.dims[0].attach_scale(frames["step"])
    return ds


def append_frame(path, *, fields: Mapping[str, np.ndarray], step: int,
                 time: float | None = None, scalars: Mapping[str, float] | None = None) -> int:
    """Append one frame; open, write, flush, close. Returns the new frame count.

    Datasets are cut back to n_frames first, so a frame half-written by a killed
    process is overwritten rather than kept.
    """
    scalars = dict(scalars or {})
    with h5open(path, "a") as f:
        fr = f["frames"]
        n = int(fr.attrs["n_frames"])
        names = _decode_list(f.attrs["fields"])
        if set(fields) != set(names):
            raise ValueError(f"frame has fields {sorted(fields)}, stage has {names}")
        for name in scalars:
            if name in _RESERVED or name in names:
                raise ValueError(f"per-frame value name {name!r} is reserved")
            if name not in fr:
                _scalar_dataset(fr, name, n)
        for key, ds in fr.items():
            if key in ("x", "y"):
                continue
            ds.resize(n + 1, axis=0)
            if key == "step":
                ds[n] = step
            elif key == "time":
                if time is None:
                    raise ValueError("dynamics stage: a frame needs a time")
                ds[n] = time
            elif key in fields:
                ds[n] = np.asarray(fields[key])
            else:
                ds[n] = scalars.get(key, np.nan)
        f.flush()
        fr.attrs["n_frames"] = n + 1
        f.flush()
    return n + 1


def truncate(path, n_frames: int) -> None:
    """Keep only the first n_frames frames (used when a stage resumes)."""
    with h5open(path, "a") as f:
        fr = f["frames"]
        for key, ds in fr.items():
            if key not in ("x", "y"):
                ds.resize(n_frames, axis=0)
        fr.attrs["n_frames"] = n_frames


def finish_stage(path, *, final: Mapping[str, np.ndarray], step: int, time: float | None,
                 params: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> None:
    with h5open(path, "a") as f:
        if "final" in f:
            del f["final"]
        g = f.create_group("final")
        for name, arr in final.items():
            g.create_dataset(name, data=np.asarray(arr, dtype=np.float64))
        g.attrs["step"] = int(step)
        g.attrs["time"] = np.nan if time is None else float(time)
        put_mapping(g.create_group("params"), params)
        put_mapping(g.create_group("extra"), extra or {})
        f.flush()
        f.attrs["status"] = "complete"
        f.attrs["completed"] = now()


def set_status(path, status: str) -> None:
    with h5open(path, "a") as f:
        f.attrs["status"] = status


# reading -----------------------------------------------------------------------
class Frames:
    """A field's frames, limited to whole frames (n_frames)."""

    def __init__(self, ds: h5py.Dataset, n: int):
        self._ds, self._n = ds, n

    def __len__(self) -> int:
        return self._n

    @property
    def shape(self):
        return (self._n, *self._ds.shape[1:])

    @property
    def dtype(self):
        return self._ds.dtype

    def __getitem__(self, idx):
        first, rest = (idx[0], idx[1:]) if isinstance(idx, tuple) else (idx, ())
        if isinstance(first, (int, np.integer)):
            i = int(first) + (self._n if first < 0 else 0)
            if not 0 <= i < self._n:
                raise IndexError(f"frame {first} out of range for {self._n} frames")
            return self._ds[(i, *rest)]
        if isinstance(first, slice):
            start, stop, step = first.indices(self._n)
            if step < 0:
                r = range(start, stop, step)
                if len(r) == 0:
                    return self._ds[(slice(0, 0), *rest)]
                return self._ds[(slice(r[-1], r[0] + 1), *rest)][::-1][:: -step]
            return self._ds[(slice(start, stop, step), *rest)]
        raise TypeError("frames index by int or slice")

    def __array__(self, dtype=None, copy=None):
        a = self[:]
        return a if dtype is None else a.astype(dtype)


class StageReader:
    """Read access to one stage file. Use as a context manager or call close()."""

    def __init__(self, path):
        self.path = path
        self._f = h5open(path, "r")
        self.attrs = {k: (v.decode() if isinstance(v, bytes) else v)
                      for k, v in self._f.attrs.items()}
        self.name = self.attrs["name"]
        self.index = int(self.attrs["index"])
        self.status = self.attrs["status"]
        self.fields = _decode_list(self._f.attrs["fields"])
        self.varying = _decode_list(self._f.attrs["varying"])
        self.n_frames = int(self._f["frames"].attrs["n_frames"])
        self.params = get_mapping(self._f["params"])
        self.geometry = get_mapping(self._f["geometry"])

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return (f"<stage {self.index:02d} {self.name!r} {self.status}, "
                f"{self.n_frames} frames, fields {self.fields}>")

    def field(self, name: str) -> Frames:
        return Frames(self._f["frames"][name], self.n_frames)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self.fields:
            return self.field(name)
        raise AttributeError(name)

    def values(self, name: str) -> np.ndarray:
        """A per-frame 1-D array: step, time, a varying parameter or an observable."""
        return self._f["frames"][name][: self.n_frames]

    @property
    def step(self) -> np.ndarray:
        return self.values("step")

    @property
    def time(self) -> np.ndarray | None:
        return self.values("time") if "time" in self._f["frames"] else None

    @property
    def per_frame(self) -> list[str]:
        skip = set(self.fields) | {"step", "time", "x", "y"}
        return [k for k in self._f["frames"] if k not in skip]

    @property
    def initial(self) -> dict[str, np.ndarray]:
        return {k: v[()] for k, v in self._f["initial"].items()}

    @property
    def initial_extra(self) -> dict[str, Any]:
        return get_mapping(self._f["initial_extra"]) if "initial_extra" in self._f else {}

    @property
    def final(self) -> dict[str, Any] | None:
        """{'fields', 'step', 'time', 'params', 'extra'} or None if not complete."""
        if "final" not in self._f:
            return None
        g = self._f["final"]
        return {"fields": {k: v[()] for k, v in g.items() if isinstance(v, h5py.Dataset)},
                "step": int(g.attrs["step"]),
                "time": float(g.attrs["time"]),
                "params": get_mapping(g["params"]),
                "extra": get_mapping(g["extra"]) if "extra" in g else {}}

    def to_xarray(self):
        """An xarray.Dataset of the whole stage, loaded into memory."""
        import xarray as xr
        fr = self._f["frames"]
        coords = {"step": self.step, "y": fr["y"][()], "x": fr["x"][()]}
        if self.time is not None:
            coords["time"] = ("step", self.time)
        data = {name: (("step", "y", "x"), self.field(name)[:]) for name in self.fields}
        data.update({name: ("step", self.values(name)) for name in self.per_frame})
        return xr.Dataset(data, coords=coords,
                          attrs={"stage": self.name, "index": self.index,
                                 "status": self.status,
                                 **{f"param_{k}": v for k, v in self.params.items()
                                    if isinstance(v, (int, float, str, np.number))}})
