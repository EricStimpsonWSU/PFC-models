"""Stage files: one HDF5 file per experiment stage (docs/EXPERIMENTS.md).

Layout (schema 2)
-----------------
    /                attrs: schema, experiment_id, index, name, parent, evolution,
                            method, model, status, created, completed, note, varying,
                            state_fields, recorded (JSON), code_*
    /params          the full parameter set at stage start (attrs; large arrays as datasets)
    /geometry        attrs Nx, Ny, Lx, Ly, dx, dy
    /initial/<f>     float64 state fields at stage start (restart point without checkpoint)
    /initial_extra   attrs: extra stepper state and random-generator state at stage start
    /frames/step     (n,) int64, dimension scale on axis 0 of per-frame data
    /frames/time     (n,) float64 (dynamics stages)
    /frames/<name>   (n,) float64 varying parameters and per-frame observables
    /frames/<array>  (m, ...) a recorded array; attrs kind (state | available | driver)
                     and every: it holds frames 0, every, 2*every, ... so m = ceil(n/every)
    /frames/x, y     coordinates, dimension scales on the spatial axes
    /final/<f>       float64 state fields at completion; /final/params, /final/extra

/frames attrs["n_frames"] is written *after* a frame's data, so it always counts
whole frames; anything past it (a crash between resize and commit) is ignored by
readers and cut off when the stage resumes.

Every open uses locking=False: HDF5 file locking is unreliable on network drives
(Z: through WSL) and on Lustre, and there is only ever one writer.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from typing import Any, Iterable, Mapping

import h5py
import numpy as np

SCHEMA = 2
COMPRESSION = {"compression": "gzip", "compression_opts": 1, "shuffle": True}
_ATTR_ARRAY_MAX = 4096
_RESERVED = {"step", "time", "x", "y"}


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def h5open(path, mode="r") -> h5py.File:
    return h5py.File(path, mode, locking=False)


def n_stored(n_frames: int, every: int) -> int:
    """How many of the first n_frames frames an every-n-th array holds."""
    return (n_frames + every - 1) // every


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


def _str_list(values: Iterable[str]):
    values = list(values)
    return np.array(values, dtype=h5py.string_dtype()) if values \
        else h5py.Empty(h5py.string_dtype())


def _decode_list(value) -> list[str]:
    if isinstance(value, h5py.Empty):
        return []
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.atleast_1d(value)]


# writing ----------------------------------------------------------------------
def create_stage(path, *, attrs: Mapping[str, Any], params: Mapping[str, Any],
                 geometry: Mapping[str, Any], initial: Mapping[str, np.ndarray],
                 record: Mapping[str, Mapping[str, Any]], frame0: Mapping[str, np.ndarray],
                 with_time: bool = True, varying: Iterable[str] = (),
                 extra: Mapping[str, Any] | None = None) -> None:
    """Create a stage file with its metadata and float64 start state, no frames yet.

    record: name -> {"kind", "dtype", "every"}; frame0: name -> the array at frame 0,
    which fixes each recorded array's shape.
    """
    varying = tuple(varying)
    clash = _RESERVED.intersection(varying) | _RESERVED.intersection(record) | \
        set(varying).intersection(record)
    if clash:
        raise ValueError(f"names reserved or used twice in the stage layout: {sorted(clash)}")
    tmp = os.fspath(path) + ".tmp"
    with h5open(tmp, "w") as f:
        f.attrs["schema"] = SCHEMA
        for key, value in attrs.items():
            f.attrs[key] = "" if value is None else value
        f.attrs["status"] = "running"
        f.attrs["created"] = now()
        f.attrs["completed"] = ""
        f.attrs["state_fields"] = _str_list(initial)
        f.attrs["varying"] = _str_list(varying)
        f.attrs["recorded"] = json.dumps(
            {k: {"kind": v["kind"], "dtype": np.dtype(v["dtype"]).name, "every": int(v["every"]),
                 **({"source": v["source"]} if "source" in v else {})}
             for k, v in record.items()})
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
        for name, spec in record.items():
            arr = np.asarray(frame0[name])
            dtype = np.dtype(spec["dtype"])
            if np.iscomplexobj(arr) and dtype.kind != "c":
                dtype = np.result_type(dtype, np.complex64)
            shape = arr.shape
            ds = fr.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape),
                                   dtype=dtype, chunks=(1, *shape) if shape else (1024,),
                                   **(COMPRESSION if arr.ndim >= 2 else {}))
            ds.attrs["kind"] = spec["kind"]
            ds.attrs["every"] = int(spec["every"])
            if spec["every"] == 1:
                ds.dims[0].attach_scale(step)
            if shape == (Ny, Nx):                 # arrays are indexed [y, x]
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


def _recorded(f: h5py.File) -> dict[str, dict]:
    if "recorded" in f.attrs:
        return json.loads(f.attrs["recorded"])
    # schema 1: every state field recorded every frame
    return {name: {"kind": "state", "dtype": f["frames"][name].dtype.name, "every": 1}
            for name in _decode_list(f.attrs["fields"])}


def due(record: Mapping[str, Mapping[str, Any]], frame_index: int) -> list[str]:
    """Recorded arrays stored at this frame index."""
    return [k for k, v in record.items() if frame_index % int(v["every"]) == 0]


def append_frame(path, *, arrays: Mapping[str, np.ndarray], step: int,
                 time: float | None = None, scalars: Mapping[str, float] | None = None) -> int:
    """Append one frame; open, write, flush, close. Returns the new frame count.

    `arrays` must hold exactly the recorded arrays due at this frame index.
    """
    scalars = dict(scalars or {})
    with h5open(path, "a") as f:
        fr = f["frames"]
        n = int(fr.attrs["n_frames"])
        record = _recorded(f)
        wanted = set(due(record, n))
        if set(arrays) != wanted:
            raise ValueError(f"frame {n} needs arrays {sorted(wanted)}, got {sorted(arrays)}")
        for name in scalars:
            if name in _RESERVED or name in record:
                raise ValueError(f"per-frame value name {name!r} is reserved or an array name")
            if name not in fr:
                _scalar_dataset(fr, name, n)
        for key, ds in fr.items():
            if key in ("x", "y"):
                continue
            if key in record:
                if key in arrays:
                    m = n_stored(n, int(record[key]["every"]))
                    ds.resize(m + 1, axis=0)
                    ds[m] = np.asarray(arrays[key])
                continue
            ds.resize(n + 1, axis=0)
            if key == "step":
                ds[n] = step
            elif key == "time":
                if time is None:
                    raise ValueError("dynamics stage: a frame needs a time")
                ds[n] = time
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
        record = _recorded(f)
        for key, ds in fr.items():
            if key in ("x", "y"):
                continue
            if key in record:
                ds.resize(n_stored(n_frames, int(record[key]["every"])), axis=0)
            else:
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
    """A recorded array's stored frames, limited to whole frames."""

    def __init__(self, ds: h5py.Dataset, n: int, every: int = 1):
        self._ds, self._n, self.every = ds, n, every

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
                raise IndexError(f"frame {first} out of range for {self._n} stored frames")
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
        self.schema = int(self.attrs.get("schema", 1))
        self.name = self.attrs["name"]
        self.index = int(self.attrs["index"])
        self.status = self.attrs["status"]
        self.recorded = _recorded(self._f)
        self.fields = list(self.recorded)                       # recorded arrays
        self.state_fields = _decode_list(self._f.attrs["state_fields"]
                                         if "state_fields" in self._f.attrs
                                         else self._f.attrs["fields"])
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
        rec = ", ".join(f"{k}" + (f"/{v['every']}" if v["every"] > 1 else "")
                        for k, v in self.recorded.items())
        return (f"<stage {self.index:02d} {self.name!r} {self.status}, "
                f"{self.n_frames} frames, recorded {rec}>")

    def field(self, name: str) -> Frames:
        every = int(self.recorded[name]["every"])
        return Frames(self._f["frames"][name], n_stored(self.n_frames, every), every)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self.recorded:
            return self.field(name)
        raise AttributeError(name)

    def values(self, name: str) -> np.ndarray:
        """A per-frame 1-D array: step, time, a varying parameter or an observable."""
        return self._f["frames"][name][: self.n_frames]

    def steps_of(self, name: str) -> np.ndarray:
        """The step of each stored frame of a recorded array."""
        return self.step[:: int(self.recorded[name]["every"])]

    def times_of(self, name: str) -> np.ndarray | None:
        t = self.time
        return None if t is None else t[:: int(self.recorded[name]["every"])]

    @property
    def step(self) -> np.ndarray:
        return self.values("step")

    @property
    def time(self) -> np.ndarray | None:
        return self.values("time") if "time" in self._f["frames"] else None

    @property
    def per_frame(self) -> list[str]:
        skip = set(self.recorded) | {"step", "time", "x", "y"}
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
        """An xarray.Dataset of the whole stage, loaded into memory. Arrays stored
        every n-th frame get their own step dimension, step_<name>."""
        import xarray as xr
        fr = self._f["frames"]
        coords = {"step": self.step, "y": fr["y"][()], "x": fr["x"][()]}
        if self.time is not None:
            coords["time"] = ("step", self.time)
        data = {}
        for name, spec in self.recorded.items():
            arr = self.field(name)[:]
            sdim = "step" if spec["every"] == 1 else f"step_{name}"
            if sdim != "step":
                coords[sdim] = self.steps_of(name)
            dims = (sdim, "y", "x") if arr.shape[1:] == (len(coords["y"]), len(coords["x"])) \
                else (sdim, *[f"{name}_{i}" for i in range(1, arr.ndim)])
            data[name] = (dims, arr)
        data.update({name: ("step", self.values(name)) for name in self.per_frame})
        return xr.Dataset(data, coords=coords,
                          attrs={"stage": self.name, "index": self.index,
                                 "status": self.status,
                                 **{f"param_{k}": v for k, v in self.params.items()
                                    if isinstance(v, (int, float, str, np.number))}})
