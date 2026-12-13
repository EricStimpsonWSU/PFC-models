"""Where the experiment layer finds a model's state.

Each catalogue model declares it in the `[state]` table of its `model.toml`, so
no `simulation.py` needs to change (see docs/EXPERIMENTS.md, "Model contract"):

    [state]
    time     = "State.t"     # dotted attribute path, readable and assignable
    params   = "Model"       # vars() of this object is the parameter set
    geometry = "Geometry"    # exposes Nx, Ny, Lx, Ly, dx, dy
    extra    = ["State.M"]   # optional: other scalars the trajectory depends on
                             # (adaptive stepper state), saved and restored with it
    on_restore = "Method"    # optional: called after a restore, e.g. to rebuild
                             # kernels from the restored extra state
    # fields defaults to [model].fields; each is an attribute supporting x[...] = a

A dict with the same keys can be passed instead of a catalogue slug, which is
how a model outside the catalogue (or a test double) takes part.
"""
from __future__ import annotations

import tomllib
from importlib import resources
from typing import Any, Mapping

import numpy as np

GEOMETRY_KEYS = ("Nx", "Ny", "Lx", "Ly", "dx", "dy")


def load_model_toml(model: str) -> dict:
    path = resources.files("pfc_models") / "models" / model / "model.toml"
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _resolve(obj: Any, path: str) -> Any:
    for name in path.split("."):
        obj = getattr(obj, name)
    return obj


def _assign(obj: Any, path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for name in parents:
        obj = getattr(obj, name)
    current = getattr(obj, last)
    if isinstance(current, np.generic):
        value = type(current)(value)          # keep the model's scalar dtype
    setattr(obj, last, value)


def to_host(a: Any) -> np.ndarray:
    """A host (NumPy) copy of a NumPy or CuPy array."""
    if hasattr(a, "get") and not isinstance(a, np.ndarray):
        a = a.get()
    return np.array(a, copy=True)


class StateAccess:
    """Reads and writes a simulation's fields, time, parameters and geometry."""

    def __init__(self, model: str, state: Mapping[str, Any] | None = None,
                 fields: tuple[str, ...] | None = None):
        self.model = model
        if state is None:
            cfg = load_model_toml(model)
            state = cfg.get("state")
            if state is None:
                raise ValueError(
                    f"models/{model}/model.toml has no [state] table; the experiment layer "
                    "needs one (docs/EXPERIMENTS.md, 'Model contract')")
            state = {"fields": cfg["model"].get("fields"), **state}
        self.fields = tuple(fields or state["fields"])
        self.time_path = state.get("time", "State.t")
        self.params_path = state.get("params", "Model")
        self.geometry_path = state.get("geometry", "Geometry")
        self.extra = tuple(state.get("extra", ()))
        self.on_restore = state.get("on_restore")

    # fields ---------------------------------------------------------------
    def get_fields(self, sim) -> dict[str, np.ndarray]:
        return {name: to_host(getattr(sim, name)) for name in self.fields}

    def set_fields(self, sim, values: Mapping[str, np.ndarray]) -> None:
        for name in self.fields:
            dst = getattr(sim, name)
            src = np.asarray(values[name])
            if tuple(dst.shape) != src.shape:
                raise ValueError(f"field {name!r}: simulation has shape {tuple(dst.shape)}, "
                                 f"stored state has {src.shape}")
            if hasattr(dst, "get") and not isinstance(dst, np.ndarray):
                import cupy
                dst[...] = cupy.asarray(src, dtype=dst.dtype)
            else:
                dst[...] = src

    # time -----------------------------------------------------------------
    def get_time(self, sim) -> float:
        return float(_resolve(sim, self.time_path))

    def set_time(self, sim, t: float) -> None:
        _assign(sim, self.time_path, t)

    # extra stepper state ---------------------------------------------------
    def get_extra(self, sim) -> dict[str, Any]:
        out = {}
        for path in self.extra:
            value = _resolve(sim, path)
            if hasattr(value, "get") and not isinstance(value, np.ndarray):
                value = value.get()
            out[path] = value.item() if isinstance(value, np.generic) or (
                isinstance(value, np.ndarray) and value.ndim == 0) else value
        return out

    def set_extra(self, sim, values: Mapping[str, Any]) -> None:
        for path in self.extra:
            *parents, last = path.split(".")
            obj = sim
            for name in parents:
                obj = getattr(obj, name)
            setattr(obj, last, values.get(path))

    def after_restore(self, sim) -> None:
        if self.on_restore:
            _resolve(sim, self.on_restore)()

    # params and geometry --------------------------------------------------
    def get_params(self, sim) -> dict[str, Any]:
        obj = _resolve(sim, self.params_path)
        out = {}
        for key, value in vars(obj).items():
            if key.startswith("_") or callable(value):
                continue
            out[key] = to_host(value) if hasattr(value, "shape") and np.ndim(value) else value
        return out

    def set_params(self, sim, values: Mapping[str, Any]) -> None:
        """Assign parameters on the parameter object, keeping each one's dtype.
        Only valid for parameters the model reads at every step; anything it
        precomputes from (ETD kernels from dt, epsilon, ...) needs a rebuild."""
        obj = _resolve(sim, self.params_path)
        for key, value in values.items():
            current = getattr(obj, key, None)
            if isinstance(current, np.generic):
                value = type(current)(value)
            object.__setattr__(obj, key, value)

    def get_geometry(self, sim) -> dict[str, Any]:
        geom = _resolve(sim, self.geometry_path)
        return {key: getattr(geom, key) for key in GEOMETRY_KEYS}


def params_differ(a: Mapping[str, Any], b: Mapping[str, Any],
                  ignore: tuple[str, ...] = ()) -> list[str]:
    """Names of parameters that differ between two parameter sets."""
    keys = (set(a) | set(b)) - set(ignore)
    out = []
    for key in sorted(keys):
        if key not in a or key not in b:
            out.append(key)
            continue
        x, y = a[key], b[key]
        if x is None or y is None or isinstance(x, str) or isinstance(y, str):
            if x != y:
                out.append(key)
        elif not np.array_equal(np.asarray(x), np.asarray(y)):
            out.append(key)
    return out
