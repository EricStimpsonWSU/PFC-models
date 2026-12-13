"""Where the experiment layer finds a model's state, and what it may record.

Each catalogue model declares it in `model.toml` (docs/EXPERIMENTS.md, "Model
contract"), so `simulation.py` files need no changes:

    [state]
    time       = "State.t"        # dotted attribute path, readable and assignable
    params     = "Model"          # vars() of this object is the parameter set
    geometry   = "Geometry"       # exposes Nx, Ny, Lx, Ly, dx, dy
    extra      = ["State.M"]      # optional: scalars the trajectory depends on
    rng        = "State.rng"      # optional: random generator, saved and restored
    on_restore = "Method"         # optional: called after a restore

    [state.fields]                # restored on resume; default: [model].fields
    phi = "phi"
    V   = "_externalV.V"

    [state.available]             # recordable on request, never restored
    noise = "State.noise"         # a path ending in "()" is called

A dict with the same keys can be passed instead of a catalogue slug, which is
how a model outside the catalogue (or a test double) takes part.
"""
from __future__ import annotations

import json
import tomllib
from importlib import resources
from typing import Any, Callable, Mapping

import numpy as np

GEOMETRY_KEYS = ("Nx", "Ny", "Lx", "Ly", "dx", "dy")


def load_model_toml(model: str) -> dict:
    path = resources.files("pfc_models") / "models" / model / "model.toml"
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _resolve(obj: Any, path: str) -> Any:
    call = path.endswith("()")
    for name in (path[:-2] if call else path).split("."):
        obj = getattr(obj, name)
    return obj() if call else obj


def _parent(obj: Any, path: str) -> tuple[Any, str]:
    *parents, last = path.split(".")
    for name in parents:
        obj = getattr(obj, name)
    return obj, last


def _assign(obj: Any, path: str, value: Any) -> None:
    obj, last = _parent(obj, path)
    current = getattr(obj, last)
    if isinstance(current, np.generic):
        value = type(current)(value)          # keep the model's scalar dtype
    setattr(obj, last, value)


def to_host(a: Any) -> np.ndarray:
    """A host (NumPy) copy of a NumPy or CuPy array."""
    if hasattr(a, "get") and not isinstance(a, np.ndarray):
        a = a.get()
    return np.array(a, copy=True)


def _paths(value, default_names) -> dict[str, str]:
    if value is None:
        return {name: name for name in default_names}
    if isinstance(value, Mapping):
        return dict(value)
    return {name: name for name in value}        # a list of attribute names


# random generator state --------------------------------------------------------
def _json_default(o):
    if isinstance(o, np.ndarray):
        return {"__ndarray__": o.tolist(), "dtype": str(o.dtype)}
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"cannot serialize {type(o).__name__}")


def _json_hook(d):
    if "__ndarray__" in d:
        return np.array(d["__ndarray__"], dtype=d["dtype"])
    return d


def rng_state_dumps(rng) -> str:
    """The state of a NumPy Generator / RandomState (or any object exposing
    bit_generator.state or get_state()) as JSON."""
    if hasattr(rng, "bit_generator") and hasattr(rng.bit_generator, "state"):
        state = {"kind": "bit_generator", "state": rng.bit_generator.state}
    elif hasattr(rng, "get_state"):
        state = {"kind": "get_state", "state": rng.get_state()}
    else:
        raise TypeError(f"cannot save the state of {type(rng).__name__}; "
                        "use a NumPy Generator or give the model a state-exposing RNG")
    return json.dumps(state, default=_json_default)


def rng_state_loads(rng, text: str) -> None:
    state = json.loads(text, object_hook=_json_hook)
    if state["kind"] == "bit_generator":
        rng.bit_generator.state = state["state"]
    else:
        rng.set_state(tuple(state["state"]) if isinstance(state["state"], list)
                      else state["state"])


class StateAccess:
    """Reads and writes a simulation's state; evaluates recordable arrays."""

    def __init__(self, model: str, state: Mapping[str, Any] | None = None):
        self.model = model
        model_fields = None
        if state is None:
            cfg = load_model_toml(model)
            state = cfg.get("state")
            if state is None:
                raise ValueError(
                    f"models/{model}/model.toml has no [state] table; the experiment layer "
                    "needs one (docs/EXPERIMENTS.md, 'Model contract')")
            model_fields = cfg["model"].get("fields")
        self.fields = _paths(state.get("fields"), model_fields or ())
        if not self.fields:
            raise ValueError(f"{model}: no state fields declared")
        self.available = _paths(state.get("available"), ())
        clash = set(self.fields) & set(self.available)
        if clash:
            raise ValueError(f"{model}: {sorted(clash)} both a state field and available")
        self.time_path = state.get("time", "State.t")
        self.params_path = state.get("params", "Model")
        self.geometry_path = state.get("geometry", "Geometry")
        self.extra = tuple(state.get("extra", ()))
        self.rng_path = state.get("rng")
        self.on_restore = state.get("on_restore")

    # state fields ---------------------------------------------------------
    def get_fields(self, sim) -> dict[str, np.ndarray]:
        return {name: to_host(_resolve(sim, path)) for name, path in self.fields.items()}

    def set_fields(self, sim, values: Mapping[str, np.ndarray]) -> None:
        for name, path in self.fields.items():
            if name not in values:
                raise KeyError(f"stored state has no field {name!r} (has {sorted(values)}); "
                               "it was written before this field was declared")
            dst = _resolve(sim, path)
            src = np.asarray(values[name])
            if tuple(dst.shape) != src.shape:
                raise ValueError(f"field {name!r}: simulation has shape {tuple(dst.shape)}, "
                                 f"stored state has {src.shape}")
            if hasattr(dst, "get") and not isinstance(dst, np.ndarray):
                import cupy
                dst[...] = cupy.asarray(src, dtype=dst.dtype)
            else:
                dst[...] = src

    # recordable arrays ----------------------------------------------------
    def recorder(self, name: str, source: Callable | None = None) -> tuple[str, Callable]:
        """(kind, fn) where fn(sim) gives the array to record under `name`."""
        if callable(source):
            if name in self.fields or name in self.available:
                raise ValueError(f"{name!r} is a model array; give the driver's own a new name")
            return "driver", lambda sim: to_host(source(sim))
        if name in self.fields:
            path = self.fields[name]
            return "state", lambda sim: to_host(_resolve(sim, path))
        if name in self.available:
            path = self.available[name]
            return "available", lambda sim: to_host(_resolve(sim, path))
        raise KeyError(f"{name!r} is not a state field ({sorted(self.fields)}) or available "
                       f"array ({sorted(self.available)}) of {self.model}; pass a function "
                       "to record a driver-defined array")

    # time -----------------------------------------------------------------
    def get_time(self, sim) -> float:
        return float(_resolve(sim, self.time_path))

    def set_time(self, sim, t: float) -> None:
        _assign(sim, self.time_path, t)

    # extra stepper state and random generator ------------------------------
    def get_extra(self, sim) -> dict[str, Any]:
        out = {}
        for path in self.extra:
            value = _resolve(sim, path)
            if hasattr(value, "get") and not isinstance(value, np.ndarray):
                value = value.get()
            out[path] = value.item() if isinstance(value, np.generic) or (
                isinstance(value, np.ndarray) and value.ndim == 0) else value
        if self.rng_path:
            out["__rng__"] = rng_state_dumps(_resolve(sim, self.rng_path))
        return out

    def set_extra(self, sim, values: Mapping[str, Any]) -> None:
        for path in self.extra:
            obj, last = _parent(sim, path)
            setattr(obj, last, values.get(path))
        if self.rng_path:
            if "__rng__" not in values:
                raise KeyError("stored state has no random-generator state")
            rng_state_loads(_resolve(sim, self.rng_path), values["__rng__"])

    def has_extra(self) -> bool:
        return bool(self.extra or self.rng_path)

    def after_restore(self, sim) -> None:
        if self.on_restore:
            _resolve(sim, self.on_restore if self.on_restore.endswith("()")
                     else self.on_restore + "()")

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
