"""Experiments: multistage runs that survive preemption (docs/EXPERIMENTS.md).

    with Experiment.find_or_create(DATA / "c5-vacancy", "logpfc", cfg) as exp:
        sim = build(cfg)
        sim = exp.stage("1-mode relax", sim, relax)
        insert_vacancy(sim, i, j)
        sim = exp.stage("vacancy relax", sim, relax, note=f"vacancy at ({i},{j})")

A stage body is `body(st, sim)`; it advances the simulation, calls
`st.write(sim, step=...)` for each frame, and may return a rebuilt simulation.
Running the same script again skips finished stages, resumes an interrupted one
from its checkpoint, and continues.
"""
from __future__ import annotations

import glob
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time as _time
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping

import h5py
import numpy as np

from .checkpoint import read_checkpoint, remove_checkpoint, write_checkpoint
from .config import read_config, write_config
from .frames import (SCHEMA, StageReader, append_frame, create_stage, due, finish_stage,
                     h5open, now, set_status, truncate)
from .runid import config_hash, run_id
from .state import StateAccess, params_differ

PREEMPTED_EXIT = 3
MANIFEST = "experiment.h5"
CHECKPOINT = "checkpoint.h5"
STAGES = "stages"


class Preempted(Exception):
    """A stop was requested (SIGUSR1/SIGTERM); the checkpoint is written."""


class ParamsMismatch(ValueError):
    """The simulation handed to a resumed stage has different parameters."""


class StageOrderError(ValueError):
    """The script's stage sequence (or a stage's recording) no longer matches the
    experiment on disk."""


Record = Mapping[str, Any]


def resolve_record(access: StateAccess, record: Record | None) -> dict[str, dict]:
    """Normalize a record= argument to name -> {kind, fn, dtype, every[, source]}.

    Values: {} or {"dtype": ..., "every": n} for a model array (state field or
    available); a function sim -> array, or {"fn": function, "dtype", "every"},
    for a driver-defined array. None records every state field, every frame.
    """
    if record is None:
        record = {name: {} for name in access.fields}
    out = {}
    for name, value in record.items():
        if callable(value):
            value = {"fn": value}
        if not isinstance(value, Mapping):
            raise TypeError(f"record[{name!r}]: give {{}}, options or a function")
        unknown = set(value) - {"fn", "dtype", "every"}
        if unknown:
            raise ValueError(f"record[{name!r}]: unknown options {sorted(unknown)}")
        kind, fn = access.recorder(name, value.get("fn"))
        every = int(value.get("every", 1))
        if every < 1:
            raise ValueError(f"record[{name!r}]: every must be >= 1")
        spec = {"kind": kind, "fn": fn, "dtype": np.dtype(value.get("dtype", np.float32)),
                "every": every}
        if kind == "driver":
            src = value["fn"]
            spec["source"] = getattr(src, "__qualname__", repr(src))
        out[name] = spec
    return out


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not s:
        raise ValueError(f"stage name {name!r} has no letters or digits")
    return s


# provenance --------------------------------------------------------------------
def _git(directory: str, *args: str) -> str:
    try:
        out = subprocess.run(["git", "-C", directory, *args], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


_PROVENANCE: dict[str, str] | None = None


def code_provenance() -> dict[str, str]:
    """pfc-models version, driver script and its commit, host, Slurm job."""
    global _PROVENANCE
    if _PROVENANCE is None:
        pkg = str(Path(__file__).resolve().parents[1])
        script = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else ""
        script_dir = os.path.dirname(script) if script else ""
        _PROVENANCE = {
            "code_pfc_models": _git(pkg, "describe", "--tags", "--always", "--dirty"),
            "code_script": script,
            "code_script_commit": (_git(script_dir, "describe", "--tags", "--always", "--dirty")
                                   if script_dir else ""),
            "code_host": socket.gethostname(),
            "code_slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        }
    return dict(_PROVENANCE)


# writing ---------------------------------------------------------------------------
class Experiment:
    """An experiment directory open for writing. See the module docstring."""

    def __init__(self, root, model: str, *, state: Mapping[str, Any] | None = None,
                 record: Record | None = None,
                 checkpoint_every: int = 10, checkpoint_minutes: float = 30.0,
                 handle_signals: bool = True):
        """record: what stages record unless they say otherwise (see Experiment.stage);
        None records every state field, every frame, as float32."""
        self.root = Path(root)
        self.model = model
        self.state = state
        self.record = record
        self.checkpoint_every = int(checkpoint_every)
        self.checkpoint_minutes = float(checkpoint_minutes)
        self.stop_requested: int | None = None
        self._next_index = 0
        self._parent = ""
        self._previous_handlers: dict[int, Any] = {}
        (self.root / STAGES).mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)
        if handle_signals:
            self._install_signals()
        self._write_manifest()

    # construction -------------------------------------------------------------
    @classmethod
    def create_or_open(cls, root, model: str, config: Mapping[str, Any] | None = None,
                       **kwargs) -> "Experiment":
        Path(root).mkdir(parents=True, exist_ok=True)
        if config is not None:
            write_config(root, config)
        return cls(root, model, **kwargs)

    @classmethod
    def find_or_create(cls, base, model: str, config: Mapping[str, Any],
                       **kwargs) -> "Experiment":
        """Reuse the directory of an earlier submission with this config, whatever
        its date, else create `base/YYYYMMDD-<model>-<hash>` dated today."""
        matches = sorted(glob.glob(os.path.join(base, f"*-{model}-{config_hash(config)}")))
        root = matches[-1] if matches else os.path.join(base, run_id(model, config))
        return cls.create_or_open(root, model, config, **kwargs)

    @staticmethod
    def open(root) -> "ExperimentReader":
        return ExperimentReader(root)

    # signals ------------------------------------------------------------------
    def _install_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            self._previous_handlers[sig] = signal.signal(sig, self._on_signal)

    def _on_signal(self, signum, frame) -> None:
        self.stop_requested = signum
        print(f"[experiment] {signal.Signals(signum).name}: checkpoint at the next frame, "
              "then stop", file=sys.stderr, flush=True)

    def close(self) -> None:
        for sig, handler in self._previous_handlers.items():
            signal.signal(sig, handler)
        self._previous_handlers.clear()

    def __enter__(self) -> "Experiment":
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        if exc_type is not None and issubclass(exc_type, Preempted):
            print(f"[experiment] preempted; resubmit to continue (exit {PREEMPTED_EXIT})",
                  file=sys.stderr, flush=True)
            sys.exit(PREEMPTED_EXIT)
        return False

    # stages -------------------------------------------------------------------
    def _existing(self, index: int) -> str | None:
        found = sorted(glob.glob(str(self.root / STAGES / f"{index:02d}-*.h5")))
        if len(found) > 1:
            raise StageOrderError(f"more than one stage file with index {index}: {found}")
        return found[0] if found else None

    def stage(self, name: str, sim, body: Callable[["StageRun", Any], Any], *,
              evolution: str = "dynamics", method: str = "", note: str = "",
              record: Record | None = None, varying: tuple[str, ...] = (),
              rebuild: Callable[[dict, dict], Any] | None = None):
        """Run, resume or skip one stage. Returns the simulation to continue with.

        record    what this stage stores per frame; replaces the experiment's default.
                  name -> {} or {"dtype": np.float64, "every": 10} for a model array
                  (a state field, or one the model lists as available, e.g. noise);
                  name -> function(sim) or {"fn": function, ...} for a driver-defined
                  array (coarsened phi, ...). Recording never affects resuming: the
                  full state is always in checkpoints and at stage start and end.

        varying   parameters the stage changes (annealing); recorded per frame, and on
                  restore set back on the parameter object. Use only for parameters
                  the model reads at every step; a model that precomputes from them
                  (ETD kernels from dt or epsilon) needs `rebuild`.
        rebuild   rebuild(params, fields) -> sim, called when a restored state's
                  parameters differ from the simulation passed in.
        """
        if evolution not in ("dynamics", "minimization"):
            raise ValueError("evolution is 'dynamics' or 'minimization'")
        index = self._next_index
        self._next_index += 1
        varying = tuple(varying)
        access = StateAccess(self.model, self.state)
        rec = resolve_record(access, record if record is not None else self.record)
        with_time = evolution == "dynamics"
        path = self._existing(index)

        if path is None:
            path = str(self.root / STAGES / f"{index:02d}-{slug(name)}.h5")
            initial = access.get_fields(sim)
            params = access.get_params(sim)
            t0 = access.get_time(sim)
            st = StageRun(self, access, path, index, name, evolution, varying, rec,
                          step=0, time=t0, n_frames=0, resumed=False)
            frame0 = st._arrays(sim, initial, 0)
            create_stage(path, attrs={
                "experiment_id": self.root.name, "index": index, "name": name,
                "parent": self._parent, "evolution": evolution, "method": method,
                "model": self.model, "note": note, "t_start": t0, **code_provenance()},
                params=params, geometry=access.get_geometry(sim), initial=initial,
                record=rec, frame0=frame0, with_time=with_time, varying=varying,
                extra=access.get_extra(sim))
            st._append(frame0, 0, t0 if with_time else None, params, {})
        else:
            with StageReader(path) as r:
                if r.name != name:
                    raise StageOrderError(
                        f"stage {index} on disk is {r.name!r}, the script calls it {name!r}")
                status, final, schema = r.status, r.final, r.schema
                stored_record = r.recorded
                start = {"fields": r.initial, "step": 0, "time": float(r.attrs["t_start"]),
                         "params": r.params, "extra": r.initial_extra,
                         "n_frames": min(r.n_frames, 1)}
            if status == "complete":
                sim = self._restore(access, sim, final, varying, rebuild, schema)
                self._parent = name
                return sim
            _check_record(name, rec, stored_record)
            ck = read_checkpoint(self.root / CHECKPOINT)
            if ck is not None and (ck["stage_index"], ck["stage_name"]) == (index, name):
                start = ck
            sim = self._restore(access, sim, start, varying, rebuild, schema)
            truncate(path, start["n_frames"])
            set_status(path, "running")
            st = StageRun(self, access, path, index, name, evolution, varying, rec,
                          step=start["step"], time=start["time"],
                          n_frames=start["n_frames"], resumed=True)
            if st.n_frames == 0:                # killed before frame 0 was written
                st._append(st._arrays(sim, access.get_fields(sim), 0), 0,
                           start["time"] if with_time else None, access.get_params(sim), {})
            print(f"[experiment] resuming stage {index:02d} {name!r} at step {st.step}",
                  file=sys.stderr, flush=True)

        self._write_manifest()
        try:
            result = body(st, sim)
        except BaseException:
            set_status(path, "interrupted")
            self._write_manifest()
            raise
        if result is not None:
            sim = result
        t_end = access.get_time(sim)
        if with_time and t_end != st.time:
            warnings.warn(f"stage {name!r} ended at t={t_end}, after its last frame "
                          f"(t={st.time}); /final keeps the end state but the step label "
                          "of the last frame. End the body with st.write().", stacklevel=2)
        finish_stage(path, final=access.get_fields(sim), step=st.step,
                     time=t_end, params=access.get_params(sim), extra=access.get_extra(sim))
        remove_checkpoint(self.root / CHECKPOINT)
        self._parent = name
        self._write_manifest()
        return sim

    def _restore(self, access: StateAccess, sim, state: Mapping[str, Any],
                 varying: tuple[str, ...], rebuild, schema: int = 2):
        diff = params_differ(access.get_params(sim), state["params"])
        if diff and rebuild is not None:
            sim = rebuild(dict(state["params"]), dict(state["fields"]))
        elif diff:
            fixed = [k for k in diff if k not in varying]
            if fixed:
                raise ParamsMismatch(
                    f"parameters {fixed} differ from the stored stage; the driver script "
                    "changed, or the stage changes them (pass varying=... or rebuild=...)")
            # varying parameters the model reads live (not precomputed): set them back
            access.set_params(sim, {k: state["params"][k] for k in diff})
        fields = dict(state["fields"])
        missing = set(access.fields) - set(fields)
        if missing and schema < 2:
            # written before these were declared state: keep what the driver set up
            warnings.warn(f"stage written with schema {schema} has no {sorted(missing)}; "
                          "keeping the simulation's current values", stacklevel=3)
            fields.update({k: v for k, v in access.get_fields(sim).items() if k in missing})
        access.set_fields(sim, fields)
        if not np.isnan(state["time"]):
            access.set_time(sim, state["time"])
        if access.has_extra():
            extra = dict(state.get("extra", {}))
            if access.rng_path and "__rng__" not in extra and schema < 2:
                extra["__rng__"] = access.get_extra(sim)["__rng__"]
            access.set_extra(sim, extra)
        access.after_restore(sim)
        return sim

    # manifest -----------------------------------------------------------------
    def _write_manifest(self) -> None:
        write_manifest(self.root, self.model)


def write_manifest(root, model: str) -> None:
    """Rebuild experiment.h5 from the stage files (tmp + atomic rename)."""
    root = Path(root)
    rows = []
    for path in sorted(glob.glob(str(root / STAGES / "*.h5"))):
        try:
            with StageReader(path) as r:
                step = r.step
                time = r.time
                rows.append((r.index, r.name, os.path.relpath(path, root), r.status,
                             r.attrs.get("evolution", ""), r.n_frames,
                             int(step[-1]) if len(step) else -1,
                             float(time[0]) if time is not None and len(time) else np.nan,
                             float(time[-1]) if time is not None and len(time) else np.nan))
        except (OSError, KeyError) as err:
            warnings.warn(f"manifest: cannot read {path}: {err}")
    sdt = h5py.string_dtype()
    dtype = np.dtype([("index", "i4"), ("name", sdt), ("file", sdt), ("status", sdt),
                      ("evolution", sdt), ("n_frames", "i8"), ("last_step", "i8"),
                      ("t_first", "f8"), ("t_last", "f8")])
    table = np.array(rows, dtype=dtype)

    path = root / MANIFEST
    created, jobs = now(), []
    if path.exists():
        try:
            with h5open(path) as old:
                created = old.attrs.get("created", created)
                jobs = [j.decode() if isinstance(j, bytes) else str(j)
                        for j in np.atleast_1d(old.attrs.get("slurm_jobs", []))]
        except OSError:
            pass
    job = os.environ.get("SLURM_JOB_ID")
    if job and job not in jobs:
        jobs.append(job)

    tmp = str(path) + ".tmp"
    with h5open(tmp, "w") as f:
        f.attrs["schema"] = SCHEMA
        f.attrs["experiment_id"] = root.name
        f.attrs["model"] = model
        f.attrs["created"] = created
        f.attrs["updated"] = now()
        f.attrs["slurm_jobs"] = np.array(jobs, dtype=sdt)
        for key, value in code_provenance().items():
            f.attrs[key] = value
        f.create_dataset("stages", data=table)
        g = f.create_group("stage")
        for row in rows:
            g[row[1].replace("/", "_")] = h5py.ExternalLink(row[2], "/frames")
    os.replace(tmp, path)


def _check_record(name: str, rec: Mapping[str, dict], stored: Mapping[str, dict]) -> None:
    now_ = {k: (v["kind"], np.dtype(v["dtype"]).name, int(v["every"])) for k, v in rec.items()}
    then = {k: (v["kind"], np.dtype(v["dtype"]).name, int(v["every"])) for k, v in stored.items()}
    if now_ != then:
        raise StageOrderError(f"stage {name!r} was started recording {then}; the script now "
                              f"asks for {now_}. Recording cannot change mid-stage.")


class StageRun:
    """Handed to a stage body: writes frames and checkpoints."""

    def __init__(self, exp: Experiment, access: StateAccess, path: str, index: int,
                 name: str, evolution: str, varying: tuple[str, ...],
                 record: Mapping[str, dict], *, step: int,
                 time: float, n_frames: int, resumed: bool):
        self.exp, self.access, self.path = exp, access, path
        self.index, self.name, self.evolution, self.varying = index, name, evolution, varying
        self.record = record
        self.step, self.time, self.n_frames, self.resumed = step, time, n_frames, resumed
        self._since_checkpoint = 0
        self._last_checkpoint = _time.monotonic()

    def __repr__(self):
        return (f"<StageRun {self.index:02d} {self.name!r} step={self.step} "
                f"frames={self.n_frames}{' resumed' if self.resumed else ''}>")

    def _arrays(self, sim, state_fields, frame_index: int) -> dict[str, np.ndarray]:
        """The recorded arrays due at this frame index (state fields reused)."""
        out = {}
        for name in due(self.record, frame_index):
            spec = self.record[name]
            out[name] = state_fields[name] if spec["kind"] == "state" else spec["fn"](sim)
        return out

    def _append(self, arrays, step, time, params, values) -> None:
        scalars = {k: float(np.asarray(params[k])) for k in self.varying}
        scalars.update({k: float(v) for k, v in values.items()})
        self.n_frames = append_frame(self.path, arrays=arrays, step=step, time=time,
                                     scalars=scalars)
        self.step = step
        if time is not None:
            self.time = time

    def write(self, sim, step: int, **values: float) -> None:
        """Append a frame of `sim` labelled `step`, plus per-frame values such as
        energy=... . Checkpoints when due; raises Preempted after a stop request."""
        step = int(step)
        if step <= self.step:
            raise ValueError(f"frame step {step} is not after the last frame ({self.step})")
        fields = self.access.get_fields(sim)
        params = self.access.get_params(sim)
        t = self.access.get_time(sim)
        self._append(self._arrays(sim, fields, self.n_frames), step,
                     t if self.evolution == "dynamics" else None, params, values)
        self.time = t
        extra = self.access.get_extra(sim)
        self._since_checkpoint += 1
        due = (self._since_checkpoint >= self.exp.checkpoint_every or
               _time.monotonic() - self._last_checkpoint >= 60 * self.exp.checkpoint_minutes)
        if due or self.exp.stop_requested is not None:
            self._checkpoint(fields, t, params, extra)
        if self.exp.stop_requested is not None:
            set_status(self.path, "interrupted")
            self.exp._write_manifest()
            raise Preempted(f"stopped at stage {self.name!r}, step {step}")

    def checkpoint(self, sim) -> None:
        """Checkpoint now, at the last written frame. The simulation must be in
        the state of that frame (call right after write)."""
        self._checkpoint(self.access.get_fields(sim), self.access.get_time(sim),
                         self.access.get_params(sim), self.access.get_extra(sim))

    def _checkpoint(self, fields, t, params, extra) -> None:
        write_checkpoint(self.exp.root / CHECKPOINT, fields=fields, step=self.step, time=t,
                         params=params, stage_index=self.index, stage_name=self.name,
                         n_frames=self.n_frames, extra=extra)
        self._since_checkpoint = 0
        self._last_checkpoint = _time.monotonic()


# reading -----------------------------------------------------------------------------
class ExperimentReader:
    """Read-only view of an experiment directory; safe on a partial rsync copy."""

    def __init__(self, root):
        self.root = Path(root)
        if not (self.root / STAGES).is_dir():
            raise FileNotFoundError(f"{self.root} is not an experiment directory")
        self._open: dict[str, StageReader] = {}

    @property
    def config(self) -> dict | None:
        return read_config(self.root)

    @property
    def stages(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(glob.glob(str(self.root / STAGES / "*.h5"))):
            with StageReader(path) as r:
                out.append({"index": r.index, "name": r.name, "status": r.status,
                            "evolution": r.attrs.get("evolution", ""),
                            "n_frames": r.n_frames, "file": os.path.basename(path)})
        return out

    def __getitem__(self, key: str | int) -> StageReader:
        for s in self.stages:
            if key == s["name"] or key == s["index"]:
                path = str(self.root / STAGES / s["file"])
                if path not in self._open:
                    self._open[path] = StageReader(path)
                return self._open[path]
        raise KeyError(key)

    def __iter__(self):
        return (self[s["index"]] for s in self.stages)

    def frames(self, field: str, include_running: bool = False) -> dict[str, np.ndarray]:
        """One recorded array over all stages that recorded it:
        {'data', 'stage', 'step', 'time'} arrays, one entry per stored frame."""
        parts: dict[str, list] = {"data": [], "stage": [], "step": [], "time": []}
        for s in self.stages:
            if s["status"] != "complete" and not include_running:
                continue
            r = self[s["index"]]
            if field not in r.recorded:
                continue
            data = r.field(field)[:]
            n = len(data)
            t = r.times_of(field)
            parts["data"].append(data)
            parts["stage"].append(np.full(n, r.index))
            parts["step"].append(r.steps_of(field))
            parts["time"].append(t if t is not None else np.full(n, np.nan))
        return {k: np.concatenate(v) if v else np.empty(0) for k, v in parts.items()}

    def close(self) -> None:
        for r in self._open.values():
            r.close()
        self._open.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
