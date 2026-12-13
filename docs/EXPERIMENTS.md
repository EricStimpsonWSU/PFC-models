# Experiments: multistage simulation output

Status: **implemented 2026-12-13** in `src/pfc_models/io/` (`experiment.py`,
`frames.py`, `checkpoint.py`, `config.py`, `state.py`); tests in
`tests/test_experiment_io.py`.

## Vocabulary

```
Study         a set of experiments (parameter sweeps; not in this spec)
└ Experiment  one prepared system and its whole history       → one directory
  └ Stage     a named segment: "1-mode relax", "hop-3"         → one HDF5 file
    └ Frame   one saved state, labelled by step (and time)
```

A **Simulation** is not in the tree: it is the engine a stage drives, and may be
rebuilt any number of times inside one experiment (a dx change, an adaptive-dt
rebuild). A **job** is one Slurm execution; one experiment may span several jobs
through resubmission.

## Directory layout

The experiment directory *is* the run directory of `CONVENTIONS.md`, same
identifier, same place:

```
data/<paper-or-model>/<experiment-id>/      YYYYMMDD-<model>-<hash>
    config.toml          exact config, written before the first frame (io.config)
    experiment.h5        manifest: small, rewritten atomically at stage transitions
    stages/
        00-1mode-relax.h5
        01-vacancy-relax.h5
        02-hop-1.h5
    checkpoint.h5        latest restart state, float64, replaced atomically
    logs/                created; the job script writes stdout-<jobid>.log here
    movies/
```

`stages/` replaces `frames/` in `CONVENTIONS.md`.

A completed stage file is never opened for writing again, so `rsync` can pull
finished stages while the experiment is still running.

## What is restored and what is recorded

Two separate sets:

| | stored per frame | restored on resume | declared by |
|---|---|---|---|
| **state fields**: phi, V (extv), velocity (hydro, later) | if recorded | always | model (`[state.fields]`) |
| **available arrays**: noise, ... | on request | never | model (`[state.available]`) |
| **driver arrays**: coarsened phi, ... | on request | never | driver (`record=`) |
| **extra / RNG state**: M, generator state | no | always | model (`extra`, `rng`) |

Restoring never depends on recording: the full state (every state field, extra
and RNG state) is always in checkpoints, `/initial` and `/final`, float64.

**Recording is chosen by the experiment.** `record=` on `Experiment` sets the
default; `record=` on a stage replaces it for that stage. Each entry is a name
mapped to options or a function:

```python
record = {
    "phi": {},                                   # a state field, every frame, float32
    "V": {"every": 10},                          # every 10th frame
    "noise": {"dtype": np.float64, "every": 2},  # an available array, on request
    "phi_coarse": lambda s: coarsen(s.phi, a / 2, s.Geometry),       # driver-defined
    "mu_coarse": {"fn": my_mu, "dtype": np.float64, "every": 5},     # ... with options
}
```

Without any `record=`, every state field is recorded every frame as float32.
A stage's recording is fixed when it starts; resuming with a different
`record=` raises `StageOrderError`. `pfc_models.analysis.coarsen(field, sigma,
geometry)` is the shared Gaussian coarse-graining (NumPy or CuPy).

## Stage file

```
/                   attrs: schema=2, experiment_id, index, name, parent,
                           evolution = "dynamics" | "minimization", method,
                           model (catalogue slug), status = "running" | "complete"
                           | "interrupted", created, completed, note, code (see below),
                           state_fields, recorded (JSON: kind, dtype, every per array)
/params             attrs: the full parameter set at stage start (every stage,
                           even if unchanged); arrays as datasets
/initial/<field>    float64 state fields at stage start: the restart point when no
                    checkpoint exists
/initial_extra      attrs: extra stepper state and RNG state at stage start
/geometry           attrs: Nx, Ny, Lx, Ly, dx, dy at stage start
/frames/<array>     (m, Ny, Nx)  a recorded array, float32 unless asked; attrs kind
                                 (state | available | driver) and every. It holds
                                 frames 0, every, 2*every, ... so m = ceil(n/every);
                                 chunks (1, Ny, Nx); shuffle + gzip
/frames/step        (n,) int64   dimension scale on axis 0 of every field (always)
/frames/time        (n,) float64 second dimension scale (dynamics stages only)
/frames/<param>     (n,) float64 parameters declared as varying for this stage
                                 (annealing ramps, dx in a q0* search)
/frames/<scalar>    (n,) float64 per-frame observables: free energy, residual
/final/<field>      (Ny, Nx)     float64 state fields, written on completion; this,
                                 not the last float32 frame, seeds the next stage
/final  attrs:      step, time; groups params and extra (incl. RNG) at completion
```

- **Frame 0** is the state the stage actually starts from (the vacancy already
  cut, the temperature already changed), not a copy of the previous stage's end.
- **Recorded arrays** are whatever `record=` chose (above). Complex arrays are
  stored as h5py complex. Stage files written before 2026-12-13 afternoon are
  schema 1 (phi only, no `recorded` attr) and are still read; resuming one with a
  model that has since gained state fields keeps the driver's values for them.
- **Precision:** `dtype=float64` per stage when needed. `/initial`, `/final`
  and the checkpoint are always float64.
- **Compression:** shuffle + gzip level 1. Measured on the 160² glide frames
  (logpfc_extv, float32): ratio 1.32 at 2.5 ms per frame written; gzip 4 gives
  1.33, lzf 1.25, gzip without shuffle 1.13. PFC fields are noisy in the low
  bits, so compression is a modest saving, not a large one.
- **Whole frames only:** `/frames` attr `n_frames` is written after a frame's
  data. Readers stop there; a resume cuts anything beyond it.
- **`code`** attrs: pfc-models tag or commit (+ dirty flag), driver script
  path and commit, host, Slurm job id(s) — the provenance rule in
  `CONVENTIONS.md`.

### Write protocol

Each `write` opens the stage file, appends one frame, flushes and closes. The
file is open for milliseconds per frame, so a hard kill almost never finds it
open. GPU arrays are pulled with `.get()` by the writer.

## Manifest `experiment.h5`

Attrs: experiment_id, model, created, code, Slurm job ids. Dataset `/stages`
(compound): index, name, file, status, evolution, n_frames, step_start/end,
t_start/end. Group `/stage/<name>` holds an `ExternalLink` to each stage file's
`/frames`, so `h5["stage/hop-3/phi"]` works without knowing file names.

Rewritten to `experiment.h5.tmp` then `os.replace` — never half-written. It can
be rebuilt entirely from the stage files, which carry their own metadata.

## Checkpoint and preemption

`checkpoint.h5`: float64 state fields, step, time, params (including the current
dt), the model's extra stepper state and RNG state, stage index and name. Written to `.tmp`, then `os.replace` (atomic on one
filesystem). Written every `checkpoint_every` frames or `checkpoint_minutes` of
wall time, whichever comes first, and on a stop request.

Preemption: the job script uses

```bash
#SBATCH --signal=B:USR1@300     # 5 min before the limit, to the batch shell
exec python drive.py            # exec, so Python *is* the batch shell
```

`Experiment` installs handlers for `SIGUSR1` and `SIGTERM` that set a flag. The
next `st.write()` sees it, writes the checkpoint, marks the stage
`interrupted`, rewrites the manifest and raises `Preempted`. `Experiment`
catches it and exits with code 3, which the job script can use to resubmit.

## Driving an experiment

Stages are callables, not `with`-blocks: Python cannot skip a `with` body, and
skipping finished stages is the point.

```python
from pfc_models.io import Experiment

def relax(st, sim):
    while not converged(sim):
        for _ in range(500):
            sim.TimeStep()
        st.write(sim, step=st.step + 500, energy=sim.CalculateFreeEnergy())

with Experiment.find_or_create(DATA / "c5-vacancy", "logpfc", cfg) as exp:
    sim = build(cfg)
    sim = exp.stage("1-mode relax", sim, relax, evolution="dynamics")
    insert_vacancy(sim, i, j)
    sim = exp.stage("vacancy relax", sim, relax, note=f"vacancy at ({i},{j})")
    for k in range(1, 11):
        sim = exp.stage(f"hop-{k}", sim, hop)
```

`find_or_create` reuses the directory of an earlier submission with the same
config whatever its date (the identifier's date is the first submission's), so a
resubmission on another day resumes rather than starting over. The `with` block
turns `Preempted` into exit code 3; `exp.stage` returns the simulation to carry
on with, which differs from the one passed in when a stage rebuilt it.

`exp.stage(name, sim, body, ...)` behaves by stage status:

| status on entry | action |
|---|---|
| absent | create file, write params/geometry and frame 0, call `body` |
| `complete` | load `/final` into `sim` (fields, time), skip `body` |
| `interrupted` / `running` | load the checkpoint into `sim`, truncate frames past the checkpoint step, call `body` (`st.step`, `st.time` resume from there) |

Resubmitting the same script therefore resumes where it stopped. Code between
stages (`insert_vacancy`) runs again on resume, which is harmless: the next
stage's restore overwrites the state. On restore, the stored parameters are
compared with `sim`'s. If any differ, `rebuild=fn(params, fields) -> sim` is
called when given (adaptive dt, which rebuilds the sim at a new dt). Without it,
differences in `varying` parameters are set back on the parameter object (valid
only for parameters the model reads at every step), and any other difference
raises `ParamsMismatch`: that catches a driver script edited between submissions.
A varying schedule must be a function of `st.step` (or `st.time`) so a resumed
stage recomputes it.

`step` is supplied by the caller, because only the caller knows what one step
is (a time step, a minimizer iteration).

Options on `exp.stage`: `record`, `varying=("epsilon",)`, `evolution`,
`method`, `note`, `rebuild`.

## Model contract

No base class (see `ARCHITECTURE.md`). Each `model.toml` gains a `[state]`
table naming where the experiment layer finds things, so `simulation.py`
files need no changes:

```toml
[state]
time       = "State.t"      # readable and assignable
params     = "Model"        # vars() gives the parameter set
geometry   = "Geometry"     # Nx, Ny, Lx, Ly, dx, dy
extra      = ["State.M", "State.phi_min", "State.phi_max"]   # optional
rng        = "State.rng"    # optional: generator whose state is saved and restored
on_restore = "RestoreStepper"                                 # optional

[state.fields]              # restored; default: [model].fields, each its own path
phi = "phi"
V   = "_externalV.V"        # dotted paths; arrays supporting x[...] = array

[state.available]           # recordable on request, never restored
noise = "State.noise"       # a path ending in "()" is called
```

`rng` accepts a NumPy `Generator` or `RandomState` (anything exposing
`bit_generator.state` or `get_state()`); its state goes into checkpoints,
`/initial_extra` and `/final/extra` as JSON. No catalogue model draws noise during
its dynamics yet; a model that does should keep its generator and its last noise
realization on the simulation and declare both. CuPy generators need checking
before bit-exact GPU resume is claimed for them.

logpfc_extv declares `V = "_externalV.V"` as a state field: the external
potential is restored with phi, and `RestoreStepper()` recomputes `V_hat` and
∇²V from it (as `SetPotential` does), so a potential the driver moves during a
stage resumes exactly.

**`extra` is load-bearing.** Anything besides the fields and time that the
discrete trajectory depends on must be listed, or a resumed run silently
diverges. logpfc_extv chooses its ETD splitting shift M from the range of phi
at the first step and again when phi leaves that range by 10% (`OptimizeM`). On
the first glide trial, without `extra`, a run resumed at frame 38 drifted from
the uninterrupted one to |Δφ| = 1e-3 by t = 200. With M, phi_min, phi_max saved
and `RestoreStepper()` rebuilding the kernels, all 268 frames match bit for bit.
When migrating a model, look for state that is set lazily or adaptively.

A model outside the catalogue passes `state={...}` (same keys) to
`Experiment.create_or_open`.

`model.toml` already ships as package data, so it is readable at run time.

## Reading

```python
exp = Experiment.open(root)          # read-only; works on a partial rsync copy
exp.stages                           # table from the manifest
st = exp["vacancy relax"]
st.phi[-1], st.time[:], st.params, st.final
st.to_xarray()                       # fields with step/time coordinates
exp.frames("phi")                    # all stages concatenated, with stage index
```

Readers open with `locking=False` (file locking is unreliable on `Z:` through
WSL and on Lustre) and skip stages whose status is `running` unless asked.

## Tests

`tests/test_experiment_io.py` (17 tests, 2026-12-13, WSL venv, h5py 3.16 / HDF5 2.0,
RTX 3050):

1. Round trip of a four-stage toy experiment (dynamics; annealing with a varying
   parameter; minimization recording phi only; a noisy stage with a moving
   potential recording phi, V every 3rd frame, noise as float64 every 2nd, and a
   driver-defined coarsened phi): every value, attribute, stride, link and the
   manifest table.
2. Kill test: 50 `SIGKILL`s at random moments; after each, every stage file and
   the checkpoint open; the finished experiment equals the uninterrupted one bit
   for bit (every recorded array, steps, times, observables, final state, RNG).
3. Preemption: `SIGUSR1` → checkpoint, `interrupted`, exit 3; resubmit resumes
   and matches bit for bit.
4. Skip: rerunning a finished experiment calls no stage body.
5. Guards: parameter mismatch and `rebuild`, stage renamed, config changed,
   unknown or clashing record names, recording changed mid-stage,
   `find_or_create` reusing an earlier date, TOML writer.
6. Noisy stage stopped and resumed in process: phi, V, noise frames and
   generator state bit-exact.
7. logpfc_cpu: preempted inside the first of two stages and resumed; bit-exact.
8. logpfc_extv on the GPU with V moved from its previous value every frame:
   preempted and resumed; phi and V bit-exact.
9. `to_xarray` (skips where xarray is not installed).

Real-model trial: the 1/8 glide series of
`examples/logpfc_extv/.sandbox/run_glide_series.py`, rerun through
`run_glide_experiment.py`, preempted at step 7200 and resubmitted: all 268
frames equal the original `.npz` series. Output 21 MB (float32, gzip) against
55 MB of float64 `.npz` (that run recorded phi only; schema 1).

## Open

- A cross-stage virtual dataset in the manifest (one array for a whole-
  experiment movie). Deferred; `exp.frames()` covers it.
- A sync helper that `rsync`s only stages the manifest marks `complete`.
- The loghydro models get their `[state]` table (velocity as a state field) when
  they are migrated.
- Recording an array only when it changed (V through long static stretches);
  `every` covers most of the need for now.
- `to_xarray` loads a whole stage into memory; a lazy (dask) variant if stages
  outgrow RAM.
