"""Experiment output layer (pfc_models.io, docs/EXPERIMENTS.md).

Kill and preemption tests run tests/experiment_helpers/driver.py as a separate
process and compare the result with an uninterrupted run bit for bit. Use a
local filesystem for the temporary directory (pytest's default /tmp), not Z:.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

from experiment_helpers import toy_sim as toy
from pfc_models.io import Experiment, ParamsMismatch, Preempted, PREEMPTED_EXIT, StageOrderError
from pfc_models.io.config import dumps

HERE = Path(__file__).parent
DRIVER = HERE / "experiment_helpers" / "driver.py"
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(
    [str(HERE), str(HERE.parent / "src"), os.environ.get("PYTHONPATH", "")])}


def drive(root, *args, timeout=120):
    return subprocess.run([sys.executable, str(DRIVER), str(root), *args], env=ENV,
                          capture_output=True, text=True, timeout=timeout)


def assert_same_experiment(a, b):
    with Experiment.open(a) as ra, Experiment.open(b) as rb:
        sa, sb = ra.stages, rb.stages
        assert [(s["name"], s["status"], s["n_frames"]) for s in sa] == \
               [(s["name"], s["status"], s["n_frames"]) for s in sb]
        for x, y in zip(ra, rb):
            assert x.recorded == y.recorded
            for name in x.recorded:
                np.testing.assert_array_equal(x.field(name)[:], y.field(name)[:])
            np.testing.assert_array_equal(x.step, y.step)
            if x.time is not None:
                np.testing.assert_array_equal(x.time, y.time)
            for name in x.per_frame:
                np.testing.assert_array_equal(x.values(name), y.values(name))
            for name in x.state_fields:
                np.testing.assert_array_equal(x.final["fields"][name], y.final["fields"][name])
            assert x.final["extra"] == y.final["extra"]
            assert x.final["time"] == y.final["time"] or \
                (np.isnan(x.final["time"]) and np.isnan(y.final["time"]))


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("ref") / "exp"
    out = drive(root)
    assert out.returncode == 0, out.stderr
    return root


# 1. round trip --------------------------------------------------------------------
def test_round_trip(reference):
    with Experiment.open(reference) as exp:
        assert [s["name"] for s in exp.stages] == ["relax", "anneal", "minimize", "noisy climb"]
        assert all(s["status"] == "complete" for s in exp.stages)
        relax, anneal, mini, climb = (exp[n] for n in ("relax", "anneal", "minimize",
                                                       "noisy climb"))

        # experiment-level default: phi every frame, V every 5th, both float32
        assert relax.recorded == {"phi": {"kind": "state", "dtype": "float32", "every": 1},
                                  "V": {"kind": "state", "dtype": "float32", "every": 5}}
        assert relax.n_frames == 31 and relax.phi.shape == (31, 32, 36)
        assert relax.V.shape == (7, 32, 36)                       # frames 0, 5, ..., 30
        np.testing.assert_array_equal(relax.steps_of("V"), np.arange(0, 301, 50))
        assert relax.phi.dtype == np.float32
        assert relax.final["fields"]["phi"].dtype == np.float64
        assert set(relax.final["fields"]) == {"phi", "V"} == set(relax.state_fields)
        assert relax.initial["phi"].dtype == np.float64
        np.testing.assert_array_equal(relax.step, np.arange(0, 301, 10))
        np.testing.assert_allclose(relax.time, relax.step * 0.05, rtol=1e-12)
        np.testing.assert_array_equal(relax.phi[0], toy.ToySim().phi.astype(np.float32))
        e = relax.values("energy")
        assert np.isnan(e[0]) and np.all(np.isfinite(e[1:]))
        assert "__rng__" in relax.final["extra"]

        d = anneal.initial["phi"] - relax.final["fields"]["phi"]
        assert d[5, 5] == 1.0 and np.count_nonzero(d) == 1
        assert anneal.time[0] == relax.final["time"]
        assert anneal.varying == ["D"]
        np.testing.assert_allclose(anneal.values("D")[1:], 1.0 + 0.002 * anneal.step[:-1])

        assert mini.time is None and mini.attrs["evolution"] == "minimization"
        assert mini.n_frames == 61 and list(mini.recorded) == ["phi"]   # stage override
        assert set(mini.final["fields"]) == {"phi", "V"}               # state still whole

        # per-stage record: state, available and driver arrays, mixed dtype and stride
        rec = climb.recorded
        assert rec["noise"] == {"kind": "available", "dtype": "float64", "every": 2}
        assert rec["phi_coarse"]["kind"] == "driver"
        assert rec["phi_coarse"]["source"] == "phi_coarse"
        assert climb.n_frames == 41
        assert climb.V.shape[0] == 14 and climb.noise.shape[0] == 21
        assert climb.noise.dtype == np.float64
        assert np.all(climb.noise[0] == 0) and np.std(climb.noise[-1]) == pytest.approx(0.05, rel=0.2)
        # V was switched on between stages and then moves one cell per frame
        v0 = climb.initial["V"]
        assert v0.max() == pytest.approx(0.2) and np.argmax(v0[16]) == 9
        np.testing.assert_array_equal(climb.V[1], np.roll(v0, 3, axis=1).astype(np.float32))
        from pfc_models.analysis.coarsen import coarsen
        np.testing.assert_allclose(climb.phi_coarse[-1],
                                   coarsen(climb.final["fields"]["phi"], 1.0, dx=0.5),
                                   atol=1e-6)

        assert relax.params["label"] == "toy" and relax.params["meanDensity"] is None
        np.testing.assert_array_equal(relax.params["kvec"], [1.0, 2.0])
        assert relax.geometry["Nx"] == 36 and relax.geometry["dx"] == 0.5
        assert relax.attrs["code_host"]

        all_phi = exp.frames("phi")
        assert all_phi["data"].shape[0] == 31 + 21 + 61 + 41
        assert list(np.unique(all_phi["stage"])) == [0, 1, 2, 3]
        all_v = exp.frames("V")                       # minimize did not record V
        assert list(np.unique(all_v["stage"])) == [0, 1, 3]
        assert exp.config == {"Nx": 36, "Ny": 32, "seed": 0}

    with h5py.File(reference / "experiment.h5", "r", locking=False) as m:
        table = m["stages"][()]
        assert [r["name"].decode() for r in table] == ["relax", "anneal", "minimize",
                                                       "noisy climb"]
        assert m["stage/relax/phi"].shape == (31, 32, 36)        # external link
    assert not (reference / "checkpoint.h5").exists()


def test_frames_slicing(reference):
    with Experiment.open(reference) as exp:
        phi = exp["relax"].phi
        full = phi[:]
        np.testing.assert_array_equal(phi[-1], full[-1])
        np.testing.assert_array_equal(phi[2:9:3], full[2:9:3])
        np.testing.assert_array_equal(phi[9:2:-3], full[9:2:-3])
        np.testing.assert_array_equal(phi[::-1], full[::-1])
        with pytest.raises(IndexError):
            phi[31]


def test_to_xarray(reference):
    pytest.importorskip("xarray")
    with Experiment.open(reference) as exp:
        ds = exp["relax"].to_xarray()
        assert ds.phi.dims == ("step", "y", "x")
        assert ds.V.dims == ("step_V", "y", "x")
        assert float(ds.time[-1]) == pytest.approx(15.0)


# 2. hard kills -------------------------------------------------------------------
def test_kill_resume_bit_exact(tmp_path, reference):
    root = tmp_path / "exp"
    rng = np.random.default_rng(1)
    kills = 0
    while True:
        p = subprocess.Popen([sys.executable, str(DRIVER), str(root), "0.004"], env=ENV,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, err = p.communicate(timeout=None if kills >= 50 else rng.uniform(0.4, 1.6))
            assert p.returncode == 0, err
            break
        except subprocess.TimeoutExpired:
            p.send_signal(signal.SIGKILL)
            p.communicate()
            kills += 1
            for f in list((root / "stages").glob("*.h5")) + [root / "checkpoint.h5"]:
                if f.exists():                            # every file must still open
                    h5py.File(f, "r", locking=False).close()
    print(f"\n{kills} hard kills before the experiment finished")
    assert kills >= 10, f"only {kills} kills landed; the test did not exercise resume"
    assert_same_experiment(root, reference)


# 3. preemption --------------------------------------------------------------------
def test_preemption_then_resubmit(tmp_path, reference):
    root = tmp_path / "exp"
    p = subprocess.Popen([sys.executable, str(DRIVER), str(root), "0.01"], env=ENV,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 60
    while len(list((root / "stages").glob("01-*.h5"))) == 0:
        assert time.time() < deadline and p.poll() is None
        time.sleep(0.05)
    time.sleep(0.2)
    p.send_signal(signal.SIGUSR1)
    out, err = p.communicate(timeout=60)
    assert p.returncode == PREEMPTED_EXIT, err
    with Experiment.open(root) as exp:
        assert [s["status"] for s in exp.stages] == ["complete", "interrupted"]
    assert (root / "checkpoint.h5").exists()

    out = drive(root)
    assert out.returncode == 0, out.stderr
    assert "resuming stage 01 'anneal'" in out.stderr
    assert_same_experiment(root, reference)


# 4. finished stages are skipped ------------------------------------------------------
def test_rerun_skips_finished_stages(tmp_path, reference):
    import shutil
    root = tmp_path / "exp"
    shutil.copytree(reference, root)
    out = drive(root, "--forbid-body")
    assert out.returncode == 0, out.stderr
    assert_same_experiment(root, reference)


# guards --------------------------------------------------------------------------------
def _relax(n):
    def body(st, sim):
        for _ in range(n):
            sim.TimeStep()
            st.write(sim, step=st.step + 1)
    return body


def _exp(root, **kw):
    return Experiment.create_or_open(root, "toy", {"a": 1}, state=toy.STATE,
                                     handle_signals=False, **kw)


def test_params_mismatch_and_rebuild(tmp_path):
    root = tmp_path / "exp"
    _exp(root).stage("s", toy.ToySim(dt=0.05), _relax(5))
    with pytest.raises(ParamsMismatch, match="dt"):
        _exp(root).stage("s", toy.ToySim(dt=0.1), _relax(5))
    sim = _exp(root).stage("s", toy.ToySim(dt=0.1), _relax(5), rebuild=toy.rebuild)
    assert sim.Model.dt == 0.05 and sim.State.t == pytest.approx(0.25)


def test_stage_order_error(tmp_path):
    root = tmp_path / "exp"
    _exp(root).stage("first", toy.ToySim(), _relax(2))
    with pytest.raises(StageOrderError, match="first"):
        _exp(root).stage("renamed", toy.ToySim(), _relax(2))


def test_config_mismatch(tmp_path):
    root = tmp_path / "exp"
    _exp(root)
    with pytest.raises(ValueError, match="different config"):
        Experiment.create_or_open(root, "toy", {"a": 2}, state=toy.STATE, handle_signals=False)


def test_find_or_create_reuses_earlier_date(tmp_path):
    cfg = {"x": 1.5, "nested": {"k": [1, 2]}}
    first = Experiment.find_or_create(tmp_path, "toy", cfg, state=toy.STATE,
                                      handle_signals=False).root
    older = first.with_name("20200101" + first.name[8:])
    first.rename(older)
    again = Experiment.find_or_create(tmp_path, "toy", cfg, state=toy.STATE,
                                      handle_signals=False).root
    assert again == older


def test_stop_request_in_process(tmp_path):
    root = tmp_path / "exp"
    exp = _exp(root)

    def body(st, sim):
        for _ in range(10):
            sim.TimeStep()
            if st.step == 4:
                exp.stop_requested = signal.SIGUSR1
            st.write(sim, step=st.step + 1)

    with pytest.raises(Preempted):
        exp.stage("s", toy.ToySim(), body)
    sim = _exp(root).stage("s", toy.ToySim(), _relax(5))
    ref = toy.ToySim()
    for _ in range(10):
        ref.TimeStep()
    np.testing.assert_array_equal(sim.phi, ref.phi)


def test_record_errors(tmp_path):
    exp = _exp(tmp_path / "exp")
    with pytest.raises(KeyError, match="not a state field"):
        exp.stage("s", toy.ToySim(), _relax(2), record={"psi": {}})
    exp = _exp(tmp_path / "exp2")
    with pytest.raises(ValueError, match="model array"):
        exp.stage("s", toy.ToySim(), _relax(2), record={"phi": lambda s: s.phi})
    exp = _exp(tmp_path / "exp3")
    with pytest.raises(ValueError, match="unknown options"):
        exp.stage("s", toy.ToySim(), _relax(2), record={"phi": {"stride": 2}})


def test_record_cannot_change_mid_stage(tmp_path):
    root = tmp_path / "exp"
    exp = _exp(root)

    def body(st, sim):
        for _ in range(6):
            sim.TimeStep()
            if st.step == 3:
                exp.stop_requested = signal.SIGUSR1
            st.write(sim, step=st.step + 1)

    with pytest.raises(Preempted):
        exp.stage("s", toy.ToySim(), body, record={"phi": {}, "V": {"every": 2}})
    with pytest.raises(StageOrderError, match="Recording cannot change"):
        _exp(root).stage("s", toy.ToySim(), _relax(3), record={"phi": {}})


def test_noisy_stage_stop_resume_bit_exact(tmp_path):
    def run(root, stop_at=None):
        exp = _exp(root, checkpoint_every=4)

        def body(st, sim):
            while st.step < 30:
                sim.Pot.V[...] = np.roll(sim.Pot.V, 1, axis=1)
                sim.TimeStep()
                if st.step + 1 == stop_at:
                    exp.stop_requested = signal.SIGUSR1
                st.write(sim, step=st.step + 1)

        sim = toy.ToySim()
        sim.Pot.V[3, :5] = 1.0
        sim.Model.noise_amp = np.float64(0.1)
        return exp.stage("noisy", sim, body,
                         record={"phi": {}, "V": {}, "noise": {"dtype": np.float64}})

    ref = run(tmp_path / "ref")
    with pytest.raises(Preempted):
        run(tmp_path / "cut", stop_at=13)       # last checkpoint was at 12
    sim = run(tmp_path / "cut")
    np.testing.assert_array_equal(sim.phi, ref.phi)
    np.testing.assert_array_equal(sim.Pot.V, ref.Pot.V)
    assert sim.State.rng.bit_generator.state == ref.State.rng.bit_generator.state
    assert_same_experiment(tmp_path / "cut", tmp_path / "ref")


def test_toml_writer_round_trip():
    import tomllib
    cfg = {"a": 1, "b": 2.5, "c": "x\"y", "d": [1, 2], "e": True, "f": float("inf"),
           "t": {"u": 1, "v": {"w": "z"}}}
    assert tomllib.loads(dumps(cfg)) == cfg


# a real catalogue model ------------------------------------------------------------
def test_logpfc_cpu_preempt_resume_bit_exact(tmp_path):
    pytest.importorskip("pyfftw")
    pytest.importorskip("numba")
    from pfc_models.models.logpfc_cpu import simulation as m

    def build():
        q = 0.9648639799649456
        a, h = 4 * np.pi / (np.sqrt(3) * q), 4 * np.pi / q
        g = m.Build2DGeometry(Nx=28, Ny=24, Lx=2 * a, Ly=h)
        p = m.BuildLogPFCModelParameters(Gamma=1.0, beta=0.5, q0=1.0, epsilon=-0.9, g=-2.0,
                                         dt=0.1, meanDensity=0.6326)
        sim = m.BuildCupyGPU_Simulation(p, g, 1)
        X, Y = g.X, g.Y
        phi = 0.6326 * (1 + 0.15 * (2 * np.cos(np.sqrt(3) / 2 * q * X) * np.cos(q * Y / 2)
                                    + np.cos(q * Y)))
        sim.State.phi[...] = phi
        return sim

    def run(root, stop_at=None):
        exp = Experiment.create_or_open(root, "logpfc_cpu", {"test": 1},
                                        handle_signals=False, checkpoint_every=2)

        def relax(st, sim):
            while st.step < 200:
                for _ in range(20):
                    sim.TimeStep()
                if st.step + 20 == stop_at:
                    exp.stop_requested = signal.SIGUSR1
                st.write(sim, step=st.step + 20, energy=sim.CalculateFreeEnergy())

        sim = exp.stage("crystal relax", build(), relax)
        sim.State.phi[12, 14] = 1e-6                      # punch a hole
        return exp.stage("vacancy relax", sim, relax)

    ref = run(tmp_path / "ref")
    with pytest.raises(Preempted):
        run(tmp_path / "cut", stop_at=100)                  # dies inside stage 0
    sim = run(tmp_path / "cut")
    np.testing.assert_array_equal(sim.phi, ref.phi)
    assert sim.t == ref.t
    assert_same_experiment(tmp_path / "cut", tmp_path / "ref")


def test_logpfc_extv_potential_restored_bit_exact(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no GPU")
    from pfc_models.models.logpfc_extv import simulation as m

    def build():
        q = 1.0
        a, h = 4 * np.pi / (np.sqrt(3) * q), 4 * np.pi / q
        g = m.BuildGeometry(Nx=32, Ny=28, Lx=2 * a, Ly=h)
        p = m.BuildLogPFCModel_withVacancyForce_Parameters(
            Gamma=1.0, beta=0.5, q0=1.0, epsilon=-0.2145, g=-2.0, dt=7.5e-3,
            meanDensity=0.74, V0=-1e-4, potWidth=10.0)
        sim = m.BuildCupyGPU_Simulation(p, g)
        X, Y = g.X, g.Y
        phi = 0.74 * (1 + 0.3 * (2 * np.cos(np.sqrt(3) / 2 * X) * np.cos(Y / 2) + np.cos(Y)))
        sim.State.phi[...] = cp.asarray(phi)
        return sim

    def run(root, stop_at=None):
        exp = Experiment.create_or_open(root, "logpfc_extv", {"test": 1},
                                        handle_signals=False, checkpoint_every=2)

        def drive_v(st, sim):                  # V moves from its previous value, so
            while st.step < 400:               # only a restore of V can recover it
                sim._externalV.SetPotential(1.0, cp.roll(sim._externalV.V, 1, axis=1))
                for _ in range(20):
                    sim.TimeStep()
                if st.step + 20 == stop_at:
                    exp.stop_requested = signal.SIGUSR1
                st.write(sim, step=st.step + 20)

        sim = build()
        sim._externalV.SetPotential_alongX(-1e-3, 1.0, 2.0, 5.0)
        return exp.stage("driven", sim, drive_v, record={"phi": {}, "V": {"every": 2}})

    ref = run(tmp_path / "ref")
    with pytest.raises(Preempted):
        run(tmp_path / "cut", stop_at=220)
    sim = run(tmp_path / "cut")
    np.testing.assert_array_equal(sim.phi.get(), ref.phi.get())
    np.testing.assert_array_equal(sim._externalV.V.get(), ref._externalV.V.get())
    assert_same_experiment(tmp_path / "cut", tmp_path / "ref")
    with Experiment.open(tmp_path / "ref") as exp:
        assert set(exp["driven"].final["fields"]) == {"phi", "V"}
        assert exp["driven"].V.shape[0] == 11
