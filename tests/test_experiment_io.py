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
            np.testing.assert_array_equal(x.phi[:], y.phi[:])
            np.testing.assert_array_equal(x.step, y.step)
            if x.time is not None:
                np.testing.assert_array_equal(x.time, y.time)
            for name in x.per_frame:
                np.testing.assert_array_equal(x.values(name), y.values(name))
            np.testing.assert_array_equal(x.final["fields"]["phi"], y.final["fields"]["phi"])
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
        assert [s["name"] for s in exp.stages] == ["relax", "anneal", "minimize"]
        assert all(s["status"] == "complete" for s in exp.stages)
        relax, anneal, mini = exp["relax"], exp["anneal"], exp["minimize"]

        assert relax.n_frames == 31 and relax.phi.shape == (31, 32, 36)
        assert relax.phi.dtype == np.float32
        assert relax.final["fields"]["phi"].dtype == np.float64
        assert relax.initial["phi"].dtype == np.float64
        np.testing.assert_array_equal(relax.step, np.arange(0, 301, 10))
        np.testing.assert_allclose(relax.time, relax.step * 0.05, rtol=1e-12)
        # frame 0 is the stage's start state; energy was not written for it
        np.testing.assert_array_equal(relax.phi[0], toy.ToySim().phi.astype(np.float32))
        e = relax.values("energy")
        assert np.isnan(e[0]) and np.all(np.isfinite(e[1:]))

        # the vacancy edit is in anneal's frame 0, not in relax's final state
        d = anneal.initial["phi"] - relax.final["fields"]["phi"]
        assert d[5, 5] == 1.0 and np.count_nonzero(d) == 1
        assert anneal.time[0] == relax.final["time"]        # time is cumulative
        assert anneal.varying == ["D"]
        np.testing.assert_allclose(anneal.values("D")[1:], 1.0 + 0.002 * anneal.step[:-1])

        assert mini.time is None and mini.attrs["evolution"] == "minimization"
        assert mini.n_frames == 61
        assert relax.params["label"] == "toy" and relax.params["meanDensity"] is None
        np.testing.assert_array_equal(relax.params["kvec"], [1.0, 2.0])
        assert relax.geometry["Nx"] == 36 and relax.geometry["dx"] == 0.5
        assert relax.attrs["code_host"]

        all_phi = exp.frames("phi")
        assert all_phi["data"].shape[0] == 31 + 21 + 61
        assert list(np.unique(all_phi["stage"])) == [0, 1, 2]
        assert exp.config == {"Nx": 36, "Ny": 32, "seed": 0}

    with h5py.File(reference / "experiment.h5", "r", locking=False) as m:
        table = m["stages"][()]
        assert [r["name"].decode() for r in table] == ["relax", "anneal", "minimize"]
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
