"""Four-stage toy experiment, run as a separate process by the kill and
preemption tests:  python driver.py ROOT [SLEEP_PER_FRAME] [--forbid-body]"""
import sys
import time

import numpy as np

from experiment_helpers import toy_sim as toy
from pfc_models.analysis.coarsen import coarsen
from pfc_models.io import Experiment

root = sys.argv[1]
pause = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 0.0
forbid = "--forbid-body" in sys.argv


def guard():
    if forbid:
        raise RuntimeError("a finished stage's body ran")


def relax(st, sim):
    guard()
    while st.step < 300:
        for _ in range(10):
            sim.TimeStep()
        st.write(sim, step=st.step + 10, energy=float((sim.phi ** 2).mean()))
        time.sleep(pause)


def anneal_D(step):
    return np.float64(1.0 + 0.002 * step)


def anneal(st, sim):
    guard()
    while st.step < 200:
        sim.Model.D = anneal_D(st.step)            # the schedule is a function of step,
        for _ in range(10):                        # so a resumed stage recomputes it
            sim.TimeStep()
        st.write(sim, step=st.step + 10)
        time.sleep(pause)


def minimize(st, sim):
    guard()
    while st.step < 60:
        sim.phi[...] = 0.9 * sim.phi + 0.1 * sim.phi.mean()
        st.write(sim, step=st.step + 1, residual=float(np.abs(sim.phi - sim.phi.mean()).max()))
        time.sleep(pause)


def noisy_climb(st, sim):
    guard()
    while st.step < 400:
        sim.Pot.V[...] = np.roll(sim.Pot.V, 1, axis=1)   # V moves; only a restore recovers it
        for _ in range(10):
            sim.TimeStep()
        st.write(sim, step=st.step + 10)
        time.sleep(pause)


def phi_coarse(sim):
    return coarsen(sim.phi, 1.0, sim.Geometry)


with Experiment.create_or_open(root, "toy", {"Nx": 36, "Ny": 32, "seed": 0},
                               state=toy.STATE, checkpoint_every=3,
                               record={"phi": {}, "V": {"every": 5}}) as exp:
    sim = toy.ToySim()
    sim = exp.stage("relax", sim, relax)
    sim.phi[5, 5] += 1.0                           # a "vacancy": edit between stages
    sim = exp.stage("anneal", sim, anneal, varying=("D",))
    sim = exp.stage("minimize", sim, minimize, evolution="minimization", method="damped mean",
                    record={"phi": {}})
    yy, xx = np.mgrid[0:32, 0:36]
    sim.Pot.V[...] = 0.2 * np.exp(-((xx - 9) ** 2 + (yy - 16) ** 2) / 8.0)   # switch on V
    sim.Model.noise_amp = np.float64(0.05)                                    # and noise
    sim = exp.stage("noisy climb", sim, noisy_climb,
                    record={"phi": {}, "V": {"every": 3},
                            "noise": {"dtype": np.float64, "every": 2},
                            "phi_coarse": phi_coarse})
print("DONE", flush=True)
