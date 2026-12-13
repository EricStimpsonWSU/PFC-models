"""Three-stage toy experiment, run as a separate process by the kill and
preemption tests:  python driver.py ROOT [SLEEP_PER_FRAME] [--forbid-body]"""
import sys
import time

import numpy as np

from experiment_helpers import toy_sim as toy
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


with Experiment.create_or_open(root, "toy", {"Nx": 36, "Ny": 32, "seed": 0},
                               state=toy.STATE, checkpoint_every=3) as exp:
    sim = toy.ToySim()
    sim = exp.stage("relax", sim, relax)
    sim.phi[5, 5] += 1.0                           # a "vacancy": edit between stages
    sim = exp.stage("anneal", sim, anneal, varying=("D",))
    sim = exp.stage("minimize", sim, minimize, evolution="minimization", method="damped mean")
print("DONE", flush=True)
