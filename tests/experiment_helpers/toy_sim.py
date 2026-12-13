"""A deterministic stand-in model for the experiment-layer tests.

Same shape as a catalogue simulation (fields as attributes, State.t, Model,
Geometry), explicit and NumPy-only, so a resumed run can be compared with an
uninterrupted one bit for bit.
"""
import numpy as np

STATE = {"fields": ["phi"], "time": "State.t", "params": "Model", "geometry": "Geometry"}


class _Bag:
    pass


class ToySim:
    def __init__(self, Nx=36, Ny=32, dt=0.05, D=1.0, seed=0):
        self.Model = _Bag()
        self.Model.dt = np.float64(dt)
        self.Model.D = np.float64(D)
        self.Model.label = "toy"
        self.Model.meanDensity = None
        self.Model.kvec = np.array([1.0, 2.0])
        self.Geometry = _Bag()
        self.Geometry.Nx, self.Geometry.Ny = Nx, Ny
        self.Geometry.dx = self.Geometry.dy = 0.5
        self.Geometry.Lx, self.Geometry.Ly = Nx * 0.5, Ny * 0.5
        self.State = _Bag()
        self.State.t = np.float64(0.0)
        self.phi = np.random.default_rng(seed).standard_normal((Ny, Nx))

    def TimeStep(self):
        p = self.phi
        lap = np.roll(p, 1, 0) + np.roll(p, -1, 0) + np.roll(p, 1, 1) + np.roll(p, -1, 1) - 4 * p
        p[...] = p + self.Model.dt * self.Model.D * (lap - p ** 3 + p)
        self.State.t += self.Model.dt


def rebuild(params, fields):
    return ToySim(dt=float(params["dt"]), D=float(params["D"]))
