"""A deterministic stand-in model for the experiment-layer tests.

Same shape as a catalogue simulation (state reached through attribute paths,
State.t, Model, Geometry), explicit and NumPy-only, so a resumed run can be
compared with an uninterrupted one bit for bit. Two state fields (phi and an
external potential V), seeded thermal noise, and an 'available' noise array.
"""
import numpy as np

STATE = {
    "fields": {"phi": "phi", "V": "Pot.V"},
    "available": {"noise": "State.noise", "phi_local": "local_phi()"},
    "time": "State.t", "params": "Model", "geometry": "Geometry",
    "rng": "State.rng",
}


class _Bag:
    pass


class ToySim:
    def __init__(self, Nx=36, Ny=32, dt=0.05, D=1.0, seed=0):
        self.Model = _Bag()
        self.Model.dt = np.float64(dt)
        self.Model.D = np.float64(D)
        self.Model.noise_amp = np.float64(0.0)
        self.Model.label = "toy"
        self.Model.meanDensity = None
        self.Model.kvec = np.array([1.0, 2.0])
        self.Geometry = _Bag()
        self.Geometry.Nx, self.Geometry.Ny = Nx, Ny
        self.Geometry.dx = self.Geometry.dy = 0.5
        self.Geometry.Lx, self.Geometry.Ly = Nx * 0.5, Ny * 0.5
        self.State = _Bag()
        self.State.t = np.float64(0.0)
        self.State.rng = np.random.default_rng(seed + 1000)
        self.State.noise = np.zeros((Ny, Nx))
        self.Pot = _Bag()
        self.Pot.V = np.zeros((Ny, Nx))
        self.phi = np.random.default_rng(seed).standard_normal((Ny, Nx))

    def TimeStep(self):
        p = self.phi
        if self.Model.noise_amp:
            self.State.noise[...] = self.Model.noise_amp * self.State.rng.standard_normal(p.shape)
        lap = np.roll(p, 1, 0) + np.roll(p, -1, 0) + np.roll(p, 1, 1) + np.roll(p, -1, 1) - 4 * p
        p[...] = (p + self.Model.dt * self.Model.D * (lap - p ** 3 + p - self.Pot.V)
                  + np.sqrt(self.Model.dt) * self.State.noise)
        self.State.t += self.Model.dt

    def local_phi(self):
        p = self.phi
        return (p + np.roll(p, 1, 0) + np.roll(p, -1, 0) + np.roll(p, 1, 1) + np.roll(p, -1, 1)) / 5


def rebuild(params, fields):
    return ToySim(dt=float(params["dt"]), D=float(params["D"]))
