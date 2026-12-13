"""Gaussian coarse-graining of a periodic field (a recordable derived array).

    exp.stage("climb", sim, body,
              record={"phi": {}, "phi_coarse": lambda s: coarsen(s.phi, a / 2, s.Geometry)})

Works on NumPy or CuPy arrays and returns the same kind.
"""
from __future__ import annotations

import numpy as np


def coarsen(field, sigma: float, geometry=None, *, dx: float | None = None,
            dy: float | None = None):
    """Convolve a 2D periodic field with a unit-mass Gaussian of width sigma.

    Grid spacing from `geometry` (dx, dy attributes) or from dx/dy.
    """
    xp = np
    if hasattr(field, "get") and not isinstance(field, np.ndarray):
        import cupy as xp  # noqa: N813
    if geometry is not None:
        dx, dy = float(geometry.dx), float(geometry.dy)
    if dx is None:
        raise ValueError("give geometry or dx")
    dy = dx if dy is None else dy
    Ny, Nx = field.shape
    kx = 2 * np.pi * np.fft.rfftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    kernel = np.exp(-0.5 * sigma ** 2 * (kx[None, :] ** 2 + ky[:, None] ** 2))
    kernel = xp.asarray(kernel)
    return xp.fft.irfft2(xp.fft.rfft2(field) * kernel, s=field.shape)
