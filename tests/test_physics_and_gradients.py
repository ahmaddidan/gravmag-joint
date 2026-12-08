"""Unit tests verifying forward physics (Blakely/Talwani/Poisson) and exact gradients."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forward import (
    G_CONST,
    Grid2D,
    kernel_gravity_prism,
    kernel_gravity_talwani,
    kernel_magnetic_prism,
)
from src.operators import cross_gradient_value_and_grad, gradient_operators_2d


def test_gravity_prism_matches_talwani() -> None:
    grid = Grid2D(nx=40, nz=12, dx=100.0, dz=100.0)
    x_obs = np.linspace(50.0, 3950.0, 40)
    ag_prism = kernel_gravity_prism(grid, x_obs, z_obs=0.0)
    ag_talw = kernel_gravity_talwani(grid, x_obs, z_obs=0.0)
    max_diff = float(np.max(np.abs(ag_prism - ag_talw)))
    assert max_diff < 1.0e-10, f"Prism vs Talwani mismatch: {max_diff}"
    assert np.all(ag_prism > 0.0), "Gravity kernel for z > z_obs must be strictly positive."
    print(f"[PASS] test_gravity_prism_matches_talwani (max_diff={max_diff:.2e} mGal)")


def test_poisson_relation_arbitrary_inc_azimuth() -> None:
    """Verify Blakely (1995) Poisson relation between gravity and SI magnetic kernels."""
    grid = Grid2D(nx=50, nz=15, dx=100.0, dz=100.0)
    x_obs = np.linspace(200.0, 4800.0, 37)  # irregular vs nx to test decoupling
    rho = np.zeros(grid.shape)
    rho[4:9, 20:30] = 1.0  # g/cm^3 (= 1000 kg/m^3)
    chi = 0.05             # SI
    b0 = 44500.0           # nT (Lampung Selatan)

    eps = 1.0e-2
    dgz_dx = ((kernel_gravity_prism(grid, x_obs + eps, 0.0) - kernel_gravity_prism(grid, x_obs - eps, 0.0)) @ rho.ravel()) * 1.0e-5 / (2.0 * eps)
    dgz_dz = ((kernel_gravity_prism(grid, x_obs, eps) - kernel_gravity_prism(grid, x_obs, -eps)) @ rho.ravel()) * 1.0e-5 / (2.0 * eps)

    for inc_deg, dec_deg, az_deg in [(90.0, 0.0, 0.0), (-29.0, 0.5, 0.0), (-29.0, 0.5, 45.0), (0.0, 0.0, 30.0)]:
        am = kernel_magnetic_prism(grid, x_obs, 0.0, b0_nt=b0, inc_deg=inc_deg, dec_deg=dec_deg, profile_azimuth_deg=az_deg)
        t_prism = am @ (rho.ravel() * chi)

        inc = np.deg2rad(inc_deg)
        az = np.deg2rad(az_deg - dec_deg)
        fx, fz = np.cos(inc) * np.cos(az), np.sin(inc)
        t_poisson = (chi * b0 / (4.0 * np.pi * G_CONST * 1000.0)) * (
            (fz * fz - fx * fx) * dgz_dz + 2.0 * fx * fz * dgz_dx
        )
        rel_err = float(np.linalg.norm(t_prism - t_poisson) / np.linalg.norm(t_poisson))
        assert rel_err < 1.0e-7, f"Poisson failed for I={inc_deg}, A={az_deg}: rel_err={rel_err}"
        print(f"[PASS] Poisson (I={inc_deg:5.1f}°, D={dec_deg:.1f}°, Az={az_deg:4.1f}°) rel_err={rel_err:.2e}")


def test_cross_gradient_analytical_derivative() -> None:
    """Verify both standard and normalized cross-gradient analytical gradients via central FD."""
    rng = np.random.default_rng(123)
    grid = Grid2D(nx=12, nz=8, dx=100.0, dz=100.0)
    dx_op, dz_op = gradient_operators_2d(grid)
    m1 = rng.normal(size=grid.n_cells)
    m2 = rng.normal(size=grid.n_cells)
    d1 = rng.normal(size=grid.n_cells)
    d2 = rng.normal(size=grid.n_cells)
    h = 1.0e-6

    for normalized in (False, True):
        _, g1, g2, _ = cross_gradient_value_and_grad(m1, m2, dx_op, dz_op, normalized=normalized, eps_norm=0.1)
        f_p, *_ = cross_gradient_value_and_grad(m1 + h * d1, m2 + h * d2, dx_op, dz_op, normalized=normalized, eps_norm=0.1)
        f_m, *_ = cross_gradient_value_and_grad(m1 - h * d1, m2 - h * d2, dx_op, dz_op, normalized=normalized, eps_norm=0.1)
        fd_dir = (f_p - f_m) / (2.0 * h)
        an_dir = float(np.dot(g1, d1) + np.dot(g2, d2))
        rel_err = abs(fd_dir - an_dir) / max(abs(an_dir), 1.0e-12)
        assert rel_err < 1.0e-7, f"CG grad mismatch (normalized={normalized}): rel_err={rel_err}"
        print(f"[PASS] Cross-gradient derivative (normalized={normalized}) rel_err={rel_err:.2e}")


if __name__ == "__main__":
    test_gravity_prism_matches_talwani()
    test_poisson_relation_arbitrary_inc_azimuth()
    test_cross_gradient_analytical_derivative()
    print("ALL PHYSICS & GRADIENT TESTS PASSED!")
