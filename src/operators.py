"""Depth-weighting functions, sparse 2D gradient operators, and cross-gradient coupling.

References:
    - Li, Y., & Oldenburg, D. W. (1996, 1998). Geophysics 61(2) & 63(1).
    - Portniaguine, O., & Zhdanov, M. S. (2002). Geophysics 67(5), 1532-1541.
    - Gallardo, L. A., & Meju, M. A. (2003, 2004). GRL 30(13) & JGR 109.
    - Fregoso, E., & Gallardo, L. A. (2009). Geophysics 74(4), L31-L42.
    - Gross, L. (2019). Weighted cross-gradient function. GJI 217(3), 2035-2046.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.sparse as sp

from .forward import Grid2D


def depth_weight_powerlaw(
    grid: Grid2D,
    beta: float,
    z0: float = 50.0,
) -> np.ndarray:
    """Li & Oldenburg (1996, 1998) depth-weighting vector w(z) = (z + z0)^(-beta/2).

    Normalized so max(w) = 1.0. Note that for 2D potential-field kernels:
      - 2D gravity column L2-norm decays as ~z^(-0.55) -> beta_g ~ 1.1 to 2.0
      - 2D magnetic column L2-norm decays as ~z^(-1.6) -> beta_m ~ 2.6 to 3.2
    """
    z = np.repeat(grid.z_centers, grid.nx)
    w = (z + z0) ** (-0.5 * beta)
    return w / np.max(w)


def depth_weight_sensitivity(
    kernel: np.ndarray,
    power: float = 0.5,
    floor_ratio: float = 1.0e-3,
) -> np.ndarray:
    """Integrated sensitivity depth weighting (Portniaguine & Zhdanov, 2002).

    w_j = (||A[:, j]||_2)^(2*power). With power=0.5, w_j = ||A[:, j]||_2,
    which automatically equalizes shallow & deep column norms for BOTH 2D
    gravity and 2D magnetic kernels at arbitrary inclination and topography.
    """
    col_norms = np.linalg.norm(kernel, axis=0)
    col_norms = np.maximum(col_norms, floor_ratio * np.max(col_norms))
    w = col_norms ** (2.0 * power)
    return w / np.max(w)


def gradient_operators_2d(
    grid: Grid2D,
    physical_spacing: bool = False,
) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """Sparse 2D central finite-difference operators (Dx, Dz) matching numpy.gradient.

    Uses second-order central differences in the interior and first-order
    one-sided differences on boundaries. When physical_spacing=False (default),
    derivatives are scaled by cell index (unit grid) to keep cross-gradient
    magnitudes well-conditioned; if dx != dz, divides by dx/min(dx,dz).
    """
    def _d1(n: int, step: float) -> sp.csr_matrix:
        mat = np.gradient(np.eye(n, dtype=float), step, axis=0)
        return sp.csr_matrix(mat)

    if physical_spacing:
        hx, hz = grid.dx, grid.dz
    else:
        h_ref = min(grid.dx, grid.dz)
        hx, hz = grid.dx / h_ref, grid.dz / h_ref

    dx_op = sp.kron(sp.eye(grid.nz, format="csr"), _d1(grid.nx, hx), format="csr")
    dz_op = sp.kron(_d1(grid.nz, hz), sp.eye(grid.nx, format="csr"), format="csr")
    return dx_op, dz_op


def forward_diff_operators_2d(grid: Grid2D) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """First-order forward difference operators for Tikhonov smoothness regularization."""
    h_ref = min(grid.dx, grid.dz)
    hx, hz = grid.dx / h_ref, grid.dz / h_ref

    ex = np.ones(grid.nx)
    dx_1d = sp.spdiags([-ex, ex], [0, 1], grid.nx - 1, grid.nx, format="csr") / hx
    ez = np.ones(grid.nz)
    dz_1d = sp.spdiags([-ez, ez], [0, 1], grid.nz - 1, grid.nz, format="csr") / hz

    rx = sp.kron(sp.eye(grid.nz, format="csr"), dx_1d, format="csr")
    rz = sp.kron(dz_1d, sp.eye(grid.nx, format="csr"), format="csr")
    return rx, rz


def cross_gradient_2d(
    m1: np.ndarray,
    m2: np.ndarray,
    dx_op: sp.csr_matrix,
    dz_op: sp.csr_matrix,
) -> np.ndarray:
    """Compute scalar 2D cross-gradient t = (Dx m1)*(Dz m2) - (Dz m1)*(Dx m2)."""
    return (dx_op @ m1) * (dz_op @ m2) - (dz_op @ m1) * (dx_op @ m2)


def cross_gradient_value_and_grad(
    m1: np.ndarray,
    m2: np.ndarray,
    dx_op: sp.csr_matrix,
    dz_op: sp.csr_matrix,
    normalized: bool = False,
    eps_norm: float = 1.0e-2,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute cross-gradient penalty Phi_cg = 0.5 * ||t_w||_2^2 and exact gradients.

    When normalized=False (classic Gallardo & Meju 2003):
        t_w = t = (Dx m1)*(Dz m2) - (Dz m1)*(Dx m2)
        dPhi/dm1 = Dx^T (t * Dz m2) - Dz^T (t * Dx m2)
        dPhi/dm2 = Dz^T (t * Dx m1) - Dx^T (t * Dz m1)

    When normalized=True (sin(theta)-like weighted cross-gradient inspired by Gross 2019):
        s_i = sqrt((|grad m1_i|^2 + eps^2) * (|grad m2_i|^2 + eps^2))
        t_w = t / s
        Gradients include exact quotient-rule derivatives w.r.t. m1 and m2.

    Returns:
        (phi_cg, grad_m1, grad_m2, t_raw)
    """
    g1x = dx_op @ m1
    g1z = dz_op @ m1
    g2x = dx_op @ m2
    g2z = dz_op @ m2
    t = g1x * g2z - g1z * g2x

    if not normalized:
        phi = 0.5 * float(np.dot(t, t))
        grad_m1 = dx_op.T @ (t * g2z) - dz_op.T @ (t * g2x)
        grad_m2 = dz_op.T @ (t * g1x) - dx_op.T @ (t * g1z)
        return phi, grad_m1, grad_m2, t

    n1_sq = g1x * g1x + g1z * g1z + eps_norm * eps_norm
    n2_sq = g2x * g2x + g2z * g2z + eps_norm * eps_norm
    denom = n1_sq * n2_sq  # s^2
    # Phi = 0.5 * sum(t^2 / (n1_sq * n2_sq))
    phi = 0.5 * float(np.sum((t * t) / denom))

    w_t = t / denom
    c1 = (t * t) / (denom * n1_sq)
    c2 = (t * t) / (denom * n2_sq)

    d_g1x = w_t * g2z - c1 * g1x
    d_g1z = -w_t * g2x - c1 * g1z
    d_g2x = -w_t * g1z - c2 * g2x
    d_g2z = w_t * g1x - c2 * g2z

    grad_m1 = dx_op.T @ d_g1x + dz_op.T @ d_g1z
    grad_m2 = dx_op.T @ d_g2x + dz_op.T @ d_g2z
    return phi, grad_m1, grad_m2, t
