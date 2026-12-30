"""
Vectorized 2D finite-difference gradient operators (Dx, Dz), checkerboard-free
forward-difference smoothness operators (Sx, Sz), and depth-weighted Tikhonov
regularization matrices on uniform or geometrically padded meshes.
"""
import numpy as np
import scipy.sparse as sp

from ..mesh import Mesh2D


def _diff1d_centered(coords: np.ndarray) -> sp.csr_matrix:
    """Vectorized 1D physical first-derivative matrix (1/m): centered interior, one-sided edges."""
    n = len(coords)
    if n <= 1:
        return sp.csr_matrix((n, n), dtype=np.float64)

    rows = [0, 0, n - 1, n - 1]
    cols = [0, 1, n - 2, n - 1]
    h0 = coords[1] - coords[0]
    hn = coords[-1] - coords[-2]
    vals = [-1.0 / h0, 1.0 / h0, -1.0 / hn, 1.0 / hn]

    if n > 2:
        idx = np.arange(1, n - 1)
        h_int = coords[2:] - coords[:-2]
        rows = np.concatenate([rows, idx, idx])
        cols = np.concatenate([cols, idx - 1, idx + 1])
        vals = np.concatenate([vals, -1.0 / h_int, 1.0 / h_int])

    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def build_gradient_operators(mesh: Mesh2D):
    """Return sparse physical partial-derivative matrices Dx, Dz of shape (n_cells, n_cells) in 1/m."""
    dx_1d = _diff1d_centered(mesh.x_centers)
    dz_1d = _diff1d_centered(mesh.z_centers)
    Dx = sp.kron(sp.eye(mesh.nz, format="csr"), dx_1d, format="csr")
    Dz = sp.kron(dz_1d, sp.eye(mesh.nx, format="csr"), format="csr")
    return Dx, Dz


def _forward_diff1d(coords: np.ndarray, ref_step: float) -> sp.csr_matrix:
    """Vectorized dimensionless forward-difference matrix of shape (n-1, n)."""
    n = len(coords)
    if n <= 1:
        return sp.csr_matrix((0, n), dtype=np.float64)
    w = ref_step / np.diff(coords)
    rows = np.repeat(np.arange(n - 1), 2)
    cols = np.empty(2 * (n - 1), dtype=np.int64)
    cols[0::2] = np.arange(n - 1)
    cols[1::2] = np.arange(1, n)
    vals = np.empty(2 * (n - 1), dtype=np.float64)
    vals[0::2] = -w
    vals[1::2] = w
    return sp.csr_matrix((vals, (rows, cols)), shape=(n - 1, n), dtype=np.float64)


def build_forward_diff_operators(mesh: Mesh2D):
    """
    Build dimensionless adjacent-cell forward-difference matrices Sx, Sz
    (free of the centered-difference checkerboard null-space).
    """
    sx_1d = _forward_diff1d(mesh.x_centers, mesh.dx_mean)
    sz_1d = _forward_diff1d(mesh.z_centers, mesh.dz_mean)
    Sx = sp.kron(sp.eye(mesh.nz, format="csr"), sx_1d, format="csr")
    Sz = sp.kron(sz_1d, sp.eye(mesh.nx, format="csr"), format="csr")
    return Sx, Sz


def build_tikhonov_matrix(
    mesh: Mesh2D,
    depth_weight: np.ndarray,
    alpha_s: float = 0.05,
    alpha_x: float = 1.0,
    alpha_z: float = 1.0,
    ref_scale: float = 1.0,
) -> sp.csr_matrix:
    """
    Build symmetric positive-definite Tikhonov regularization matrix R such that:
        Phi_m(m) = 0.5 * (m - m_ref)^T R (m - m_ref)
    normalized by (n_cells * ref_scale^2) so lambda_g and lambda_m are dimensionless.
    """
    w = np.asarray(depth_weight, dtype=np.float64)
    Wz = sp.diags(w, format="csr")
    Sx, Sz = build_forward_diff_operators(mesh)

    Wx = Sx @ Wz
    Wz_diff = Sz @ Wz
    R = (
        float(alpha_s) * (Wz.T @ Wz)
        + float(alpha_x) * (Wx.T @ Wx)
        + float(alpha_z) * (Wz_diff.T @ Wz_diff)
    )
    norm_factor = 1.0 / (float(mesh.n_cells) * float(ref_scale) ** 2)
    return (norm_factor * R).tocsr()
