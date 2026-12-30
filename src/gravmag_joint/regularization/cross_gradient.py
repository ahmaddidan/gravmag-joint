"""
Locally Normalized 2D Cross-Gradient Structural Coupling (Gallardo & Meju, 2003, 2004;
stabilized sine-angle normalization) with:
  1. Exact analytical objective Phi_CG and adjoint gradients wrt (m_g, m_m).
  2. Exact O(M) Gauss-Newton diagonal of (1/M) * J_CG^T J_CG for curvature-aware preconditioning.
  3. Exact matrix-free Gauss-Newton Hessian-vector product J_CG^T (J_CG v) for spectral calibration.

Definition:
    tau_i     = g_x,i * m_z,i - g_z,i * m_x,i
    s_g,i     = sqrt(g_x,i^2 + g_z,i^2 + eps_g^2)
    s_m,i     = sqrt(m_x,i^2 + m_z,i^2 + eps_m^2)
    tau_hat_i = tau_i / (s_g,i * s_m,i)   approx sin(theta_i) in [-1, 1]
    Phi_CG    = 0.5 / M * sum_i tau_hat_i^2
"""
import numpy as np
import scipy.sparse as sp


def _cg_partials(
    m_g: np.ndarray,
    m_m: np.ndarray,
    Dx: sp.csr_matrix,
    Dz: sp.csr_matrix,
    eps_g: float,
    eps_m: float,
    normalized: bool = True,
):
    """Compute tau_hat and exact elementwise partials d(tau_hat)/d(gx, gz, mx, mz)."""
    gx = Dx @ m_g
    gz = Dz @ m_g
    mx = Dx @ m_m
    mz = Dz @ m_m
    tau = gx * mz - gz * mx

    if normalized:
        sg2 = gx * gx + gz * gz + eps_g * eps_g
        sm2 = mx * mx + mz * mz + eps_m * eps_m
        inv_sg_sm = 1.0 / np.sqrt(sg2 * sm2)
        tau_hat = tau * inv_sg_sm
        d_gx = mz * inv_sg_sm - (tau_hat / sg2) * gx
        d_gz = -mx * inv_sg_sm - (tau_hat / sg2) * gz
        d_mx = -gz * inv_sg_sm - (tau_hat / sm2) * mx
        d_mz = gx * inv_sg_sm - (tau_hat / sm2) * mz
    else:
        inv_denom = 1.0 / (eps_g * eps_m)
        tau_hat = tau * inv_denom
        d_gx = mz * inv_denom
        d_gz = -mx * inv_denom
        d_mx = -gz * inv_denom
        d_mz = gx * inv_denom

    return tau_hat, d_gx, d_gz, d_mx, d_mz


def cross_gradient_value_and_grad(
    m_g: np.ndarray,
    m_m: np.ndarray,
    Dx: sp.csr_matrix,
    Dz: sp.csr_matrix,
    eps_g: float,
    eps_m: float,
    normalized: bool = True,
):
    """
    Evaluate Phi_CG and exact analytical adjoint gradients (grad_g, grad_m) plus tau_hat.
    """
    M = float(len(m_g))
    tau_hat, d_gx, d_gz, d_mx, d_mz = _cg_partials(m_g, m_m, Dx, Dz, eps_g, eps_m, normalized=normalized)
    phi_cg = 0.5 * float(np.dot(tau_hat, tau_hat)) / M
    c = tau_hat / M
    grad_g = Dx.T @ (c * d_gx) + Dz.T @ (c * d_gz)
    grad_m = Dx.T @ (c * d_mx) + Dz.T @ (c * d_mz)
    return phi_cg, grad_g, grad_m, tau_hat


def cross_gradient_gn_diag(
    m_g: np.ndarray,
    m_m: np.ndarray,
    Dx: sp.csr_matrix,
    Dz: sp.csr_matrix,
    eps_g: float,
    eps_m: float,
    normalized: bool = True,
    Dx_sq_T: sp.csr_matrix = None,
    Dz_sq_T: sp.csr_matrix = None,
    Dxz_T: sp.csr_matrix = None,
):
    """
    Exact O(M) diagonal of the Gauss-Newton cross-gradient Hessian:
        h_CG,g = diag( (1/M) * J_g^T J_g ),   h_CG,m = diag( (1/M) * J_m^T J_m )
    where J_g = diag(d_gx) Dx + diag(d_gz) Dz.

    Because (J_g)_{ij} = d_gx[i] Dx[i,j] + d_gz[i] Dz[i,j], the exact column sum of squares is:
        sum_i (J_g)_{ij}^2 = (Dx^2)^T (d_gx^2) + (Dz^2)^T (d_gz^2) + 2 (Dx * Dz)^T (d_gx * d_gz)
    including the Hadamard cross-term Dx * Dz (nonzero at boundary cells where both Dx and Dz
    share the diagonal entry!).
    """
    M = float(len(m_g))
    _, d_gx, d_gz, d_mx, d_mz = _cg_partials(m_g, m_m, Dx, Dz, eps_g, eps_m, normalized=normalized)

    if Dx_sq_T is None:
        Dx_sq_T = Dx.multiply(Dx).T.tocsr()
    if Dz_sq_T is None:
        Dz_sq_T = Dz.multiply(Dz).T.tocsr()
    if Dxz_T is None:
        Dxz_T = Dx.multiply(Dz).T.tocsr()

    h_g = (Dx_sq_T @ (d_gx * d_gx) + Dz_sq_T @ (d_gz * d_gz) + 2.0 * (Dxz_T @ (d_gx * d_gz))) / M
    h_m = (Dx_sq_T @ (d_mx * d_mx) + Dz_sq_T @ (d_mz * d_mz) + 2.0 * (Dxz_T @ (d_mx * d_mz))) / M
    return np.maximum(h_g, 0.0), np.maximum(h_m, 0.0)


def cross_gradient_gn_matvec(
    v_g: np.ndarray,
    v_m: np.ndarray,
    d_gx: np.ndarray,
    d_gz: np.ndarray,
    d_mx: np.ndarray,
    d_mz: np.ndarray,
    Dx: sp.csr_matrix,
    Dz: sp.csr_matrix,
):
    """Exact matrix-free Gauss-Newton product (1/M) * J_CG^T (J_CG [v_g; v_m])."""
    M = float(len(v_g))
    jv = d_gx * (Dx @ v_g) + d_gz * (Dz @ v_g) + d_mx * (Dx @ v_m) + d_mz * (Dz @ v_m)
    w = jv / M
    out_g = Dx.T @ (w * d_gx) + Dz.T @ (w * d_gz)
    out_m = Dx.T @ (w * d_mx) + Dz.T @ (w * d_mz)
    return out_g, out_m
