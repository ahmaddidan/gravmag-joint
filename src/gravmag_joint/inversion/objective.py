"""
Joint Inversion Objective Function, Cached Operator Sharing, Cross-Gradient-Inclusive
Gauss-Newton Diagonal Preconditioner, and Spectral Lipschitz Calibration.

Total objective:
    Phi(m_g, m_m) = Phi_dg(m_g) + Phi_dm(m_m)
                    + lambda_g * Phi_mg(m_g) + lambda_m * Phi_mm(m_m)
                    + lambda_cg * Phi_CG(m_g, m_m)
where reduced chi-squared at target noise std sigma_i is:
    chi2_g = 2 * Phi_dg ~ 1.0,    chi2_m = 2 * Phi_dm ~ 1.0.
"""
from dataclasses import dataclass, field

import numpy as np

from ..mesh import Mesh2D
from ..regularization.cross_gradient import (
    _cg_partials,
    cross_gradient_gn_diag,
    cross_gradient_gn_matvec,
    cross_gradient_value_and_grad,
)
from ..regularization.operators import build_gradient_operators, build_tikhonov_matrix


@dataclass
class JointInversionProblem:
    mesh: Mesh2D
    A_g: np.ndarray              # (N_g, M)
    d_g: np.ndarray              # (N_g,)
    sigma_g: np.ndarray          # (N_g,) or scalar (mGal)
    A_m: np.ndarray              # (N_m, M)
    d_m: np.ndarray              # (N_m,)
    sigma_m: np.ndarray          # (N_m,) or scalar (nT)
    w_zg: np.ndarray             # (M,) depth/sensitivity weight
    w_zm: np.ndarray             # (M,) depth/sensitivity weight
    lambda_g: float = 1.0
    lambda_m: float = 1.0
    lambda_cg: float = 0.0
    alpha_s: float = 0.05
    alpha_x: float = 1.0
    alpha_z: float = 1.0
    rho_bounds: tuple = (-0.60, 0.60)
    chi_bounds: tuple = (-0.050, 0.080)
    rho_ref_scale: float = None  # defaults to half bound span (dimensionless scaling)
    chi_ref_scale: float = None
    cg_eps_frac: float = 0.05
    cg_normalized: bool = True
    eps_g_override: float = None
    eps_m_override: float = None
    m_g_ref: np.ndarray = None
    m_m_ref: np.ndarray = None
    # Internal cached operators (shared cleanly via with_weights without rebuilding)
    _cached_ops: dict = field(default=None, repr=False)

    def __post_init__(self):
        self.d_g = np.asarray(self.d_g, dtype=np.float64)
        self.d_m = np.asarray(self.d_m, dtype=np.float64)
        self.sigma_g = np.asarray(self.sigma_g, dtype=np.float64)
        self.sigma_m = np.asarray(self.sigma_m, dtype=np.float64)
        if self.sigma_g.ndim == 0:
            self.sigma_g = np.full_like(self.d_g, float(self.sigma_g))
        if self.sigma_m.ndim == 0:
            self.sigma_m = np.full_like(self.d_m, float(self.sigma_m))

        self.n_g = len(self.d_g)
        self.n_m = len(self.d_m)
        self.M = self.mesh.n_cells
        if self.n_g == 0 or self.n_m == 0:
            raise ValueError("Observation arrays d_g and d_m must be non-empty.")
        if self.A_g.shape != (self.n_g, self.M):
            raise ValueError(f"A_g shape {self.A_g.shape} does not match ({self.n_g}, {self.M}).")
        if self.A_m.shape != (self.n_m, self.M):
            raise ValueError(f"A_m shape {self.A_m.shape} does not match ({self.n_m}, {self.M}).")
        if np.any(self.sigma_g <= 0.0) or np.any(self.sigma_m <= 0.0):
            raise ValueError("Observation uncertainties sigma_g and sigma_m must be strictly positive.")
        if self.lambda_g < 0.0 or self.lambda_m < 0.0 or self.lambda_cg < 0.0:
            raise ValueError("Regularization weights lambda_g, lambda_m, lambda_cg must be non-negative.")

        if self.rho_ref_scale is None:
            self.rho_ref_scale = 0.5 * float(self.rho_bounds[1] - self.rho_bounds[0])
        if self.chi_ref_scale is None:
            self.chi_ref_scale = 0.5 * float(self.chi_bounds[1] - self.chi_bounds[0])

        self.m_g_ref = np.zeros(self.M) if self.m_g_ref is None else np.asarray(self.m_g_ref, float)
        self.m_m_ref = np.zeros(self.M) if self.m_m_ref is None else np.asarray(self.m_m_ref, float)

        if self._cached_ops is not None:
            ops = self._cached_ops
            self.inv_sig_g = ops["inv_sig_g"]
            self.inv_sig_m = ops["inv_sig_m"]
            self.Aw_g = ops["Aw_g"]
            self.dw_g = ops["dw_g"]
            self.Aw_m = ops["Aw_m"]
            self.dw_m = ops["dw_m"]
            self.data_diag_g = ops["data_diag_g"]
            self.data_diag_m = ops["data_diag_m"]
            self.Dx = ops["Dx"]
            self.Dz = ops["Dz"]
            self.Dx_sq_T = ops["Dx_sq_T"]
            self.Dz_sq_T = ops["Dz_sq_T"]
            self.Dxz_T = ops["Dxz_T"]
            self.R_g = ops["R_g"]
            self.R_m = ops["R_m"]
            self.R_g_diag = ops["R_g_diag"]
            self.R_m_diag = ops["R_m_diag"]
        else:
            self.inv_sig_g = 1.0 / np.maximum(self.sigma_g, 1e-12)
            self.inv_sig_m = 1.0 / np.maximum(self.sigma_m, 1e-12)
            self.Aw_g = self.inv_sig_g[:, None] * self.A_g
            self.dw_g = self.inv_sig_g * self.d_g
            self.Aw_m = self.inv_sig_m[:, None] * self.A_m
            self.dw_m = self.inv_sig_m * self.d_m
            self.data_diag_g = np.sum(self.Aw_g * self.Aw_g, axis=0) / self.n_g
            self.data_diag_m = np.sum(self.Aw_m * self.Aw_m, axis=0) / self.n_m

            self.Dx, self.Dz = build_gradient_operators(self.mesh)
            self.Dx_sq_T = self.Dx.multiply(self.Dx).T.tocsr()
            self.Dz_sq_T = self.Dz.multiply(self.Dz).T.tocsr()
            self.Dxz_T = self.Dx.multiply(self.Dz).T.tocsr()
            self.R_g = build_tikhonov_matrix(
                self.mesh, self.w_zg, self.alpha_s, self.alpha_x, self.alpha_z, self.rho_ref_scale
            )
            self.R_m = build_tikhonov_matrix(
                self.mesh, self.w_zm, self.alpha_s, self.alpha_x, self.alpha_z, self.chi_ref_scale
            )
            self.R_g_diag = self.R_g.diagonal().copy()
            self.R_m_diag = self.R_m.diagonal().copy()
            self._cached_ops = {
                "inv_sig_g": self.inv_sig_g,
                "inv_sig_m": self.inv_sig_m,
                "Aw_g": self.Aw_g,
                "dw_g": self.dw_g,
                "Aw_m": self.Aw_m,
                "dw_m": self.dw_m,
                "data_diag_g": self.data_diag_g,
                "data_diag_m": self.data_diag_m,
                "Dx": self.Dx,
                "Dz": self.Dz,
                "Dx_sq_T": self.Dx_sq_T,
                "Dz_sq_T": self.Dz_sq_T,
                "Dxz_T": self.Dxz_T,
                "R_g": self.R_g,
                "R_m": self.R_m,
                "R_g_diag": self.R_g_diag,
                "R_m_diag": self.R_m_diag,
            }

        h_char = np.sqrt(self.mesh.dx_mean * self.mesh.dz_mean)
        self.eps_g = (
            float(self.eps_g_override)
            if self.eps_g_override is not None
            else self.cg_eps_frac * (self.rho_ref_scale / h_char)
        )
        self.eps_m = (
            float(self.eps_m_override)
            if self.eps_m_override is not None
            else self.cg_eps_frac * (self.chi_ref_scale / h_char)
        )
        if self.eps_g <= 0.0 or self.eps_m <= 0.0:
            raise ValueError("Cross-gradient stabilizers eps_g and eps_m must be strictly positive.")

        # Quadratic diagonal Jacobi preconditioner D = diag(H_quad)^(-1/2)
        diag_Hg = self.data_diag_g + self.lambda_g * self.R_g_diag
        diag_Hm = self.data_diag_m + self.lambda_m * self.R_m_diag
        self.D_g = 1.0 / np.sqrt(np.maximum(diag_Hg, 1e-12))
        self.D_m = 1.0 / np.sqrt(np.maximum(diag_Hm, 1e-12))
        self.D_all = np.concatenate([self.D_g, self.D_m])

        self.lb = np.concatenate([
            np.full(self.M, self.rho_bounds[0], dtype=np.float64),
            np.full(self.M, self.chi_bounds[0], dtype=np.float64),
        ])
        self.ub = np.concatenate([
            np.full(self.M, self.rho_bounds[1], dtype=np.float64),
            np.full(self.M, self.chi_bounds[1], dtype=np.float64),
        ])
        self.p_lb = self.lb / self.D_all
        self.p_ub = self.ub / self.D_all

    def with_weights(
        self,
        lambda_g: float = None,
        lambda_m: float = None,
        lambda_cg: float = None,
        eps_g: float = None,
        eps_m: float = None,
    ) -> "JointInversionProblem":
        """Create a lightweight clone sharing all precomputed sparse & dense operators."""
        return JointInversionProblem(
            mesh=self.mesh, A_g=self.A_g, d_g=self.d_g, sigma_g=self.sigma_g,
            A_m=self.A_m, d_m=self.d_m, sigma_m=self.sigma_m,
            w_zg=self.w_zg, w_zm=self.w_zm,
            lambda_g=self.lambda_g if lambda_g is None else float(lambda_g),
            lambda_m=self.lambda_m if lambda_m is None else float(lambda_m),
            lambda_cg=self.lambda_cg if lambda_cg is None else float(lambda_cg),
            alpha_s=self.alpha_s, alpha_x=self.alpha_x, alpha_z=self.alpha_z,
            rho_bounds=self.rho_bounds, chi_bounds=self.chi_bounds,
            rho_ref_scale=self.rho_ref_scale, chi_ref_scale=self.chi_ref_scale,
            cg_eps_frac=self.cg_eps_frac, cg_normalized=self.cg_normalized,
            eps_g_override=self.eps_g if eps_g is None else float(eps_g),
            eps_m_override=self.eps_m if eps_m is None else float(eps_m),
            m_g_ref=self.m_g_ref, m_m_ref=self.m_m_ref,
            _cached_ops=self._cached_ops,
        )

    def split(self, x: np.ndarray):
        return x[: self.M], x[self.M :]

    def build_gn_preconditioner(
        self,
        m_all: np.ndarray = None,
        lambda_cg_override: float = None,
        damping_rel: float = 1e-6,
    ) -> np.ndarray:
        """
        Cross-gradient-inclusive diagonal Gauss-Newton preconditioner:
            D_{p,j} = ( h_{data,p,j} + lam_p R_{p,jj} + lam_cg h_{CG,p,j} + damp )^(-1/2)
        """
        lcg = self.lambda_cg if lambda_cg_override is None else float(lambda_cg_override)
        hg = self.data_diag_g + self.lambda_g * self.R_g_diag
        hm = self.data_diag_m + self.lambda_m * self.R_m_diag

        if lcg > 0.0 and m_all is not None:
            mg, mm = self.split(m_all)
            if np.any(mg != 0.0) or np.any(mm != 0.0):
                h_cg_g, h_cg_m = cross_gradient_gn_diag(
                    mg, mm, self.Dx, self.Dz, self.eps_g, self.eps_m,
                    normalized=self.cg_normalized,
                    Dx_sq_T=self.Dx_sq_T, Dz_sq_T=self.Dz_sq_T, Dxz_T=self.Dxz_T,
                )
                hg = hg + lcg * h_cg_g
                hm = hm + lcg * h_cg_m

        floor_g = max(damping_rel * float(np.median(hg)), 1e-12)
        floor_m = max(damping_rel * float(np.median(hm)), 1e-12)
        return np.concatenate([1.0 / np.sqrt(hg + floor_g), 1.0 / np.sqrt(hm + floor_m)])

    def estimate_preconditioned_lipschitz(
        self,
        D_all: np.ndarray,
        m_all: np.ndarray = None,
        lambda_cg_override: float = None,
        n_power: int = 12,
    ) -> float:
        """
        Matrix-free power iteration estimating L_H = lambda_max(D * H_GN * D) in < 1 ms.
        Used by GN-FISTA to compute the exact inner proximal step bound 1 / L_H.
        """
        lcg = self.lambda_cg if lambda_cg_override is None else float(lambda_cg_override)
        has_cg = lcg > 0.0 and m_all is not None and (np.any(m_all != 0.0))
        if has_cg:
            mg0, mm0 = self.split(m_all)
            _, d_gx, d_gz, d_mx, d_mz = _cg_partials(
                mg0, mm0, self.Dx, self.Dz, self.eps_g, self.eps_m, normalized=self.cg_normalized
            )

        rng = np.random.default_rng(0)
        v = rng.normal(0.0, 1.0, 2 * self.M)
        v /= np.linalg.norm(v)
        lam_max = 1.0

        for _ in range(n_power):
            u = D_all * v
            ug, um = self.split(u)
            hg = (self.Aw_g.T @ (self.Aw_g @ ug)) / self.n_g + self.lambda_g * (self.R_g @ ug)
            hm = (self.Aw_m.T @ (self.Aw_m @ um)) / self.n_m + self.lambda_m * (self.R_m @ um)
            if has_cg:
                cg_g, cg_m = cross_gradient_gn_matvec(ug, um, d_gx, d_gz, d_mx, d_mz, self.Dx, self.Dz)
                hg = hg + lcg * cg_g
                hm = hm + lcg * cg_m
            w = D_all * np.concatenate([hg, hm])
            nrm = float(np.linalg.norm(w))
            if nrm <= 1e-15:
                break
            lam_max = nrm
            v = w / nrm

        return max(lam_max, 1.0)

    def objective_and_grad_single(self, modality: str, m_vec: np.ndarray):
        """Fast single-modality objective & gradient (used by decoupled Morozov & L-curve)."""
        if modality == "g":
            r = self.Aw_g @ m_vec - self.dw_g
            phi_d = 0.5 * float(np.dot(r, r)) / self.n_g
            dm = m_vec - self.m_g_ref
            Rm = self.R_g @ dm
            phi_m = 0.5 * float(np.dot(dm, Rm))
            grad = (self.Aw_g.T @ r) / self.n_g + self.lambda_g * Rm
            return phi_d + self.lambda_g * phi_m, grad, 2.0 * phi_d, phi_m
        elif modality == "m":
            r = self.Aw_m @ m_vec - self.dw_m
            phi_d = 0.5 * float(np.dot(r, r)) / self.n_m
            dm = m_vec - self.m_m_ref
            Rm = self.R_m @ dm
            phi_m = 0.5 * float(np.dot(dm, Rm))
            grad = (self.Aw_m.T @ r) / self.n_m + self.lambda_m * Rm
            return phi_d + self.lambda_m * phi_m, grad, 2.0 * phi_d, phi_m
        raise ValueError(f"Unknown modality: {modality}")

    def objective_and_grad(
        self,
        m_all: np.ndarray,
        lambda_cg_override: float = None,
        return_breakdown: bool = False,
    ):
        """Evaluate total objective Phi and exact gradient wrt physical parameters m_all."""
        m_g, m_m = self.split(m_all)
        lcg = self.lambda_cg if lambda_cg_override is None else float(lambda_cg_override)

        rg = self.Aw_g @ m_g - self.dw_g
        rm = self.Aw_m @ m_m - self.dw_m
        phi_dg = 0.5 * float(np.dot(rg, rg)) / self.n_g
        phi_dm = 0.5 * float(np.dot(rm, rm)) / self.n_m
        grad_g = (self.Aw_g.T @ rg) / self.n_g
        grad_m = (self.Aw_m.T @ rm) / self.n_m

        dmg = m_g - self.m_g_ref
        dmm = m_m - self.m_m_ref
        Rg_dmg = self.R_g @ dmg
        Rm_dmm = self.R_m @ dmm
        phi_mg = 0.5 * float(np.dot(dmg, Rg_dmg))
        phi_mm = 0.5 * float(np.dot(dmm, Rm_dmm))
        grad_g = grad_g + self.lambda_g * Rg_dmg
        grad_m = grad_m + self.lambda_m * Rm_dmm

        if lcg > 0.0:
            phi_cg, cg_gg, cg_gm, tau_hat = cross_gradient_value_and_grad(
                m_g, m_m, self.Dx, self.Dz, self.eps_g, self.eps_m, normalized=self.cg_normalized
            )
            grad_g = grad_g + lcg * cg_gg
            grad_m = grad_m + lcg * cg_gm
        else:
            phi_cg = 0.0
            tau_hat = None

        phi_total = phi_dg + phi_dm + self.lambda_g * phi_mg + self.lambda_m * phi_mm + lcg * phi_cg
        grad_all = np.concatenate([grad_g, grad_m])

        if return_breakdown:
            res_g_phys = rg / self.inv_sig_g
            res_m_phys = rm / self.inv_sig_m
            tau_rms = 0.0 if tau_hat is None else float(np.sqrt(np.mean(tau_hat * tau_hat)))
            info = {
                "phi_total": phi_total,
                "phi_dg": phi_dg,
                "phi_dm": phi_dm,
                "chi2_g": 2.0 * phi_dg,
                "chi2_m": 2.0 * phi_dm,
                "phi_mg": phi_mg,
                "phi_mm": phi_mm,
                "phi_cg": phi_cg,
                "rms_g_mGal": float(np.sqrt(np.mean(res_g_phys * res_g_phys))),
                "rms_m_nT": float(np.sqrt(np.mean(res_m_phys * res_m_phys))),
                "tau_hat_rms": tau_rms,
            }
            return phi_total, grad_all, info
        return phi_total, grad_all
