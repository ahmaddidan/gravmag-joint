"""TDD tests for depth weighting, vectorized operators, cross-gradient GN diagonal, Morozov/DGHC, and SA-AdaP-CG."""
import numpy as np

from gravmag_joint.constants import UMBUL_NITI_IGRF
from gravmag_joint.mesh import make_uniform_mesh, make_padded_mesh
from gravmag_joint.forward.gravity import gravity_kernel_2d
from gravmag_joint.forward.magnetic import magnetic_kernel_2d
from gravmag_joint.regularization.depth_weighting import (
    geometric_depth_weight,
    sensitivity_depth_weight,
    check_depth_weight_continuity,
)
from gravmag_joint.regularization.operators import build_gradient_operators, build_forward_diff_operators, build_tikhonov_matrix
from gravmag_joint.regularization.cross_gradient import cross_gradient_value_and_grad, cross_gradient_gn_diag
from gravmag_joint.regularization.selection import (
    morozov_bisection_decoupled,
    select_lambda_noiseless_lcurve,
)
from gravmag_joint.inversion.adaptive import run_self_adaptive_joint_inversion
from gravmag_joint.benchmarks.synthetic_models import (
    build_model_0_single_block,
    build_model_4_noncoincident_safeguard,
)
from gravmag_joint.benchmarks.metrics import noncoincident_leakage_metrics


def test_depth_weighting_continuous_zero_flat_collapse():
    mesh = make_uniform_mesh(0.0, 2000.0, 50, 0.0, 600.0, 24)
    obs_x = np.linspace(100.0, 1900.0, 61)
    obs_z = np.full_like(obs_x, -1.5)

    for w in [geometric_depth_weight(mesh, 1.2), geometric_depth_weight(mesh, 2.2)]:
        diag = check_depth_weight_continuity(w, mesh)
        assert diag["strictly_decreasing_with_depth"]
        assert diag["flat_layer_fraction"] == 0.0

    A_m = magnetic_kernel_2d(mesh, obs_x, obs_z, UMBUL_NITI_IGRF)
    w_sens = sensitivity_depth_weight(A_m, data_weights=0.25, gamma=0.5)  # scalar weight supported
    diag_s = check_depth_weight_continuity(w_sens, mesh)
    assert diag_s["strictly_decreasing_with_depth"]
    assert diag_s["flat_layer_fraction"] == 0.0


def test_vectorized_operators_exact_derivatives_on_nonuniform_mesh():
    mesh = make_padded_mesh(0.0, 600.0, dx_core=50.0, z_top=0.0, z_max=240.0, nz=8, pad_left=2, pad_right=2)
    Dx, Dz = build_gradient_operators(mesh)
    Sx, Sz = build_forward_diff_operators(mesh)
    X, Z = mesh.cell_centers_grid()
    f = 3.5 * X.ravel() - 2.2 * Z.ravel() + 7.0
    assert np.max(np.abs(Dx @ f - 3.5)) < 1e-12
    assert np.max(np.abs(Dz @ f - (-2.2))) < 1e-12

    # Checkerboard mode must have nonzero energy under forward-difference smoothness R
    cb = ((-1.0) ** (np.arange(mesh.nz)[:, None] + np.arange(mesh.nx)[None, :])).ravel()
    R = build_tikhonov_matrix(mesh, np.ones(mesh.n_cells), alpha_s=0.0, alpha_x=1.0, alpha_z=1.0)
    assert float(cb @ (R @ cb)) > 0.5
    assert Sx.shape[1] == mesh.n_cells and Sz.shape[1] == mesh.n_cells


def test_cross_gradient_exact_adjoint_and_exact_gn_diagonal():
    rng = np.random.default_rng(42)
    mesh = make_padded_mesh(0.0, 400.0, dx_core=50.0, z_top=0.0, z_max=200.0, nz=6, pad_left=1, pad_right=1)
    Dx, Dz = build_gradient_operators(mesh)
    mg = rng.normal(0.0, 0.25, mesh.n_cells)
    mm = rng.normal(0.0, 0.02, mesh.n_cells)
    eps_g, eps_m = 2e-4, 2e-5

    # Exact vanishing for linear petrophysical relation
    phi_lin, _, _, _ = cross_gradient_value_and_grad(mg, -0.07 * mg + 0.01, Dx, Dz, eps_g, eps_m, normalized=True)
    assert phi_lin < 1e-26

    # Central FD check for analytical adjoint gradient
    h = 1e-7
    for norm_flag in [True, False]:
        _, gg, gm, _ = cross_gradient_value_and_grad(mg, mm, Dx, Dz, eps_g, eps_m, normalized=norm_flag)
        fd_g = np.zeros_like(mg)
        fd_m = np.zeros_like(mm)
        for j in range(mesh.n_cells):
            e = np.zeros(mesh.n_cells)
            e[j] = h
            fp, *_ = cross_gradient_value_and_grad(mg + e, mm, Dx, Dz, eps_g, eps_m, normalized=norm_flag)
            fm, *_ = cross_gradient_value_and_grad(mg - e, mm, Dx, Dz, eps_g, eps_m, normalized=norm_flag)
            fd_g[j] = (fp - fm) / (2.0 * h)
            fp, *_ = cross_gradient_value_and_grad(mg, mm + e, Dx, Dz, eps_g, eps_m, normalized=norm_flag)
            fm, *_ = cross_gradient_value_and_grad(mg, mm - e, Dx, Dz, eps_g, eps_m, normalized=norm_flag)
            fd_m[j] = (fp - fm) / (2.0 * h)
        assert np.linalg.norm(gg - fd_g) / np.linalg.norm(fd_g) < 1e-8
        assert np.linalg.norm(gm - fd_m) / np.linalg.norm(fd_m) < 1e-8

    # Exact O(M) Gauss-Newton diagonal of (1/M) * J_cg^T J_cg vs explicit dense Jacobian!
    h_cg_g, h_cg_m = cross_gradient_gn_diag(mg, mm, Dx, Dz, eps_g, eps_m, normalized=True)
    # Build dense Jacobian J_g = d(tau_hat)/d(mg) and J_m = d(tau_hat)/d(mm) via central FD
    M = mesh.n_cells
    J_g = np.zeros((M, M))
    J_m = np.zeros((M, M))
    for j in range(M):
        e = np.zeros(M)
        e[j] = h
        _, _, _, tp = cross_gradient_value_and_grad(mg + e, mm, Dx, Dz, eps_g, eps_m, normalized=True)
        _, _, _, tm = cross_gradient_value_and_grad(mg - e, mm, Dx, Dz, eps_g, eps_m, normalized=True)
        J_g[:, j] = (tp - tm) / (2.0 * h)
        _, _, _, tp = cross_gradient_value_and_grad(mg, mm + e, Dx, Dz, eps_g, eps_m, normalized=True)
        _, _, _, tm = cross_gradient_value_and_grad(mg, mm - e, Dx, Dz, eps_g, eps_m, normalized=True)
        J_m[:, j] = (tp - tm) / (2.0 * h)
    ref_g = np.sum(J_g * J_g, axis=0) / float(M)
    ref_m = np.sum(J_m * J_m, axis=0) / float(M)
    assert np.linalg.norm(h_cg_g - ref_g) / np.linalg.norm(ref_g) < 1e-7
    assert np.linalg.norm(h_cg_m - ref_m) / np.linalg.norm(ref_m) < 1e-7


def test_decoupled_morozov_and_noiseless_lcurve():
    rng = np.random.default_rng(7)
    case = build_model_0_single_block()
    A_g = gravity_kernel_2d(case.mesh, case.obs_x, case.obs_z)
    A_m = magnetic_kernel_2d(case.mesh, case.obs_x, case.obs_z, UMBUL_NITI_IGRF)
    dg_c, dm_c = A_g @ case.rho_true, A_m @ case.chi_true
    sig_g = 0.02 * float(np.ptp(dg_c))
    sig_m = 0.02 * float(np.ptp(dm_c))
    d_g = dg_c + rng.normal(0.0, sig_g, len(dg_c))
    d_m = dm_c + rng.normal(0.0, sig_m, len(dm_c))
    w_zg = sensitivity_depth_weight(A_g, 1.0 / sig_g, gamma=0.5)
    w_zm = sensitivity_depth_weight(A_m, 1.0 / sig_m, gamma=0.5)

    base = dict(mesh=case.mesh, A_g=A_g, d_g=d_g, sigma_g=sig_g, A_m=A_m, d_m=d_m, sigma_m=sig_m, w_zg=w_zg, w_zm=w_zm)
    mor = morozov_bisection_decoupled(base, target_chi2=1.0, rel_tol=0.01)
    assert mor.flag_g == "ok" and mor.flag_m == "ok"
    assert abs(mor.chi2_g - 1.0) < 0.015
    assert abs(mor.chi2_m - 1.0) < 0.015

    # Noiseless L-curve fallback must select finite positive lambdas achieving tight data fit on clean data
    base_clean = dict(
        mesh=case.mesh, A_g=A_g, d_g=dg_c, sigma_g=0.01 * float(np.ptp(dg_c)),
        A_m=A_m, d_m=dm_c, sigma_m=0.01 * float(np.ptp(dm_c)), w_zg=w_zg, w_zm=w_zm,
    )
    lc = select_lambda_noiseless_lcurve(base_clean)
    assert lc.lambda_g > 0.0 and lc.lambda_m > 0.0
    assert lc.chi2_g < 0.5 and lc.chi2_m < 0.5


def test_sa_adap_cg_end_to_end_and_model4_zero_ghost_leakage():
    """End-to-end self-adaptive SA-AdaP-CG requires zero manual lambdas/lrs and avoids ghost leakage on Model 4."""
    rng = np.random.default_rng(42)
    case = build_model_4_noncoincident_safeguard()
    A_g = gravity_kernel_2d(case.mesh, case.obs_x, case.obs_z)
    A_m = magnetic_kernel_2d(case.mesh, case.obs_x, case.obs_z, UMBUL_NITI_IGRF)
    dg_c, dm_c = A_g @ case.rho_true, A_m @ case.chi_true
    sig_g = 0.02 * float(np.ptp(dg_c))
    sig_m = 0.02 * float(np.ptp(dm_c))
    d_g = dg_c + rng.normal(0.0, sig_g, len(dg_c))
    d_m = dm_c + rng.normal(0.0, sig_m, len(dm_c))

    sa_res = run_self_adaptive_joint_inversion(
        mesh=case.mesh, A_g=A_g, d_g=d_g, sigma_g=sig_g,
        A_m=A_m, d_m=d_m, sigma_m=sig_m, chi2_tol=1.10, device="cpu",
    )
    assert sa_res.lambda_g > 0.0 and sa_res.lambda_m > 0.0 and sa_res.lambda_cg > 0.0
    assert sa_res.joint_result.final_metrics["chi2_g"] <= 1.105
    assert sa_res.joint_result.final_metrics["chi2_m"] <= 1.105
    assert sa_res.joint_result.final_metrics["tau_hat_rms"] < sa_res.uncoupled_result.final_metrics["tau_hat_rms"]

    # Ghost-artifact leakage check: joint must not create false strong anomalies in non-coincident bodies
    leak_unc = noncoincident_leakage_metrics(
        sa_res.uncoupled_result.m_g, sa_res.uncoupled_result.m_m, case.rho_true, case.chi_true
    )
    leak_jnt = noncoincident_leakage_metrics(
        sa_res.joint_result.m_g, sa_res.joint_result.m_m, case.rho_true, case.chi_true
    )
    assert leak_jnt["chi_in_grav_only_ratio"] < 0.35
    assert leak_jnt["rho_in_mag_only_ratio"] < 0.25
    assert leak_jnt["chi_in_grav_only_ratio"] <= leak_unc["chi_in_grav_only_ratio"] + 0.05
    assert leak_jnt["rho_in_mag_only_ratio"] <= leak_unc["rho_in_mag_only_ratio"] + 0.05
