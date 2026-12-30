"""TDD tests for JointInversionProblem, AdaP-ADAM, 1-LR/Dual-LR ADAM, L-BFGS-B, GN-FISTA, and zero-sync batched PyTorch."""
import numpy as np
import pytest

from gravmag_joint.constants import UMBUL_NITI_IGRF
from gravmag_joint.mesh import make_uniform_mesh
from gravmag_joint.forward.gravity import gravity_kernel_2d
from gravmag_joint.forward.magnetic import magnetic_kernel_2d
from gravmag_joint.regularization.depth_weighting import sensitivity_depth_weight
from gravmag_joint.inversion.objective import JointInversionProblem
from gravmag_joint.inversion.solvers_cpu import (
    solve_lbfgsb,
    solve_standard_adam_cpu,
    solve_adap_adam_cpu,
    solve_gn_fista_cpu,
)
from gravmag_joint.benchmarks.synthetic_models import build_model_0_single_block


def _make_small_problem(lambda_g=20.0, lambda_m=20.0, lambda_cg=5.0, seed=42):
    rng = np.random.default_rng(seed)
    mesh = make_uniform_mesh(0.0, 400.0, 10, 0.0, 200.0, 6)
    obs_x = np.linspace(40.0, 360.0, 15)
    obs_z = np.full_like(obs_x, -1.5)
    A_g = gravity_kernel_2d(mesh, obs_x, obs_z)
    A_m = magnetic_kernel_2d(mesh, obs_x, obs_z, UMBUL_NITI_IGRF)
    rho_t = np.zeros(mesh.n_cells)
    chi_t = np.zeros(mesh.n_cells)
    X, Z = mesh.cell_centers_grid()
    mask = ((X >= 120) & (X <= 280) & (Z >= 60) & (Z <= 140)).ravel()
    rho_t[mask] = 0.35
    chi_t[mask] = 0.025
    dg_c, dm_c = A_g @ rho_t, A_m @ chi_t
    sig_g = 0.02 * float(np.ptp(dg_c))
    sig_m = 0.02 * float(np.ptp(dm_c))
    d_g = dg_c + rng.normal(0.0, sig_g, len(dg_c))
    d_m = dm_c + rng.normal(0.0, sig_m, len(dm_c))
    w_zg = sensitivity_depth_weight(A_g, 1.0 / sig_g, gamma=0.5)
    w_zm = sensitivity_depth_weight(A_m, 1.0 / sig_m, gamma=0.5)
    return JointInversionProblem(
        mesh=mesh, A_g=A_g, d_g=d_g, sigma_g=sig_g,
        A_m=A_m, d_m=d_m, sigma_m=sig_m,
        w_zg=w_zg, w_zm=w_zm,
        lambda_g=lambda_g, lambda_m=lambda_m, lambda_cg=lambda_cg,
    )


def test_objective_exact_gradient_and_cached_with_weights():
    prob = _make_small_problem()
    rng = np.random.default_rng(11)
    m_all = np.concatenate([rng.normal(0.0, 0.15, prob.M), rng.normal(0.0, 0.012, prob.M)])
    phi0, grad_ana, info = prob.objective_and_grad(m_all, return_breakdown=True)

    # Zero-matvec RMS check matches direct calculation
    mg, mm = prob.split(m_all)
    assert abs(info["rms_g_mGal"] - float(np.sqrt(np.mean((prob.A_g @ mg - prob.d_g) ** 2)))) < 1e-13
    assert abs(info["rms_m_nT"] - float(np.sqrt(np.mean((prob.A_m @ mm - prob.d_m) ** 2)))) < 1e-13

    h = 1e-7
    fd = np.zeros_like(m_all)
    for j in range(len(m_all)):
        e = np.zeros_like(m_all)
        e[j] = h
        fp, _ = prob.objective_and_grad(m_all + e)
        fm, _ = prob.objective_and_grad(m_all - e)
        fd[j] = (fp - fm) / (2.0 * h)
    assert np.linalg.norm(grad_ana - fd) / np.linalg.norm(fd) < 1e-7

    # with_weights must share cached sparse operators without rebuilding
    p2 = prob.with_weights(lambda_g=50.0, lambda_m=80.0, lambda_cg=12.0)
    assert p2.Dx is prob.Dx and p2.Dz is prob.Dz and p2.R_g is prob.R_g and p2.R_m is prob.R_m
    assert p2.lambda_g == 50.0 and p2.lambda_m == 80.0 and p2.lambda_cg == 12.0


def test_honest_convergence_flag_false_on_short_budget():
    prob = _make_small_problem(lambda_g=500.0, lambda_m=1000.0, lambda_cg=15.0)
    res_short = solve_adap_adam_cpu(prob, max_iters=5, continuation_stages=None)
    assert res_short.converged is False
    res_full = solve_adap_adam_cpu(prob)
    assert res_full.converged is True


def test_adap_adam_matches_lbfgsb_and_beats_standard_adam_ill_conditioned():
    """Verify AdaP-ADAM beats 1-LR ADAM in ill-conditioned regimes and matches L-BFGS-B to <0.01% at Morozov lambda."""
    rng = np.random.default_rng(42)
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

    # 1. Extreme ill-conditioned regime (~0.5% of Morozov) where naive ADAM stalls
    prob_ill = JointInversionProblem(
        mesh=case.mesh, A_g=A_g, d_g=d_g, sigma_g=sig_g,
        A_m=A_m, d_m=d_m, sigma_m=sig_m, w_zg=w_zg, w_zm=w_zm,
        lambda_g=20.0, lambda_m=40.0, lambda_cg=5.0,
    )
    r_lb = solve_lbfgsb(prob_ill)
    r_ap = solve_adap_adam_cpu(prob_ill)
    r_1lr = solve_standard_adam_cpu(prob_ill, lr_g=0.004, lr_m=0.004, solver_label="Standard ADAM (1-LR)")

    phi_l = r_lb.final_metrics["phi_total"]
    phi_p = r_ap.final_metrics["phi_total"]
    phi_s = r_1lr.final_metrics["phi_total"]
    assert (phi_p - phi_l) / max(phi_l, 1e-12) < 0.04
    assert phi_p < phi_s

    # 2. Morozov regime: AdaP-ADAM matches L-BFGS-B to < 0.01% and converges cleanly
    prob_mor = prob_ill.with_weights(lambda_g=2800.0, lambda_m=11500.0, lambda_cg=100.0)
    r_lb2 = solve_lbfgsb(prob_mor)
    r_ap2 = solve_adap_adam_cpu(prob_mor)
    assert abs(r_ap2.final_metrics["phi_total"] - r_lb2.final_metrics["phi_total"]) / r_lb2.final_metrics["phi_total"] < 1e-4
    assert r_ap2.converged is True

    # 3. GN-FISTA (supervisor reference formulation) also converges cleanly on same problem
    r_fista = solve_gn_fista_cpu(prob_mor, n_outer=12, n_inner=250)
    assert r_fista.final_metrics["phi_total"] < 1.01 * r_lb2.final_metrics["phi_total"]


def test_zero_sync_torch_adap_adam_cpu_parity_and_batched_exactness():
    """Verify structured-stencil PyTorch AdaP-ADAM matches CPU float64 AND batched B=4 matches single runs."""
    pytest.importorskip("torch")
    from gravmag_joint.inversion.solvers_torch import (
        solve_adap_adam_torch,
        solve_adap_adam_batched_torch,
    )

    prob = _make_small_problem(lambda_g=80.0, lambda_m=150.0, lambda_cg=20.0)
    # Default check_every is aligned between CPU and PyTorch -> <1e-9 parity even without explicit check_every!
    r_cpu = solve_adap_adam_cpu(prob, max_iters=180)
    r_pt = solve_adap_adam_torch(prob, max_iters=180, device="cpu", use_float64=True)

    err_g = np.linalg.norm(r_cpu.m_g - r_pt.m_g) / max(np.linalg.norm(r_cpu.m_g), 1e-12)
    err_m = np.linalg.norm(r_cpu.m_m - r_pt.m_m) / max(np.linalg.norm(r_cpu.m_m), 1e-12)
    assert err_g < 1e-9, f"Torch vs CPU gravity parity mismatch: {err_g}"
    assert err_m < 1e-9, f"Torch vs CPU magnetic parity mismatch: {err_m}"

    # Batched multi-lambda_cg sweep on B=4 must match single-stage Torch runs to < 1e-8!
    lcg_batch = [0.0, 5.0, 20.0, 60.0]
    batch_res = solve_adap_adam_batched_torch(
        prob, lambda_cg_values=lcg_batch, max_iters=120, device="cpu", use_float64=True
    )
    assert len(batch_res) == len(lcg_batch)
    for lcg, rb in zip(lcg_batch, batch_res):
        p_i = prob.with_weights(lambda_cg=lcg)
        rs = solve_adap_adam_torch(
            p_i, max_iters=120, continuation_stages=None, check_every=121, device="cpu", use_float64=True
        )
        rel_phi = abs(rb.final_metrics["phi_total"] - rs.final_metrics["phi_total"]) / max(rs.final_metrics["phi_total"], 1e-12)
        assert rel_phi < 1e-8, f"Batched vs single mismatch at lcg={lcg}: rel_phi={rel_phi}"

    # Honest convergence flag on short batched budget (5 iters must NOT claim converged=True!)
    batch_short = solve_adap_adam_batched_torch(
        prob, lambda_cg_values=[5.0, 20.0], max_iters=5, device="cpu", use_float64=True
    )
    assert all(not r.converged for r in batch_short)
