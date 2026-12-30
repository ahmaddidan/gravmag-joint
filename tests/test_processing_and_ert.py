"""Unit tests for exact 2D FFT RTP and 2.5D Q1 FEM ERT forward/Jacobian reciprocity."""
import numpy as np

from gravmag_joint.processing.rtp import rtp_2d_fft
from gravmag_joint.validation.ert_25d import ERTDataset, ERTSolver25D


def test_rtp_2d_exact_amplitude_and_phase_recovery():
    coords = np.arange(-2000.0, 2040.0, 40.0)
    EX, NY = np.meshgrid(coords, coords)
    z0 = 250.0
    r2 = EX**2 + NY**2 + z0**2
    r5 = r2**2.5

    def _dipole_tmi(inc_deg, dec_deg):
        inc, dec = np.deg2rad(inc_deg), np.deg2rad(dec_deg)
        mx, my, mz = np.cos(inc) * np.sin(dec), np.cos(inc) * np.cos(dec), np.sin(inc)
        Txx, Tyy, Tzz = (3 * EX * EX - r2) / r5, (3 * NY * NY - r2) / r5, (3 * z0 * z0 - r2) / r5
        Txy, Txz, Tyz = (3 * EX * NY) / r5, (-3 * EX * z0) / r5, (-3 * NY * z0) / r5
        return 100.0 * (z0**3) * (
            mx * mx * Txx + my * my * Tyy + mz * mz * Tzz
            + 2 * mx * my * Txy + 2 * mx * mz * Txz + 2 * my * mz * Tyz
        )

    tmi_lampung = _dipole_tmi(-27.42, 0.584)
    tmi_true_pole = _dipole_tmi(-90.0, 0.0)
    rtp_rec = rtp_2d_fft(tmi_lampung, dx=40.0, dy=40.0, inclination_deg=-27.42, declination_deg=0.584)

    sl = slice(20, -20)
    amp_err = abs(np.max(rtp_rec[sl, sl]) - np.max(tmi_true_pole[sl, sl])) / np.max(tmi_true_pole[sl, sl])
    corr = np.corrcoef(rtp_rec[sl, sl].ravel(), tmi_true_pole[sl, sl].ravel())[0, 1]
    peak_rec = np.unravel_index(np.argmax(rtp_rec[sl, sl]), rtp_rec[sl, sl].shape)
    peak_true = np.unravel_index(np.argmax(tmi_true_pole[sl, sl]), tmi_true_pole[sl, sl].shape)
    assert peak_rec == peak_true
    assert amp_err < 0.03
    assert corr > 0.995


    # Low-latitude / equator auto-stabilization must produce finite values (zero NaNs)
    tmi_eq = _dipole_tmi(0.0, 0.0)
    rtp_eq = rtp_2d_fft(tmi_eq, dx=40.0, dy=40.0, inclination_deg=0.0, declination_deg=0.0)
    assert np.all(np.isfinite(rtp_eq))


def test_ert_25d_fem_halfspace_and_jacobian_exactness():
    from gravmag_joint.validation.ert_25d import invert_ert_25d

    n_el, a = 11, 5.0
    xs = np.arange(n_el, dtype=float) * a
    A, B, M, N, K = [], [], [], [], []
    for n_sp in [1, 2]:
        for i in range(n_el - 3 * n_sp):
            xa, xm, xn, xb = xs[i], xs[i + n_sp], xs[i + 2 * n_sp], xs[i + 3 * n_sp]
            A.append(xa); M.append(xm); N.append(xn); B.append(xb)
            K.append(2.0 * np.pi * n_sp * a)

    ds = ERTDataset(
        title="Synthetic_Halfspace", spacing_m=a, array_type=1,
        c1=np.array(A), c2=np.array(B), p1=np.array(M), p2=np.array(N),
        rho_a=np.full(len(A), 100.0), k_geom=np.array(K),
        topo_x=xs, topo_z=np.zeros_like(xs),
        elec_x=xs, elec_z=np.zeros_like(xs),
    )
    solver = ERTSolver25D(ds, sub_div=2, max_depth_m=20.0)
    # Check raw UNCALIBRATED FEM accuracy before singularity normalization (non-tautological!)
    assert solver.halfspace_raw_err_pct < 12.0

    rng = np.random.default_rng(7)
    m_log = np.log(50.0) + rng.normal(0.0, 0.25, solver.n_cells)
    _, J_ana = solver.forward_and_jacobian(np.exp(m_log), need_jacobian=True)
    h = 1e-4
    for c_idx in [
        solver.ix_core_start + 3,
        solver.nx_c + solver.ix_core_start + 5,
        2 * solver.nx_c + solver.ix_core_start + 4,
    ]:
        e = np.zeros(solver.n_cells)
        e[c_idx] = h
        ra_p, _ = solver.forward_and_jacobian(np.exp(m_log + e), need_jacobian=False)
        ra_m, _ = solver.forward_and_jacobian(np.exp(m_log - e), need_jacobian=False)
        j_fd = (np.log(ra_p) - np.log(ra_m)) / (2.0 * h)
        assert np.linalg.norm(J_ana[:, c_idx] - j_fd) / max(np.linalg.norm(j_fd), 1e-12) < 1e-5

    # End-to-end invert_ert_25d smoke test verifying signature and convergence on uniform 100 ohm-m halfspace
    inv_res = invert_ert_25d(ds, n_iters=3, lam_init=2.0, lam_min=0.1, huber_k=0.25, max_depth_m=20.0)
    assert inv_res.rms_all_pct < 1.0
    assert np.all(np.isfinite(inv_res.rho_2d))
