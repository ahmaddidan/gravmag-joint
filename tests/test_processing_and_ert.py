"""Unit tests for 2D FFT RTP/ASA/TDR, field gridding/profiles, and 2.5D Q1 FEM ERT."""
import numpy as np
import pandas as pd
import pytest

from gravmag_joint.processing.field import (
    extract_convex_hull_profile,
    fit_poly1_trend,
    grid_field_maps,
    upward_continuation_2d,
)
from gravmag_joint.processing.rtp import analytic_signal_2d, rtp_2d_fft, tilt_derivative_2d
from gravmag_joint.validation.ert_25d import (
    ERTDataset,
    ERTSolver25D,
    invert_ert_25d,
    parse_res2dinv_dat,
)


def _make_wenner_dataset(topo_z_fn=None):
    n_el, a = 11, 5.0
    xs = np.arange(n_el, dtype=float) * a
    zs = np.zeros_like(xs) if topo_z_fn is None else topo_z_fn(xs)
    A, B, M, N, K = [], [], [], [], []
    for n_sp in [1, 2]:
        for i in range(n_el - 3 * n_sp):
            xa, xm, xn, xb = xs[i], xs[i + n_sp], xs[i + 2 * n_sp], xs[i + 3 * n_sp]
            A.append(xa)
            M.append(xm)
            N.append(xn)
            B.append(xb)
            K.append(2.0 * np.pi * n_sp * a)
    return ERTDataset(
        title="Synthetic_Wenner",
        spacing_m=a,
        array_type=1,
        c1=np.array(A),
        c2=np.array(B),
        p1=np.array(M),
        p2=np.array(N),
        rho_a=np.full(len(A), 100.0),
        k_geom=np.array(K),
        topo_x=xs,
        topo_z=zs,
        elec_x=xs,
        elec_z=zs,
    )


def test_rtp_asa_tdr_2d_exact_recovery_and_equator_guard():
    coords = np.arange(-2000.0, 2040.0, 40.0)
    EX, NY = np.meshgrid(coords, coords)
    z0 = 250.0
    r2 = EX**2 + NY**2 + z0**2
    r5 = r2**2.5

    def _dipole_tmi(inc_deg, dec_deg):
        inc, dec = np.deg2rad(inc_deg), np.deg2rad(dec_deg)
        mx, my, mz = np.cos(inc) * np.sin(dec), np.cos(inc) * np.cos(dec), np.sin(inc)
        Txx = (3 * EX * EX - r2) / r5
        Tyy = (3 * NY * NY - r2) / r5
        Tzz = (3 * z0 * z0 - r2) / r5
        Txy = (3 * EX * NY) / r5
        Txz = (-3 * EX * z0) / r5
        Tyz = (-3 * NY * z0) / r5
        return 100.0 * (z0**3) * (
            mx * mx * Txx
            + my * my * Tyy
            + mz * mz * Tzz
            + 2 * mx * my * Txy
            + 2 * mx * mz * Txz
            + 2 * my * mz * Tyz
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

    # Low-latitude / equator stabilization must remain finite even if pseudo_inclination_deg=0
    tmi_eq = _dipole_tmi(0.0, 0.0)
    rtp_eq = rtp_2d_fft(tmi_eq, dx=40.0, dy=40.0, inclination_deg=0.0, declination_deg=0.0)
    rtp_eq_zero = rtp_2d_fft(
        tmi_eq, dx=40.0, dy=40.0, inclination_deg=0.0, declination_deg=0.0, pseudo_inclination_deg=0.0
    )
    assert np.all(np.isfinite(rtp_eq)) and np.all(np.isfinite(rtp_eq_zero))

    # 3D ASA & Tilt Derivative (TDR) checks
    asa = analytic_signal_2d(tmi_lampung, dx=40.0, dy=40.0)
    tdr = tilt_derivative_2d(rtp_rec, dx=40.0, dy=40.0)
    assert np.all(asa >= 0.0) and np.all(np.isfinite(asa))
    assert np.max(np.abs(tdr)) <= 0.5 * np.pi + 1e-12
    assert tdr[len(coords) // 2, len(coords) // 2] > 0.5


def test_field_processing_trend_upward_continuation_and_convex_hull():
    rng = np.random.default_rng(123)
    e = rng.uniform(534000.0, 535500.0, 30)
    n = rng.uniform(9410500.0, 9411500.0, 30)
    z = 120.0 + 0.01 * (e - 534000.0)
    g_trend = 35.0 + 0.002 * (e - 534750.0) - 0.001 * (n - 9411000.0)
    g_anom = 1.5 * np.exp(-((e - 534750.0) ** 2 + (n - 9411000.0) ** 2) / (250.0**2))
    grav_df = pd.DataFrame({"utm_e": e, "utm_n": n, "elev_m": z, "cba_qc_mGal": g_trend + g_anom})

    tr, res, _ = fit_poly1_trend(e, n, g_trend)
    assert np.max(np.abs(res)) < 1e-10
    assert np.allclose(tr, g_trend, atol=1e-10)

    em = rng.uniform(533900.0, 535600.0, 40)
    nm = rng.uniform(9410400.0, 9411600.0, 40)
    zm = 120.0 + 0.01 * (em - 534000.0)
    m_anom = -60.0 * np.exp(-((em - 534750.0) ** 2 + (nm - 9411000.0) ** 2) / (220.0**2))
    mag_df = pd.DataFrame({
        "utm_e": em,
        "utm_n": nm,
        "elev_m": zm,
        "tmi_qc_nT": m_anom,
        "is_cultural_spike": np.zeros(len(em), dtype=bool),
    })

    maps = grid_field_maps(grav_df, mag_df, grid_step_m=50.0)
    uc = upward_continuation_2d(maps["m_res_grid"], dx=50.0, dy=50.0, height_m=100.0)
    assert np.std(uc) < np.std(maps["m_res_grid"])

    prof = extract_convex_hull_profile(
        maps,
        "P_test",
        (533800.0, 9411000.0),
        (535700.0, 9411000.0),
        n_samples=31,
        hotspring_utm=(534750.0, 9411000.0),
    )
    assert prof.length_m > 400.0 and prof.length_m < 1700.0
    assert np.all(prof.grav_sigma_mGal > 0.0) and np.all(prof.mag_sigma_nT > 0.0)
    assert 0.0 <= prof.hotspring_proj_s_m <= prof.length_m


def test_ert_25d_fem_halfspace_and_jacobian_exactness():
    ds = _make_wenner_dataset()
    solver = ERTSolver25D(ds, sub_div=2, max_depth_m=20.0)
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

    inv_res = invert_ert_25d(ds, n_iters=3, lam_init=2.0, lam_min=0.1, huber_k=0.25, max_depth_m=20.0)
    assert inv_res.rms_all_pct < 1.0
    assert np.all(np.isfinite(inv_res.rho_2d))


def test_ert_25d_preserves_topographic_distortion_and_parses_dat(tmp_path):
    """Regression test: flat-mesh calibration must preserve topographic apparent resistivity distortion."""
    ds_hill = _make_wenner_dataset(topo_z_fn=lambda x: 6.0 * np.exp(-((x - 25.0) / 10.0) ** 2))
    solver_hill = ERTSolver25D(ds_hill, sub_div=2, max_depth_m=20.0)
    ra_homog, _ = solver_hill.forward_and_jacobian(np.full(solver_hill.n_cells, 100.0), need_jacobian=False)
    topo_effect_pct = 100.0 * float(np.max(np.abs(ra_homog - 100.0)) / 100.0)
    # Over a 6 m hill on 5 m spacing, true topographic distortion on a homogeneous half-space is substantial
    assert topo_effect_pct > 5.0, f"Topographic distortion was cancelled out: {topo_effect_pct:.2f}%"

    # Minimal RES2DINV parser check (with unsorted topography stations)
    dat_text = "\n".join([
        "Test Line",
        "5.0",
        "1",
        "2",
        "0",
        "0",
        "0.0 5.0 100.0",
        "5.0 5.0 120.0",
        "2",
        "2",
        "20.0 2.0",
        "0.0 0.0",
        "0",
    ])
    dat_fp = tmp_path / "test_line.dat"
    dat_fp.write_text(dat_text, encoding="utf-8")
    parsed = parse_res2dinv_dat(str(dat_fp))
    assert len(parsed.rho_a) == 2
    assert np.all(np.diff(parsed.topo_x) >= 0.0)
    assert parsed.elec_z[0] == pytest.approx(0.0)
