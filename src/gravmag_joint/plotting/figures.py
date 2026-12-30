"""
Publication-Quality Geophysical Visualization Module (300 DPI, Crameri et al., 2020).

Design principles:
  - ZERO `matplotlib.use(...)` side effect at import time (works identically in headless CI
    via MPLBACKEND=Agg and interactively in Jupyter/Colab notebooks).
  - Perceptually uniform diverging colormaps (`RdBu_r`, `PuOr_r`) centered at zero for signed
    physical contrasts; sequential `viridis_r` with logarithmic ticks & DOI sensitivity fading for ERT.
  - Vectorized true-body edge outlines (`draw_body_outlines`, inspired by the supervisor's
    GravMag-Join convention) including solid active + dashed non-coincident outlines for Model 4.
  - Core-clipped field sections with vertical `Hot Spring` marker, ±sigma error bars, and
    low-coverage lateral edge shading.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm, LogNorm

from ..mesh import Mesh2D


def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": False,
    })


def draw_body_outlines(
    ax,
    mesh: Mesh2D,
    field_or_labels: np.ndarray,
    color: str = "crimson",
    linewidth: float = 1.5,
    linestyle: str = "-",
    alpha: float = 0.90,
):
    """
    Vectorized true-body boundary outlines along cell edges where discrete unit values change
    (generalized from the supervisor's GravMag-Join `garis_tepi` helper).
    """
    arr = mesh.reshape_2d(field_or_labels)
    # Quantize continuous model slightly so floating-point noise never triggers false edges
    q = np.round(arr, 6)
    xe, ze = mesh.x_edges, mesh.z_edges
    segs = []

    # Vertical edges between columns j and j+1
    v_diff = q[:, :-1] != q[:, 1:]
    iz_v, ix_v = np.nonzero(v_diff)
    if len(iz_v):
        x_v = xe[ix_v + 1]
        z0_v, z1_v = ze[iz_v], ze[iz_v + 1]
        v_segs = np.stack([np.column_stack([x_v, z0_v]), np.column_stack([x_v, z1_v])], axis=1)
        segs.append(v_segs)

    # Horizontal edges between rows i and i+1
    h_diff = q[:-1, :] != q[1:, :]
    iz_h, ix_h = np.nonzero(h_diff)
    if len(iz_h):
        z_h = ze[iz_h + 1]
        x0_h, x1_h = xe[ix_h], xe[ix_h + 1]
        h_segs = np.stack([np.column_stack([x0_h, z_h]), np.column_stack([x1_h, z_h])], axis=1)
        segs.append(h_segs)

    if segs:
        all_segs = np.concatenate(segs, axis=0)
        lc = LineCollection(all_segs, colors=color, linewidths=linewidth, linestyles=linestyle, alpha=alpha, zorder=5)
        ax.add_collection(lc)


def plot_joint_comparison(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    d_g_obs: np.ndarray,
    d_m_obs: np.ndarray,
    results: list,
    title: str,
    save_path: str,
    rho_true: np.ndarray = None,
    chi_true: np.ndarray = None,
    rho_lim: float = 0.45,
    chi_lim: float = 0.035,
    sigma_g: np.ndarray = None,
    sigma_m: np.ndarray = None,
    x_clip: tuple = None,
    hotspring_x: float = None,
    edge_mask_x: tuple = None,
):
    """
    Multi-panel publication figure comparing data fits and recovered density & susceptibility
    across solvers. Supports true-body red outlines (synthetic) and core-clipped sections with
    vertical Hot Spring marker & edge-uncertainty shading (field profiles).
    """
    set_pub_style()
    n_cols = len(results) + (1 if rho_true is not None else 0)
    fig, axes = plt.subplots(3, n_cols, figsize=(3.85 * n_cols, 8.8), constrained_layout=True)
    if n_cols == 1:
        axes = axes[:, None]

    # Shared y-limits for Row 0 across all columns for clean visual comparison
    g_all = [d_g_obs] + [r.d_g_pred for r in results]
    m_all = [d_m_obs] + [r.d_m_pred for r in results]
    g_lo, g_hi = min(float(np.min(a)) for a in g_all), max(float(np.max(a)) for a in g_all)
    m_lo, m_hi = min(float(np.min(a)) for a in m_all), max(float(np.max(a)) for a in m_all)
    g_pad = 0.12 * max(g_hi - g_lo, 0.2)
    m_pad = 0.12 * max(m_hi - m_lo, 5.0)
    xlim = x_clip if x_clip is not None else (float(mesh.x_edges[0]), float(mesh.x_edges[-1]))

    col_offset = 0
    if rho_true is not None:
        ax0 = axes[0, 0]
        ax0.plot(obs_x, d_g_obs, "k.", ms=4, label="Grav obs")
        ax0.set_ylim(g_lo - g_pad, g_hi + g_pad)
        ax0.set_ylabel("Gravity (mGal)", color="#1f5aa6")
        ax0.set_title("True Model & Noisy Data")
        ax0b = ax0.twinx()
        ax0b.plot(obs_x, d_m_obs, "r^", ms=3, alpha=0.75, label="TMI obs")
        ax0b.set_ylim(m_lo - m_pad, m_hi + m_pad)
        ax0b.set_ylabel("TMI (nT)", color="#c62828")
        ax0.grid(True, alpha=0.25)
        h1, l1 = ax0.get_legend_handles_labels()
        h2, l2 = ax0b.get_legend_handles_labels()
        ax0.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, framealpha=0.85)

        axes[1, 0].pcolormesh(
            mesh.x_edges, mesh.z_edges, mesh.reshape_2d(rho_true),
            cmap="RdBu_r", norm=TwoSlopeNorm(0.0, vmin=-rho_lim, vmax=rho_lim), shading="flat",
        )
        axes[1, 0].set_xlim(xlim)
        axes[1, 0].invert_yaxis()
        axes[1, 0].set_ylabel("Depth (m)")
        axes[1, 0].set_title(r"True $\Delta\rho$ (g/cm$^3$)")

        axes[2, 0].pcolormesh(
            mesh.x_edges, mesh.z_edges, mesh.reshape_2d(chi_true),
            cmap="PuOr_r", norm=TwoSlopeNorm(0.0, vmin=-chi_lim, vmax=chi_lim), shading="flat",
        )
        axes[2, 0].set_xlim(xlim)
        axes[2, 0].invert_yaxis()
        axes[2, 0].set_ylabel("Depth (m)")
        axes[2, 0].set_xlabel("Distance (m)")
        axes[2, 0].set_title(r"True $\Delta\chi$ (SI)")
        col_offset = 1

    # Detect non-coincident bodies (Model 4) so we can show dashed ghost-check outlines
    has_noncoincident = False
    if rho_true is not None and chi_true is not None:
        has_noncoincident = not np.array_equal(np.abs(rho_true) > 1e-12, np.abs(chi_true) > 1e-12)

    im_g_last, im_m_last = None, None
    for idx, res in enumerate(results):
        c = idx + col_offset
        ax0 = axes[0, c]
        if sigma_g is not None:
            ax0.errorbar(obs_x, d_g_obs, yerr=sigma_g, fmt="k.", ms=3, elinewidth=0.7, alpha=0.45, label="g obs ±σ")
        else:
            ax0.plot(obs_x, d_g_obs, "k.", ms=3.5, alpha=0.65, label="g obs")
        ax0.plot(obs_x, res.d_g_pred, "-", color="#1f5aa6", lw=1.6, label="g pred")
        ax0.set_ylim(g_lo - g_pad, g_hi + g_pad)
        ax0.set_xlim(xlim)

        ax0b = ax0.twinx()
        ax0b.plot(obs_x, d_m_obs, ".", color="#aa2222", ms=2.8, alpha=0.45, label="T obs")
        ax0b.plot(obs_x, res.d_m_pred, "--", color="#c62828", lw=1.4, label="T pred")
        ax0b.set_ylim(m_lo - m_pad, m_hi + m_pad)

        ax0.set_title(f"{res.solver_name}\n(t={res.runtime_sec:.2f}s, it={res.n_iters})")
        ax0.grid(True, alpha=0.25)
        if c == 0:
            ax0.set_ylabel("Gravity (mGal)", color="#1f5aa6")
        if c == n_cols - 1:
            ax0b.set_ylabel("TMI (nT)", color="#c62828")
        if idx == 0:
            h1, l1 = ax0.get_legend_handles_labels()
            h2, l2 = ax0b.get_legend_handles_labels()
            ax0.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.8, framealpha=0.85, ncol=2)

        im_g_last = axes[1, c].pcolormesh(
            mesh.x_edges, mesh.z_edges, mesh.reshape_2d(res.m_g),
            cmap="RdBu_r", norm=TwoSlopeNorm(0.0, vmin=-rho_lim, vmax=rho_lim), shading="flat",
        )
        axes[1, c].set_xlim(xlim)
        axes[1, c].invert_yaxis()
        axes[1, c].set_title(rf"$\Delta\rho$ | RMS={res.final_metrics['rms_g_mGal']:.3f} mGal")
        if c == 0:
            axes[1, c].set_ylabel("Depth (m)")
        if rho_true is not None:
            draw_body_outlines(axes[1, c], mesh, rho_true, color="crimson", linewidth=1.4, linestyle="-")
            if has_noncoincident and chi_true is not None:
                mag_only = np.where((np.abs(chi_true) > 1e-12) & (np.abs(rho_true) <= 1e-12), 1.0, 0.0)
                draw_body_outlines(axes[1, c], mesh, mag_only, color="dimgray", linewidth=1.1, linestyle="--", alpha=0.8)

        im_m_last = axes[2, c].pcolormesh(
            mesh.x_edges, mesh.z_edges, mesh.reshape_2d(res.m_m),
            cmap="PuOr_r", norm=TwoSlopeNorm(0.0, vmin=-chi_lim, vmax=chi_lim), shading="flat",
        )
        axes[2, c].set_xlim(xlim)
        axes[2, c].invert_yaxis()
        axes[2, c].set_xlabel("Distance (m)")
        axes[2, c].set_title(
            rf"$\Delta\chi$ | RMS={res.final_metrics['rms_m_nT']:.2f} nT | $\hat{{\tau}}$={res.final_metrics['tau_hat_rms']:.3f}"
        )
        if c == 0:
            axes[2, c].set_ylabel("Depth (m)")
        if chi_true is not None:
            draw_body_outlines(axes[2, c], mesh, chi_true, color="crimson", linewidth=1.4, linestyle="-")
            if has_noncoincident and rho_true is not None:
                grav_only = np.where((np.abs(rho_true) > 1e-12) & (np.abs(chi_true) <= 1e-12), 1.0, 0.0)
                draw_body_outlines(axes[2, c], mesh, grav_only, color="dimgray", linewidth=1.1, linestyle="--", alpha=0.8)

        # Field profile annotations: vertical Hot Spring line + low-coverage lateral edge shading
        if hotspring_x is not None:
            for r_i in range(3):
                axes[r_i, c].axvline(hotspring_x, color="gold" if r_i > 0 else "goldenrod", ls="--", lw=1.4, zorder=6)
            axes[1, c].plot(hotspring_x, 8.0, marker="*", ms=9, color="gold", mec="k", mew=0.8, zorder=7)
            if idx == 0:
                axes[1, c].text(
                    hotspring_x + 20.0, 42.0, "Hot Spring", fontsize=7.5, fontweight="bold",
                    color="black", bbox=dict(boxstyle="round,pad=0.18", fc="gold", alpha=0.85, ec="k", lw=0.6), zorder=8
                )

        if edge_mask_x is not None:
            x_left_edge, x_right_edge = edge_mask_x
            for r_i in (1, 2):
                axes[r_i, c].axvspan(xlim[0], x_left_edge, color="gray", alpha=0.18, hatch="//", lw=0, zorder=4)
                axes[r_i, c].axvspan(x_right_edge, xlim[1], color="gray", alpha=0.18, hatch="//", lw=0, zorder=4)

    fig.colorbar(im_g_last, ax=axes[1, :].ravel().tolist(), shrink=0.85, pad=0.015, label=r"$\Delta\rho$ (g/cm$^3$)")
    fig.colorbar(im_m_last, ax=axes[2, :].ravel().tolist(), shrink=0.85, pad=0.015, label=r"$\Delta\chi$ (SI)")
    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_convergence_comparison(results: list, title: str, save_path: str, chi2_tol: float = 1.10):
    """4-panel convergence: Phi vs Iter, Phi vs Wall-Clock Time, Reduced chi2, and Phi_CG."""
    set_pub_style()
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 3.8), constrained_layout=True)
    colors = ["#d95f02", "#7570b3", "#1b9e77", "#2b5c8f", "#e7298a"]

    for i, res in enumerate(results):
        h = res.history
        if not h or not h.get("iter"):
            continue
        col = colors[i % len(colors)]
        it = np.asarray(h["iter"])
        tm = np.asarray(h.get("time_sec", np.linspace(0.0, res.runtime_sec, len(it))))
        phi = np.maximum(np.asarray(h["phi_total"]), 1e-12)
        axes[0].semilogy(it, phi, lw=1.7, color=col, label=res.solver_name)
        axes[1].semilogy(tm, phi, lw=1.7, color=col, label=res.solver_name)
        axes[2].semilogy(it, np.maximum(2.0 * np.asarray(h["phi_dg"]), 1e-6), lw=1.5, color=col)
        axes[2].semilogy(it, np.maximum(2.0 * np.asarray(h["phi_dm"]), 1e-6), lw=1.2, ls="--", color=col)
        axes[3].semilogy(it, np.maximum(np.asarray(h["phi_cg"]), 1e-12), lw=1.7, color=col)

    axes[0].set_title(r"Objective $\Phi$ vs Iteration")
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel(r"$\Phi$ (log)"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=7.0)
    axes[1].set_title(r"Objective $\Phi$ vs Wall-Clock Time")
    axes[1].set_xlabel("Time (s)"); axes[1].grid(True, alpha=0.3)
    axes[2].set_title(r"Reduced $\chi^2$ (Solid=G, Dash=M)")
    axes[2].axhline(1.0, color="k", ls=":", lw=1.0)
    axes[2].axhline(chi2_tol, color="gray", ls="-.", lw=0.9)
    axes[2].set_xlabel("Iteration"); axes[2].set_ylabel(r"$\chi^2_{\mathrm{red}}$"); axes[2].grid(True, alpha=0.3)
    axes[3].set_title(r"Cross-Gradient $\Phi_{\mathrm{CG}}$")
    axes[3].set_xlabel("Iteration"); axes[3].set_ylabel(r"$\Phi_{\mathrm{CG}}$"); axes[3].grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_cg_tradeoff(
    sweep_df,
    selected_lambda_cg: float,
    chi2_tol: float,
    title: str,
    save_path: str,
    dghc_point: tuple = None,
):
    """Cross-gradient trade-off curve with optional DGHC self-adaptive operating point star."""
    set_pub_style()
    fig, ax1 = plt.subplots(1, 1, figsize=(6.6, 4.1), constrained_layout=True)
    lcg = sweep_df["lambda_cg"].values
    ax1.semilogx(lcg, sweep_df["chi2_g"].values, "o-", color="#1f5aa6", lw=1.6, ms=4.5, label=r"$\chi^2_g$ (gravity)")
    ax1.semilogx(lcg, sweep_df["chi2_m"].values, "s--", color="#c62828", lw=1.4, ms=4.0, label=r"$\chi^2_m$ (magnetic)")
    ax1.axhline(1.0, color="k", ls=":", lw=1.0)
    ax1.axhline(chi2_tol, color="gray", ls="-.", lw=1.0, label=rf"admissible $\chi^2$={chi2_tol:.2f}")
    ax1.set_xlabel(r"Cross-gradient weight $\lambda_{\mathrm{CG}}$")
    ax1.set_ylabel(r"Reduced $\chi^2$")
    ax1.grid(True, which="both", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.semilogx(lcg, sweep_df["tau_hat_rms"].values, "^-", color="#1b9e77", lw=1.6, ms=4.5, label=r"RMS $\hat{\tau}$")
    ax2.set_ylabel(r"Normalized cross-gradient RMS $\hat{\tau}$", color="#1b9e77")

    if selected_lambda_cg > 0:
        ax1.axvline(selected_lambda_cg, color="#7570b3", lw=2.0, alpha=0.75, label=rf"DGHC $\lambda_{{\mathrm{{CG}}}}^*$={selected_lambda_cg:.1f}")
    if dghc_point is not None:
        l_star, tau_star = dghc_point
        ax2.plot([l_star], [tau_star], marker="*", ms=12, color="gold", mec="k", zorder=10, label=rf"DGHC ($\hat{{\tau}}$={tau_star:.3f})")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, fontsize=7.3,
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, framealpha=0.92,
    )
    ax1.set_title(title)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_regime_sensitivity(df, title: str, save_path: str):
    """Objective gap (%) to Jacobi L-BFGS-B vs regularization scaling factor s across ADAM variants."""
    set_pub_style()
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.3), constrained_layout=True)
    style_map = {
        "Standard ADAM (1-LR)": ("#c62828", "s-"),
        "Dual-LR ADAM (Tuned)": ("#d95f02", "o--"),
        "AdaP-ADAM (Proposed)": ("#1b9e77", "^-"),
        "AdaP-ADAM (GPU T4)": ("#1b9e77", "^-"),
    }
    for solver, grp in df.groupby("solver"):
        if solver.startswith("Jacobi"):
            continue
        grp = grp.sort_values("lambda_scale")
        col, fmt = style_map.get(solver, ("#7570b3", "d-"))
        gaps = grp["phi_gap_pct"].values
        scales = grp["lambda_scale"].values
        ax.loglog(scales, np.maximum(gaps, 1e-5), fmt, color=col, lw=1.8, ms=5.5, label=solver)
        # Transparently mark any non-convex point where solver achieved a strictly lower Phi than L-BFGS-B
        for sc, gp in zip(scales, gaps):
            if gp < -1e-4:
                ax.plot([sc], [1e-5], marker="*", ms=11, color="gold", mec="k", zorder=10)
                ax.annotate(
                    f"{gp:.2f}% (< L-BFGS-B)", xy=(sc, 1e-5), xytext=(sc * 1.4, 3e-5),
                    fontsize=7.2, fontweight="bold", color="#1b9e77",
                    arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=0.8),
                )
    ax.axvline(1.0, color="k", ls=":", lw=1.1, label="Morozov (s = 1)")
    ax.set_xlabel(r"Regularization scaling factor $s$  ($\lambda = s\,\lambda_{\mathrm{Morozov}}$)")
    ax.set_ylabel("Excess objective gap vs L-BFGS-B (%, floor $10^{-5}$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.set_title(title)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ert_section(ert_res, save_path: str, vmin: float = 2.0, vmax: float = 120.0):
    """Publication-grade 2D ERT section with topography, log-sensitivity DOI mask, and 1:1 fit plot."""
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, constrained_layout=True)

    x_e, z_d = ert_res.x_core, ert_res.z_depth
    elev_nodes = np.interp(x_e, ert_res.topo_x, ert_res.topo_z)
    XX = np.broadcast_to(x_e[None, :], (len(z_d), len(x_e)))
    ZZ_elev = elev_nodes[None, :] - z_d[:, None]

    log_sens = np.log10(np.maximum(ert_res.sens_2d, 1e-6))
    alpha_mask = np.clip((log_sens - (-3.3)) / ((-1.8) - (-3.3)), 0.08, 1.0)

    im = ax1.pcolormesh(XX, ZZ_elev, ert_res.rho_2d, cmap="viridis_r", norm=LogNorm(vmin=vmin, vmax=vmax), shading="flat", alpha=alpha_mask)
    ax1.plot(x_e, elev_nodes, "k-", lw=1.5)
    ax1.set_ylabel("Elevation (m a.s.l.)")
    ax1.set_xlabel("Distance along ERT profile (m)")
    ax1.set_title(
        f"{ert_res.title} — 2.5D Non-Linear Gauss-Newton Re-Inversion\n"
        f"(Robust Inlier RMS = {ert_res.rms_robust_pct:.1f}% | All-Data RMS = {ert_res.rms_all_pct:.1f}% | "
        f"Downweighted Outliers = {ert_res.n_outliers_downweighted})"
    )
    cb = fig.colorbar(im, ax=ax1, pad=0.015, label=r"Resistivity ($\Omega\cdot$m)")
    cb.set_ticks([2, 5, 10, 20, 40, 80, 120])
    cb.set_ticklabels(["2", "5", "10", "20", "40", "80", "120"])
    ax1.grid(True, alpha=0.25)

    ax2.loglog(ert_res.rho_a_obs, ert_res.rho_a_pred, ".", color="#1f5aa6", alpha=0.6, ms=4)
    lo = min(ert_res.rho_a_obs.min(), ert_res.rho_a_pred.min()) * 0.85
    hi = max(ert_res.rho_a_obs.max(), ert_res.rho_a_pred.max()) * 1.15
    ax2.loglog([lo, hi], [lo, hi], "k--", lw=1.2, label="1:1 Exact Fit")
    ax2.set_xlabel(r"Observed $\rho_a$ ($\Omega\cdot$m)")
    ax2.set_ylabel(r"Predicted $\rho_a$ ($\Omega\cdot$m)")
    ax2.set_title("Apparent Resistivity Data Fit (Non-Linear 2.5D FEM)")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.25)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
