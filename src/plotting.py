"""Publication-quality visualization utilities for 2D gravity-magnetic inversions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from .forward import Grid2D

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def add_true_outline(ax: plt.Axes, true_2d: np.ndarray, grid: Grid2D, color: str = "black", lw: float = 1.7) -> None:
    """Draw crisp boundary edges where adjacent cells in true_2d differ."""
    nz, nx = grid.shape
    dx_km, dz_km = grid.dx / 1000.0, grid.dz / 1000.0
    x0_km, z0_km = grid.x_origin / 1000.0, grid.z_origin / 1000.0
    segs = []
    tol = 1.0e-9
    for i in range(nz):
        for j in range(nx - 1):
            if abs(true_2d[i, j] - true_2d[i, j + 1]) > tol:
                x = x0_km + (j + 1) * dx_km
                segs.append([(x, z0_km + i * dz_km), (x, z0_km + (i + 1) * dz_km)])
    for i in range(nz - 1):
        for j in range(nx):
            if abs(true_2d[i, j] - true_2d[i + 1, j]) > tol:
                z = z0_km + (i + 1) * dz_km
                segs.append([(x0_km + j * dx_km, z), (x0_km + (j + 1) * dx_km, z)])
    if segs:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, linestyles="-"))


def plot_scenario_comparison(
    grid: Grid2D,
    x_obs: np.ndarray,
    dg_obs: np.ndarray,
    dm_obs: np.ndarray,
    rho_true: np.ndarray,
    sus_true: np.ndarray,
    models: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]],
    allow_negative: bool,
    suptitle: str,
    out_path: Path,
) -> None:
    """Create multi-row comparison figure: data fit + true + all inverted models.

    Each item in `models` is (label, rho_est, sus_est, dg_calc, dm_calc, metrics_dict).
    """
    xm, zm = grid.meshgrid_edges()
    x_km = x_obs / 1000.0
    n_rows = 2 + len(models)  # row 0: data fit, row 1: true model, rows 2+: methods

    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(12.8, 2.55 * n_rows + 0.9),
        gridspec_kw={"height_ratios": [1.15] + [1.0] * (n_rows - 1)},
    )

    # Color limits & colormaps
    if allow_negative:
        cmap_rho = "RdBu_r"
        cmap_sus = "RdBu_r"
        rmax = max(float(np.max(np.abs(rho_true))) * 1.15, 0.1)
        smax = max(float(np.max(np.abs(sus_true))) * 1.15, 0.01)
        rvmin, rvmax = -rmax, rmax
        svmin, svmax = -smax, smax
        outline_col = "black"
    else:
        cmap_rho = "turbo"
        cmap_sus = "turbo"
        rvmin, rvmax = 0.0, float(np.max(rho_true)) * 1.1
        svmin, svmax = 0.0, float(np.max(sus_true)) * 1.1
        outline_col = "white"

    # Row 0: Observed & Calculated Data Curves
    colors = ["#6c757d", "#e76f51", "#2a9d8f", "#1d3557", "#9b5de5"]
    styles = [":", "-.", "--", "-", "--"]
    ax_dg, ax_dm = axes[0, 0], axes[0, 1]
    ax_dg.plot(x_km, dg_obs, "o", ms=3.8, mfc="none", mec="#111111", lw=1.0, label="Observed (noisy)")
    ax_dm.plot(x_km, dm_obs, "o", ms=3.8, mfc="none", mec="#111111", lw=1.0, label="Observed (noisy)")

    for idx, (lab, _, _, dgc, dmc, met) in enumerate(models):
        col = colors[idx % len(colors)]
        ls = styles[idx % len(styles)]
        lw = 2.1 if ("Proposed" in lab or "AdamW (Joint)" in lab) else 1.45
        ax_dg.plot(x_km, dgc, ls, color=col, lw=lw, label=f"{lab} (nRMS={met['nrms_g']:.2f})")
        ax_dm.plot(x_km, dmc, ls, color=col, lw=lw, label=f"{lab} (nRMS={met['nrms_m']:.2f})")

    ax_dg.set_title("Gravity Anomaly Data Fit")
    ax_dg.set_ylabel("Δg (mGal)")
    ax_dg.grid(True, ls="--", alpha=0.35)
    ax_dg.legend(loc="best", framealpha=0.88, ncol=1)
    ax_dg.set_xlim(grid.x_edges[0] / 1000.0, grid.x_edges[-1] / 1000.0)

    ax_dm.set_title("Total Magnetic Intensity (TMI) Data Fit")
    ax_dm.set_ylabel("ΔT (nT)")
    ax_dm.grid(True, ls="--", alpha=0.35)
    ax_dm.legend(loc="best", framealpha=0.88, ncol=1)
    ax_dm.set_xlim(grid.x_edges[0] / 1000.0, grid.x_edges[-1] / 1000.0)

    # Row 1: True Models
    im_r = axes[1, 0].pcolormesh(xm / 1000.0, zm / 1000.0, rho_true, cmap=cmap_rho, vmin=rvmin, vmax=rvmax, shading="flat")
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("True Density Contrast Model (Δρ)")
    axes[1, 0].set_ylabel("Depth (km)")
    add_true_outline(axes[1, 0], rho_true, grid, color="black", lw=1.1)

    im_s = axes[1, 1].pcolormesh(xm / 1000.0, zm / 1000.0, sus_true, cmap=cmap_sus, vmin=svmin, vmax=svmax, shading="flat")
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("True Magnetic Susceptibility Model (Δχ)")
    axes[1, 1].set_ylabel("Depth (km)")
    add_true_outline(axes[1, 1], sus_true, grid, color="black", lw=1.1)

    # Rows 2+: Inverted Models
    for idx, (lab, rho_e, sus_e, _, _, met) in enumerate(models):
        r = idx + 2
        axes[r, 0].pcolormesh(xm / 1000.0, zm / 1000.0, rho_e, cmap=cmap_rho, vmin=rvmin, vmax=rvmax, shading="flat")
        add_true_outline(axes[r, 0], rho_true, grid, color=outline_col, lw=1.4)
        axes[r, 0].invert_yaxis()
        axes[r, 0].set_ylabel("Depth (km)")
        axes[r, 0].set_title(
            f"{lab} — Density | r={met['corr_rho']:.3f}, IoU={met['iou_rho']:.2f}, t={met['runtime_s']:.2f}s"
        )

        axes[r, 1].pcolormesh(xm / 1000.0, zm / 1000.0, sus_e, cmap=cmap_sus, vmin=svmin, vmax=svmax, shading="flat")
        add_true_outline(axes[r, 1], sus_true, grid, color=outline_col, lw=1.4)
        axes[r, 1].invert_yaxis()
        axes[r, 1].set_ylabel("Depth (km)")
        axes[r, 1].set_title(
            f"{lab} — Susceptibility | r={met['corr_sus']:.3f}, IoU={met['iou_sus']:.2f}, ||t||={met['cg_norm']:.3f}"
        )

    axes[-1, 0].set_xlabel("Distance (km)")
    axes[-1, 1].set_xlabel("Distance (km)")

    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])

    # Shared bottom colorbars
    cbar_ax_r = fig.add_axes([0.08, 0.015, 0.38, 0.014])
    cbar_ax_s = fig.add_axes([0.56, 0.015, 0.38, 0.014])
    fig.colorbar(im_r, cax=cbar_ax_r, orientation="horizontal", label="Density contrast Δρ (g/cm³)")
    fig.colorbar(im_s, cax=cbar_ax_s, orientation="horizontal", label="Susceptibility contrast Δχ (SI)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_convergence_and_crossplot(
    hist_adamw: Dict[str, List[float]],
    hist_adam: Dict[str, List[float]],
    rho_true: np.ndarray,
    sus_true: np.ndarray,
    rho_single: np.ndarray,
    sus_single: np.ndarray,
    rho_joint: np.ndarray,
    sus_joint: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Plot (a) nRMS convergence, (b) cross-gradient norm drop, (c) property cross-plot."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8))

    # (a) Data misfit convergence
    ax = axes[0]
    ax.plot(hist_adamw["nrms_g"], "-", color="#1d3557", lw=2.0, label="Weighted-AdamW: Grav")
    ax.plot(hist_adamw["nrms_m"], "--", color="#457b9d", lw=2.0, label="Weighted-AdamW: Mag")
    ax.plot(hist_adam["nrms_g"], "-", color="#e76f51", lw=1.3, alpha=0.8, label="Grad-Precond ADAM: Grav")
    ax.plot(hist_adam["nrms_m"], "--", color="#f4a261", lw=1.3, alpha=0.8, label="Grad-Precond ADAM: Mag")
    ax.axhline(1.0, color="#333333", ls=":", lw=1.2, label="Target noise level (nRMS = 1)")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Noise-normalized RMS misfit")
    ax.set_title("(a) Data Misfit Convergence")
    ax.grid(True, which="both", ls="--", alpha=0.3)
    ax.legend(loc="best", fontsize=7.5)

    # (b) Cross-gradient norm convergence
    ax = axes[1]
    ax.plot(hist_adamw["cg_norm"], "-", color="#1d3557", lw=2.0, label="Weighted-AdamW (Joint)")
    ax.plot(hist_adam["cg_norm"], "-", color="#e76f51", lw=1.5, label="Grad-Precond ADAM (Joint)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"$\|\mathbf{t}(\bar{\rho}, \bar{\chi})\|_2$")
    ax.set_title("(b) Cross-Gradient Coupling Norm")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="best")

    # (c) Petrophysical cross-plot (rho vs chi)
    ax = axes[2]
    ax.scatter(rho_single.ravel(), sus_single.ravel(), s=10, alpha=0.35, color="#8d99ae", label="Single AdamW")
    ax.scatter(rho_joint.ravel(), sus_joint.ravel(), s=12, alpha=0.55, color="#1d3557", label="Joint Weighted-AdamW")
    uniq = np.unique(np.column_stack([rho_true.ravel(), sus_true.ravel()]), axis=0)
    ax.scatter(uniq[:, 0], uniq[:, 1], s=130, marker="*", color="#e63946", edgecolor="black", lw=0.7, zorder=5, label="True rock units")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlabel("Density contrast Δρ (g/cm³)")
    ax.set_ylabel("Susceptibility contrast Δχ (SI)")
    ax.set_title("(c) Recovered Property Cross-Plot")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="best", fontsize=7.8)

    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_scale_invariance_diagnostic(
    grid: Grid2D,
    rho_true: np.ndarray,
    rho_adam_naive: np.ndarray,
    rho_adamw_weighted: np.ndarray,
    out_path: Path,
) -> None:
    """Visual proof of ADAM's diagonal gradient-preconditioner scale cancellation vs u=Wm."""
    xm, zm = grid.meshgrid_edges()
    vmax = float(np.max(rho_true)) * 1.1
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.1))

    panels = [
        (rho_true, "True Model (Single Prism)"),
        (rho_adam_naive, "Naive Grad-Precond ADAM\n(P·∇Φ inside ADAM → P cancels!)"),
        (rho_adamw_weighted, "Proposed Model-Space AdamW\n(u = W·m → true depth balance)"),
    ]
    for ax, (data, ttl) in zip(axes, panels):
        im = ax.pcolormesh(xm / 1000.0, zm / 1000.0, data, cmap="turbo", vmin=0.0, vmax=vmax, shading="flat")
        add_true_outline(ax, rho_true, grid, color="white", lw=1.4)
        ax.invert_yaxis()
        ax.set_title(ttl)
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Depth (km)")

    fig.tight_layout(rect=[0, 0, 0.93, 1])
    cax = fig.add_axes([0.945, 0.17, 0.015, 0.68])
    fig.colorbar(im, cax=cax, label="Δρ (g/cm³)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_benchmark_summary_bars(rows: List[Dict], out_path: Path) -> None:
    """Grouped bar chart summarizing Pearson r, cross-gradient norm, and runtime."""
    # Filter key methods across scenarios
    scenarios = list(dict.fromkeys((r["scenario"], r["inc_deg"]) for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lookup = {(r["scenario"], r["inc_deg"], r["method"]): r for r in rows}

    short_map = {
        "model1_single": "M1 (1-Blk)",
        "model2_two_prisms": "M2 (2-Blk)",
        "model3_three_mixed": "M3 (3-Blk)",
        "model4_partial": "M4 (Leak)",
    }
    labels = [
        f"{short_map.get(sc, sc)}\nI={inc:+.0f}°"
        for sc, inc in scenarios
    ]
    x = np.arange(len(scenarios))
    w = 0.78 / max(len(methods), 1)
    palette = ["#6c757d", "#e76f51", "#2a9d8f", "#1d3557", "#9b5de5"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    for i, m in enumerate(methods):
        offset = (i - 0.5 * (len(methods) - 1)) * w
        col = palette[i % len(palette)]
        mean_r = [
            0.5 * (lookup[(sc, inc, m)]["corr_rho"] + lookup[(sc, inc, m)]["corr_sus"])
            for sc, inc in scenarios
        ]
        cg_vals = [lookup[(sc, inc, m)]["cg_norm"] for sc, inc in scenarios]
        times = [lookup[(sc, inc, m)]["runtime_s"] for sc, inc in scenarios]

        axes[0].bar(x + offset, mean_r, w, label=m, color=col)
        axes[1].bar(x + offset, cg_vals, w, label=m, color=col)
        axes[2].bar(x + offset, times, w, label=m, color=col)

    axes[0].set_title(r"(a) Mean Model Correlation $(r_\rho + r_\chi)\,/\,2$")
    axes[0].set_ylabel("Pearson r (higher = better)")
    axes[0].set_ylim(0, 1.05)

    axes[1].set_title(r"(b) Structural Disagreement $\|\mathbf{t}\|_2$")
    axes[1].set_ylabel(r"Cross-gradient norm $\|\mathbf{t}\|_2$ (lower = aligned)")

    axes[2].set_title("(c) Computation Time (log scale)")
    axes[2].set_ylabel("Runtime (seconds)")
    axes[2].set_yscale("log")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.grid(True, axis="y", ls="--", alpha=0.35)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=len(methods), bbox_to_anchor=(0.5, 1.06), frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
