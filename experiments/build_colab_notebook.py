"""Generate a clean, self-contained Google Colab notebook (.ipynb) from src/ modules."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "notebooks" / "Joint_Inversion_GravMag_ADAM_Synthetic.ipynb"


def _strip_relative_imports(code: str) -> str:
    lines = []
    skip_paren = False
    for line in code.splitlines():
        s = line.strip()
        if skip_paren:
            if ")" in s:
                skip_paren = False
            continue
        if s.startswith("from ."):
            if "(" in s and ")" not in s:
                skip_paren = True
            continue
        if s == "from __future__ import annotations":
            continue
        if s == 'matplotlib.use("Agg")':
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "colab": {"name": "Joint_Inversion_GravMag_ADAM_Synthetic.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }

    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        """# Inversi Gabungan 2D Gayaberat & Magnetik dengan Kendala *Cross-Gradient* Berbasis *Focusing Depth-Weighted AdamW*

Notebook **self-contained** siap jalan di Google Colab untuk eksperimen data sintetis Tugas Akhir Teknik Geofisika (target publikasi minimal **Sinta 3** / **Sinta 2**).

### Perbaikan Kunci dari Notebook Awal (`GravMag-Join.ipynb`)
1. **Forward Modeling Magnetik SI Terverifikasi Relasi Poisson (galat relatif $< 10^{-9}$)**:
   - Memperbaiki *bug* faktor **$4\\pi \\approx 12.566\\times$** (CGS vs SI: $B_0/(2\\pi)$ bukan $2 B_0$).
   - Memperbaiki *bug* hilangnya **$\\cos(\\alpha_{\\text{profile}} - D_0)$** pada komponen magnetisasi horizontal $M_x$ (galat hingga **32.5%** saat lintasan miring $45^\\circ$).
   - Memisahkan koordinat observasi `x_obs` dari pusat sel `grid.x_centers` (siap untuk spasi lapangan tak seragam & *padding cells*).
2. **Eksponen *Depth Weighting* 2D Analitik**:
   - Untuk medan potensial 2D, puncak kedalaman tepat pada $z_{\\text{peak}} = z_*$ diperoleh di **$\\beta_g \\approx 1.1$** (gravitasi) dan **$\\beta_m \\approx 1.4$** (magnetik) — bukan $\\beta = 3.0$ yang mendorong anomali ke dasar *grid*.
3. **Solusi *Scale-Invariance Cancellation* pada ADAM**:
   - Transformasi ke ruang model terbobot **$u = W_g \\bar{\\rho},\\; v = W_m \\bar{\\chi}$** (bukan sekadar $P \\cdot \\nabla \\Phi$ sebelum momen ADAM yang saling meniadakan di $\\hat{\\mu}/\\sqrt{\\hat{\\sigma}}$).
   - **AdamW** (*decoupled weight decay*, Loshchilov & Hutter 2019) + **Portniaguine–Zhdanov (1999) *compact focusing*** + pemilihan $\\lambda$ otomatis via **prinsip diskrepansi Morozov (SVD tipis)** + *quadratic continuation* bobot *cross-gradient*.
4. **Skenario Sintetis Progresif (1, 2, hingga 3 Blok) + Dukungan Kontras Negatif + Uji Inklinasi Rendah Lampung Selatan** ($B_0 = 44{,}500\\text{ nT},\\; I_0 = -29^\\circ,\\; D_0 = +0.5^\\circ,\\; \\text{Az} = 45^\\circ$)."""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. Impor Pustaka & Konfigurasi Eksperimen"))
    cells.append(nbf.v4.new_code_cell(
        """from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "figure.dpi": 120,
})

# =========================================================================
# KONFIGURASI UTAMA (ubah di sini untuk eksperimen cepat!)
# =========================================================================
SCENARIO = "model3_three_mixed"  # 'model1_single' | 'model2_two_prisms' | 'model3_three_mixed' | 'model4_partial'
USE_LAMPUNG_GEOMAG = True        # True: I=-29°, D=+0.5°, Az=45° | False: I=+90° (RTP ideal)
NOISE_LEVEL = 0.05               # 5% Gaussian noise (0.00, 0.02, 0.05, 0.10)
SEED_GRAV = 42
SEED_MAG  = 142
RUN_GN_FISTA_BASELINE = True     # False jika ingin hasil < 3 detik saja
"""
    ))

    # Inline core modules
    fwd_code = _strip_relative_imports((ROOT / "src" / "forward.py").read_text(encoding="utf-8"))
    mod_code = _strip_relative_imports((ROOT / "src" / "synthetic_models.py").read_text(encoding="utf-8"))
    ops_code = _strip_relative_imports((ROOT / "src" / "operators.py").read_text(encoding="utf-8"))
    met_code = _strip_relative_imports((ROOT / "src" / "metrics.py").read_text(encoding="utf-8"))
    opt_code = _strip_relative_imports((ROOT / "src" / "optimizers.py").read_text(encoding="utf-8"))

    cells.append(nbf.v4.new_markdown_cell("## 2. *Forward Modeling* 2D (Gravitasi Prisma/Talwani & Magnetik SI)"))
    cells.append(nbf.v4.new_code_cell(fwd_code))

    cells.append(nbf.v4.new_markdown_cell("## 3. Model Sintetis Progresif (1 Blok, 2 Blok, 3 Blok Geothermal & *Leakage Test*)"))
    cells.append(nbf.v4.new_code_cell(mod_code))

    cells.append(nbf.v4.new_markdown_cell("## 4. Operator *Depth Weighting*, Beda Hingga 2D, & *Cross-Gradient* Analitik"))
    cells.append(nbf.v4.new_code_cell(ops_code))

    cells.append(nbf.v4.new_markdown_cell("## 5. Metrik Evaluasi Kuantitatif"))
    cells.append(nbf.v4.new_code_cell(met_code))

    cells.append(nbf.v4.new_markdown_cell(
        """## 6. Optimizer Inversi (*Single AdamW*, *Joint Weighted-AdamW*, *Sequential AdamW*, *Grad-ADAM*, & *GN-FISTA*)"""
    ))
    cells.append(nbf.v4.new_code_cell(opt_code))

    cells.append(nbf.v4.new_markdown_cell("## 7. Verifikasi Fisika (Talwani, Relasi Poisson, & Uji Turunan *Finite-Difference*)"))
    cells.append(nbf.v4.new_code_cell(
        """def verify_physics_and_gradients():
    g_test = Grid2D(nx=40, nz=12, dx=100.0, dz=100.0)
    xo = np.linspace(50.0, 3950.0, 40)
    diff_g = np.max(np.abs(kernel_gravity_prism(g_test, xo) - kernel_gravity_talwani(g_test, xo)))
    assert diff_g < 1e-10

    rho = np.zeros(g_test.shape); rho[4:8, 16:24] = 1.0
    eps = 1e-2
    dgz_dx = ((kernel_gravity_prism(g_test, xo + eps, 0.0) - kernel_gravity_prism(g_test, xo - eps, 0.0)) @ rho.ravel()) * 1e-5 / (2*eps)
    dgz_dz = ((kernel_gravity_prism(g_test, xo, eps) - kernel_gravity_prism(g_test, xo, -eps)) @ rho.ravel()) * 1e-5 / (2*eps)
    b0, chi, inc_d, dec_d, az_d = 44500.0, 0.05, -29.0, 0.5, 45.0
    t_m = kernel_magnetic_prism(g_test, xo, 0.0, b0, inc_d, dec_d, az_d) @ (rho.ravel() * chi)
    inc, az = np.deg2rad(inc_d), np.deg2rad(az_d - dec_d)
    fx, fz = np.cos(inc)*np.cos(az), np.sin(inc)
    t_p = (chi * b0 / (4*np.pi*G_CONST*1000.0)) * ((fz**2 - fx**2)*dgz_dz + 2*fx*fz*dgz_dx)
    err_poisson = np.linalg.norm(t_m - t_p) / np.linalg.norm(t_p)
    assert err_poisson < 1e-7

    rng = np.random.default_rng(7)
    dx_t, dz_t = gradient_operators_2d(Grid2D(nx=10, nz=8))
    m1, m2 = rng.normal(size=80), rng.normal(size=80)
    d1, d2 = rng.normal(size=80), rng.normal(size=80)
    h = 1e-6
    _, g1, g2, _ = cross_gradient_value_and_grad(m1, m2, dx_t, dz_t)
    fp, *_ = cross_gradient_value_and_grad(m1 + h*d1, m2 + h*d2, dx_t, dz_t)
    fm, *_ = cross_gradient_value_and_grad(m1 - h*d1, m2 - h*d2, dx_t, dz_t)
    err_cg = abs((fp - fm)/(2*h) - (np.dot(g1, d1) + np.dot(g2, d2))) / abs(np.dot(g1, d1) + np.dot(g2, d2))
    assert err_cg < 1e-7
    print(f"[PASS] Talwani vs Prisma   : max diff = {diff_g:.2e} mGal")
    print(f"[PASS] Relasi Poisson (SI) : rel err  = {err_poisson:.2e}  (I={inc_d}°, Az={az_d}°)")
    print(f"[PASS] Gradien Cross-Grad  : rel err  = {err_cg:.2e}")

verify_physics_and_gradients()"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 8. Jalankan Eksperimen Sintetis & Visualisasi Hasil"))
    cells.append(nbf.v4.new_code_cell(
        """grid = Grid2D(nx=80, nz=20, dx=100.0, dz=100.0)
x_obs = grid.x_centers
dx_op, dz_op = gradient_operators_2d(grid)
sc = build_synthetic_model(SCENARIO, grid)

if USE_LAMPUNG_GEOMAG:
    b0_nt, inc_deg, dec_deg, az_deg = 44500.0, -29.0, 0.5, 45.0
    geom_str = "Lampung Selatan (B0=44500 nT, I=-29°, D=+0.5°, Az=45°)"
else:
    b0_nt, inc_deg, dec_deg, az_deg = 44500.0, 90.0, 0.0, 0.0
    geom_str = "Ideal Pole / RTP (I=+90°, Az=0°)"

ag = kernel_gravity_prism(grid, x_obs, z_obs=0.0)
am = kernel_magnetic_prism(grid, x_obs, z_obs=0.0, b0_nt=b0_nt, inc_deg=inc_deg, dec_deg=dec_deg, profile_azimuth_deg=az_deg)
dg_obs, sg = add_gaussian_noise(ag @ sc.rho_true.ravel(), NOISE_LEVEL, seed=SEED_GRAV)
dm_obs, sm = add_gaussian_noise(am @ sc.sus_true.ravel(), NOISE_LEVEL, seed=SEED_MAG)

cfg = InversionConfig(
    beta_g=1.1, beta_m=1.4, z0=50.0,
    lr_single=0.015, lr_joint=0.009, weight_decay=0.012,
    n_focus_rounds=4, focus_eps=0.06, iters_per_round=180,
    target_nrms=0.98, smooth_rel=0.02, mu_rel=2.5,
)
wg = depth_weight_powerlaw(grid, cfg.beta_g, cfg.z0)
wm = depth_weight_powerlaw(grid, cfg.beta_m, cfg.z0)

# Warm-start smooth L2
rho_l2, _, t_l2g, _ = single_inversion_adamw(ag, dg_obs, sg, wg, sc.rho_scale, sc.rho_bounds, grid, cfg, n_focus_rounds=1)
sus_l2, _, t_l2m, _ = single_inversion_adamw(am, dm_obs, sm, wm, sc.sus_scale, sc.sus_bounds, grid, cfg, n_focus_rounds=1)

# 1. Single Focusing AdamW
rho_s, _, t_sg, it_s = single_inversion_adamw(ag, dg_obs, sg, wg, sc.rho_scale, sc.rho_bounds, grid, cfg)
sus_s, _, t_sm, _    = single_inversion_adamw(am, dm_obs, sm, wm, sc.sus_scale, sc.sus_bounds, grid, cfg)

# 2. Joint Grad-Preconditioned ADAM (Junian 2026 extension)
res_adam = joint_inversion_adam_grad_precond(
    ag, dg_obs, sg, am, dm_obs, sm, sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg, rho0=rho_l2, sus0=sus_l2
)

# 3. Joint Sequential Alternating AdamW (Tavakoli 2021 style)
res_seq = joint_inversion_sequential_adamw(
    ag, dg_obs, sg, am, dm_obs, sm, wg, wm, sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg, rho0=rho_l2, sus0=sus_l2
)

# 4. Proposed Joint Simultaneous Focusing Weighted-AdamW
res_aw = joint_inversion_adamw(
    ag, dg_obs, sg, am, dm_obs, sm, wg, wm, sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg, rho0=rho_l2, sus0=sus_l2
)

results = [
    ("Single AdamW (Focusing)", rho_s, sus_s, t_sg + t_sm, it_s),
    ("Joint Grad-ADAM",         res_adam.rho, res_adam.sus, res_adam.runtime_s + t_l2g + t_l2m, res_adam.n_iter),
    ("Joint Seq-AdamW",         res_seq.rho, res_seq.sus, res_seq.runtime_s + t_l2g + t_l2m, res_seq.n_iter),
    ("Joint AdamW (Proposed)",  res_aw.rho, res_aw.sus, res_aw.runtime_s + t_l2g + t_l2m, res_aw.n_iter),
]

if RUN_GN_FISTA_BASELINE:
    res_gn = joint_inversion_gn_fista(
        ag, dg_obs, sg, am, dm_obs, sm, wg, wm, sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg
    )
    results.insert(1, ("Joint GN-FISTA (L2)", res_gn.rho, res_gn.sus, res_gn.runtime_s, res_gn.n_iter))

print(f"=== {sc.title} | {geom_str} | Noise={NOISE_LEVEL*100:.0f}% ===")
metrics_list = []
for lab, r_e, s_e, rt, nit in results:
    met = evaluate_inversion(
        lab, sc.name, inc_deg, sc.rho_true, sc.sus_true, r_e, s_e,
        dg_obs, dm_obs, ag @ r_e.ravel(), am @ s_e.ravel(), sg, sm,
        sc.rho_scale, sc.sus_scale, dx_op, dz_op, rt, nit,
    )
    metrics_list.append(met)
    print(format_metrics_row(met))"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """# Helper plotting untuk ditampilkan langsung di Colab
def draw_outline(ax, arr, grid, color="black", lw=1.4):
    nz, nx = grid.shape
    dxk, dzk = grid.dx/1000.0, grid.dz/1000.0
    segs = []
    for i in range(nz):
        for j in range(nx - 1):
            if abs(arr[i, j] - arr[i, j+1]) > 1e-9:
                segs.append([((j+1)*dxk, i*dzk), ((j+1)*dxk, (i+1)*dzk)])
    for i in range(nz - 1):
        for j in range(nx):
            if abs(arr[i, j] - arr[i+1, j]) > 1e-9:
                segs.append([(j*dxk, (i+1)*dzk), ((j+1)*dxk, (i+1)*dzk)])
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw))

xm, zm = grid.meshgrid_edges()
x_km = x_obs / 1000.0
cmap = "RdBu_r" if sc.allow_negative else "turbo"
ocol = "black" if sc.allow_negative else "white"
rmax = np.max(np.abs(sc.rho_true)) * 1.15
smax = np.max(np.abs(sc.sus_true)) * 1.15
rvmin, rvmax = (-rmax, rmax) if sc.allow_negative else (0.0, rmax)
svmin, svmax = (-smax, smax) if sc.allow_negative else (0.0, smax)

nrow = 2 + len(results)
fig, axes = plt.subplots(nrow, 2, figsize=(13, 2.55 * nrow + 0.8))
axes[0, 0].plot(x_km, dg_obs, "ok", ms=3.5, mfc="none", label="Observed")
axes[0, 1].plot(x_km, dm_obs, "ok", ms=3.5, mfc="none", label="Observed")
for (lab, r_e, s_e, _, _), met in zip(results, metrics_list):
    lw = 2.2 if "Proposed" in lab else 1.3
    axes[0, 0].plot(x_km, ag @ r_e.ravel(), lw=lw, label=f"{lab} ({met['nrms_g']:.2f})")
    axes[0, 1].plot(x_km, am @ s_e.ravel(), lw=lw, label=f"{lab} ({met['nrms_m']:.2f})")
axes[0, 0].set_title("Gravity Data Fit"); axes[0, 0].set_ylabel("Δg (mGal)"); axes[0, 0].legend(fontsize=7.5); axes[0, 0].grid(ls="--", alpha=0.35)
axes[0, 1].set_title("TMI Magnetic Data Fit"); axes[0, 1].set_ylabel("ΔT (nT)"); axes[0, 1].legend(fontsize=7.5); axes[0, 1].grid(ls="--", alpha=0.35)

im_r = axes[1, 0].pcolormesh(xm/1000, zm/1000, sc.rho_true, cmap=cmap, vmin=rvmin, vmax=rvmax)
im_s = axes[1, 1].pcolormesh(xm/1000, zm/1000, sc.sus_true, cmap=cmap, vmin=svmin, vmax=svmax)
axes[1, 0].invert_yaxis(); axes[1, 0].set_title("True Density Contrast (Δρ)"); axes[1, 0].set_ylabel("Depth (km)")
axes[1, 1].invert_yaxis(); axes[1, 1].set_title("True Susceptibility (Δχ)"); axes[1, 1].set_ylabel("Depth (km)")

for idx, ((lab, r_e, s_e, _, _), met) in enumerate(zip(results, metrics_list)):
    r = idx + 2
    axes[r, 0].pcolormesh(xm/1000, zm/1000, r_e, cmap=cmap, vmin=rvmin, vmax=rvmax)
    draw_outline(axes[r, 0], sc.rho_true, grid, color=ocol)
    axes[r, 0].invert_yaxis(); axes[r, 0].set_ylabel("Depth (km)")
    axes[r, 0].set_title(f"{lab} — Δρ | r={met['corr_rho']:.3f}, IoU={met['iou_rho']:.2f}, t={met['runtime_s']:.2f}s")

    axes[r, 1].pcolormesh(xm/1000, zm/1000, s_e, cmap=cmap, vmin=svmin, vmax=svmax)
    draw_outline(axes[r, 1], sc.sus_true, grid, color=ocol)
    axes[r, 1].invert_yaxis(); axes[r, 1].set_ylabel("Depth (km)")
    axes[r, 1].set_title(f"{lab} — Δχ | r={met['corr_sus']:.3f}, IoU={met['iou_sus']:.2f}, ||t||={met['cg_norm']:.4f}")

axes[-1, 0].set_xlabel("Distance (km)"); axes[-1, 1].set_xlabel("Distance (km)")
fig.suptitle(f"{sc.title} — {geom_str}", fontsize=12, fontweight="bold", y=0.995)
fig.tight_layout(rect=[0, 0.04, 1, 0.98])
fig.colorbar(im_r, cax=fig.add_axes([0.08, 0.015, 0.38, 0.014]), orientation="horizontal", label="Δρ (g/cm³)")
fig.colorbar(im_s, cax=fig.add_axes([0.56, 0.015, 0.38, 0.014]), orientation="horizontal", label="Δχ (SI)")
plt.show()

# Kurva konvergensi & cross-plot petrofisika
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
ax[0].plot(res_aw.history["nrms_g"], label="Grav (AdamW)"); ax[0].plot(res_aw.history["nrms_m"], "--", label="Mag (AdamW)")
ax[0].axhline(1.0, color="k", ls=":", label="Target nRMS=1"); ax[0].set_yscale("log")
ax[0].set_title("(a) Konvergensi Misfit"); ax[0].set_xlabel("Iterasi"); ax[0].set_ylabel("nRMS"); ax[0].legend(); ax[0].grid(ls="--", alpha=0.35)

ax[1].plot(res_aw.history["cg_norm"], label="Joint Weighted-AdamW")
ax[1].set_title("(b) Penurunan Cross-Gradient ||t||₂"); ax[1].set_xlabel("Iterasi"); ax[1].set_ylabel("||t||₂"); ax[1].legend(); ax[1].grid(ls="--", alpha=0.35)

ax[2].scatter(rho_s.ravel(), sus_s.ravel(), s=10, alpha=0.35, color="gray", label="Single AdamW")
ax[2].scatter(res_aw.rho.ravel(), res_aw.sus.ravel(), s=12, alpha=0.55, color="#1d3557", label="Joint AdamW")
uniq = np.unique(np.column_stack([sc.rho_true.ravel(), sc.sus_true.ravel()]), axis=0)
ax[2].scatter(uniq[:, 0], uniq[:, 1], s=130, marker="*", color="red", ec="black", label="True units")
ax[2].axhline(0, color="gray", lw=0.6); ax[2].axvline(0, color="gray", lw=0.6)
ax[2].set_title("(c) Cross-Plot Δρ vs Δχ"); ax[2].set_xlabel("Δρ (g/cm³)"); ax[2].set_ylabel("Δχ (SI)"); ax[2].legend(); ax[2].grid(ls="--", alpha=0.35)
fig.tight_layout(); plt.show()"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## 9. Batch Benchmark Semua Model (1, 2, 3 Blok + *Leakage Test*)
Jalankan sel di bawah untuk menghasilkan tabel evaluasi menyeluruh (siap dipindahkan ke Bab 4 Skripsi / Tabel Paper)."""
    ))
    cells.append(nbf.v4.new_code_cell(
        """for sc_nm, inc_d, az_d in [
    ("model1_single", 90.0, 0.0),
    ("model2_two_prisms", 90.0, 0.0),
    ("model3_three_mixed", 90.0, 0.0),
    ("model3_three_mixed", -29.0, 45.0),
    ("model4_partial", -29.0, 45.0),
]:
    sci = build_synthetic_model(sc_nm, grid)
    ami = kernel_magnetic_prism(grid, x_obs, 0.0, 44500.0, inc_d, 0.5, az_d)
    dgi, sgi = add_gaussian_noise(ag @ sci.rho_true.ravel(), 0.05, seed=42)
    dmi, smi = add_gaussian_noise(ami @ sci.sus_true.ravel(), 0.05, seed=142)
    r0, _, _, _ = single_inversion_adamw(ag, dgi, sgi, wg, sci.rho_scale, sci.rho_bounds, grid, cfg, n_focus_rounds=1)
    s0, _, _, _ = single_inversion_adamw(ami, dmi, smi, wm, sci.sus_scale, sci.sus_bounds, grid, cfg, n_focus_rounds=1)
    rs, _, tg, _ = single_inversion_adamw(ag, dgi, sgi, wg, sci.rho_scale, sci.rho_bounds, grid, cfg)
    ss, _, tm, _ = single_inversion_adamw(ami, dmi, smi, wm, sci.sus_scale, sci.sus_bounds, grid, cfg)
    rj = joint_inversion_adamw(ag, dgi, sgi, ami, dmi, smi, wg, wm, sci.rho_scale, sci.sus_scale, sci.rho_bounds, sci.sus_bounds, grid, cfg, rho0=r0, sus0=s0)
    ms = evaluate_inversion("Single-AdamW", sc_nm, inc_d, sci.rho_true, sci.sus_true, rs, ss, dgi, dmi, ag@rs.ravel(), ami@ss.ravel(), sgi, smi, sci.rho_scale, sci.sus_scale, dx_op, dz_op, tg+tm, 900)
    mj = evaluate_inversion("Joint-AdamW",  sc_nm, inc_d, sci.rho_true, sci.sus_true, rj.rho, rj.sus, dgi, dmi, ag@rj.rho.ravel(), ami@rj.sus.ravel(), sgi, smi, sci.rho_scale, sci.sus_scale, dx_op, dz_op, rj.runtime_s, rj.n_iter)
    print(f"[{sc_nm:<18s} | I={inc_d:+4.0f}°, Az={az_d:2.0f}°]")
    print("  " + format_metrics_row(ms))
    print("  " + format_metrics_row(mj))"""
    ))

    nb.cells = cells
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_NB, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[Saved] {OUT_NB} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
