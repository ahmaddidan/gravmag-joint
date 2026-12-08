# 2D Cross-Gradient Joint Inversion of Gravity and Magnetic Data via Focusing Depth-Weighted AdamW

Repositori pengembangan Tugas Akhir Teknik Geofisika (target publikasi minimal **Sinta 3 / Sinta 2**): inversi gabungan 2D data gayaberat ($\Delta g$, mGal) dan anomali medan magnet total ($\Delta T$, nT) dengan kendala struktural *cross-gradient* (Gallardo & Meju, 2003, 2004) menggunakan optimasi **Focusing Depth-Weighted AdamW** (*model-space preconditioned* dengan *decoupled weight decay*, Loshchilov & Hutter, 2019).

## Fitur Utama (Tahap Sintetis — Selesai & Terverifikasi)

- **Forward Modeling 2D Eksak & Terverifikasi Relasi Poisson** (`src/forward.py`):
  - Gravitasi prisma persegi panjang analitik (Blakely, 1995) & poligon Talwani et al. (1959) — selisih maksimum `4.19e-11 mGal`.
  - Magnetik TMI 2D dalam **satuan SI eksak** ($B_0 / (2\pi)$, memperbaiki galat $4\pi$ CGS-vs-SI dan komponen $\cos(\alpha_{\text{profile}} - D_0)$ pada $M_x$) — galat relatif terhadap relasi Poisson `< 6.5e-10` untuk berbagai inklinasi & azimut lintasan (termasuk lintang rendah Lampung Selatan $I_0 = -29^\circ, D_0 = +0.5^\circ, \text{Az} = 45^\circ$).
  - Mendukung koordinat stasiun lapangan tak seragam (`x_obs`, `z_obs`), *lateral padding cells*, serta magnetisasi remanen opsional.
- **Model Sintetis Progresif 1–3 Blok** (`src/synthetic_models.py`):
  - `model1_single`: 1 prisma horizontal ($+\Delta\rho, +\Delta\chi$).
  - `model2_two_prisms`: 2 blok (prisma horizontal + dyke miring, rasio $\Delta\chi/\Delta\rho$ berbeda).
  - `model3_three_mixed`: 3 blok komposit panas bumi (korelasi positif, korelasi negatif/zona alterasi, dan **anti-korelasi**/demagnetisasi di atas suhu Curie).
  - `model4_partial`: 3 blok *partial decoupling* (uji ketahanan terhadap *false structural leakage*).
- **Suite Optimizer Pembanding** (`src/optimizers.py`):
  1. `Single AdamW (Focusing)` — inversi terpisah tanpa kopling.
  2. `Joint GN-FISTA (L2)` — baseline deterministik Gauss-Newton + FISTA (upgrade dari notebook awal).
  3. `Joint Grad-ADAM` — ablasi ekstensi langsung *gradient-preconditioned* ADAM (Junian, 2026).
  4. `Joint Seq-AdamW` — skema sekuensial bergantian (*alternating block-coordinate*).
  5. `Joint AdamW (Proposed)` — inversi simultan **Focusing Depth-Weighted Model-Space AdamW** + penentuan $\lambda$ otomatis via **SVD prinsip diskrepansi Morozov** + *quadratic continuation* bobot *cross-gradient* + stabilisasi anti-*checkerboard* ringan di ruang terbobot $(u, v)$.
- **Notebook Google Colab *Self-Contained***: [`notebooks/Joint_Inversion_GravMag_ADAM_Synthetic.ipynb`](notebooks/Joint_Inversion_GravMag_ADAM_Synthetic.ipynb).

## Struktur Repositori

```text
.
├── src/
│   ├── forward.py          # Kernel 2D gravitasi (prisma & Talwani) & magnetik SI
│   ├── synthetic_models.py # Model sintetis progresif 1, 2, 3 blok & leakage test
│   ├── operators.py        # Depth weighting, operator FD 2D, cross-gradient analitik
│   ├── optimizers.py       # Morozov SVD, AdamW, Grad-ADAM, Seq-AdamW, GN-FISTA
│   ├── metrics.py          # RMS, nRMS, Pearson r, RMSE model, IoU, ||t||_2, align
│   └── plotting.py         # Visualisasi siap publikasi
├── experiments/
│   ├── run_synthetic_benchmark.py  # Menjalankan seluruh benchmark + noise sweep
│   └── build_colab_notebook.py     # Membangun notebook Colab self-contained
├── tests/
│   └── test_physics_and_gradients.py  # Uji Talwani, Poisson SI, & gradien FD
├── notebooks/
│   └── Joint_Inversion_GravMag_ADAM_Synthetic.ipynb
├── outputs/
│   ├── figures/
│   ├── summary_metrics.csv
│   └── noise_sensitivity.csv
└── requirements.txt
```

## Cara Menjalankan

```bash
pip install -r requirements.txt

# 1. Verifikasi fisika & turunan analitik
python3 tests/test_physics_and_gradients.py

# 2. Jalankan seluruh benchmark sintetis (5 skenario x 5 solver + uji noise)
python3 experiments/run_synthetic_benchmark.py

# 3. Regenerasi notebook Google Colab (jika mengubah src/)
python3 experiments/build_colab_notebook.py
```

## Ringkasan Hasil Benchmark (Noise Gaussian 5%, `beta_g = 1.1`, `beta_m = 1.4`)

| Skenario | Inklinasi / Azimut | Metode | nRMS (g / m) | Pearson $r_\rho / r_\chi$ | IoU ($\rho / \chi$) | $\|\mathbf{t}\|_2$ | Waktu (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| M1 (1 blok) | $+90^\circ / 0^\circ$ | Single AdamW | 1.05 / 1.17 | 0.681 / 0.639 | 0.44 / 0.42 | 0.365 | 0.89 |
| M1 (1 blok) | $+90^\circ / 0^\circ$ | Joint GN-FISTA (L2) | 1.01 / 1.00 | 0.601 / 0.571 | 0.23 / 0.22 | 0.006 | 15.60 |
| M1 (1 blok) | $+90^\circ / 0^\circ$ | **Joint AdamW (Proposed)** | **1.06 / 1.22** | **0.682 / 0.681** | **0.45 / 0.45** | **0.004** | **1.47** |
| M2 (2 blok) | $+90^\circ / 0^\circ$ | Single AdamW | 1.02 / 1.18 | 0.726 / 0.734 | 0.45 / 0.51 | 0.231 | 0.91 |
| M2 (2 blok) | $+90^\circ / 0^\circ$ | Joint GN-FISTA (L2) | 1.00 / 0.99 | 0.558 / 0.563 | 0.24 / 0.22 | 0.004 | 15.66 |
| M2 (2 blok) | $+90^\circ / 0^\circ$ | **Joint AdamW (Proposed)** | **1.02 / 1.20** | **0.726 / 0.744** | **0.45 / 0.55** | **0.006** | **1.50** |
| M3 (3 blok, +/−/anti) | $-29^\circ / 45^\circ$ | Single AdamW | 1.01 / 1.00 | 0.714 / 0.578 | 0.45 / 0.36 | 0.614 | 0.89 |
| M3 (3 blok, +/−/anti) | $-29^\circ / 45^\circ$ | Joint GN-FISTA (L2) | 1.01 / 1.00 | 0.503 / 0.461 | 0.16 / 0.17 | 0.010 | 15.77 |
| M3 (3 blok, +/−/anti) | $-29^\circ / 45^\circ$ | Joint Grad-ADAM | 0.59 / 0.55 | 0.305 / 0.206 | 0.14 / 0.08 | 0.155 | 0.69 |
| M3 (3 blok, +/−/anti) | $-29^\circ / 45^\circ$ | **Joint AdamW (Proposed)** | **1.03 / 1.04** | **0.674 / 0.659** | **0.41 / 0.44** | **0.012** | **1.48** |
| M4 (3 blok, *leakage*) | $-29^\circ / 45^\circ$ | Single AdamW | 1.02 / 1.00 | 0.621 / 0.712 | 0.36 / 0.46 | 0.244 | 0.89 |
| M4 (3 blok, *leakage*) | $-29^\circ / 45^\circ$ | **Joint AdamW (Proposed)** | **1.02 / 1.02** | **0.621 / 0.714** | **0.36 / 0.51** | **0.005** | **1.50** |

## Roadmap Selanjutnya

- [x] **Tahap 1**: Forward modeling 2D terverifikasi & benchmark sintetis (1, 2, 3 blok + uji lintang rendah Lampung Selatan & *leakage*).
- [ ] **Tahap 2**: Dukungan topografi elevasi stasiun (`z_obs(x)`), *lateral padding*, dan modul praproses data lapangan (pemisahan regional–residual, estimasi $\sigma_g, \sigma_m$).
- [ ] **Tahap 3**: Aplikasi pada data lapangan panas bumi Lampung Selatan + integrasi/validasi model resistivitas geolistrik (VES/ERT).
- [ ] **Tahap 4**: Penulisan manuskrip publikasi (target **Sinta 3 / Sinta 2**).
