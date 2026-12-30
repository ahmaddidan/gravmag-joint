# `gravmag-joint`: Self-Adaptive Preconditioned ADAM for 2D Cross-Gradient Gravity–Magnetic Joint Inversion (`SA-AdaP-CG`)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![Open In Colab — Setup & Tests](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/00_setup_and_physics_tests.ipynb)

A reproducible, test-verified scientific Python package implementing **SA-AdaP-CG** (*Self-Adaptive Curvature-Preconditioned ADAM with Discrepancy-Guarded Homotopy Cross-Gradient Continuation*) for 2D joint inversion of gravity and total magnetic intensity (TMI) anomalies, developed for subsurface structural characterization of the **Umbul Niti Geothermal Area, South Lampung, Indonesia**.

All code, unit tests, synthetic benchmarks, and Umbul Niti field experiments run **directly from this GitHub repository without requiring Google Drive mounting**.

---

## Key Scientific & Algorithmic Features

1. **Exact 2D / 2.5D Potential-Field Forward Modeling (`gravmag_joint.forward`)**
   - Exact closed-form 2D Talwani/Blakely rectangular prism gravity kernel (`mGal`) and 2.5D finite-strike kernel ($\pm Y$).
   - Exact 2D & 2.5D total magnetic intensity (TMI, `nT`) kernels supporting arbitrary geomagnetic inclination/declination (e.g., Umbul Niti IGRF-13: $I = -27.42^\circ$, $D = 0.584^\circ$, $B_0 = 44{,}213\text{ nT}$) and arbitrary profile azimuth — including exact out-of-plane strike magnetization $M_y$ and $T_{yy}$ for 2.5D strike-error auditing.
2. **Self-Adaptive Framework (`SA-AdaP-CG`, Zero Manual Hyperparameter Tuning)**
   - **Stage 1 — Adaptive Sensitivity Depth Weighting**: Noise-normalized column sensitivity weighting (Li & Oldenburg, 2000) with continuous depth monotonicity diagnostics (`flat_layer_fraction == 0.0`).
   - **Stage 2 — Decoupled Morozov / Noiseless L-Curve Calibration**: Warm-started spectral log-bisection solving $\chi^2_g(\lambda_g) \approx 1.0$ and $\chi^2_m(\lambda_m) \approx 1.0$ independently, plus discrete Hansen (1992) L-curve fallback for 0% noiseless resolution tests, and automatic contrast-scaled cross-gradient stabilizers $(\varepsilon_g, \varepsilon_m)$.
   - **Stage 3 — Discrepancy-Guarded Homotopy Continuation (DGHC)**: Automatically ramps and bisects the cross-gradient coupling weight $\lambda_{\mathrm{CG}}$ from the uncoupled Morozov solution up to the maximum structurally coherent coupling satisfying $\max(\chi^2_g, \chi^2_m) \le \chi^2_{\mathrm{tol}}$ (default $1.10$).
   - **Stage 4 — Curvature-Preconditioned ADAM (`AdaP-ADAM`)**: Uses the exact $O(M)$ cross-gradient-inclusive Gauss–Newton diagonal preconditioner $D = \operatorname{diag}(H_{\mathrm{data}} + \lambda R + \lambda_{\mathrm{CG}} J_{\mathrm{CG}}^\top J_{\mathrm{CG}})^{-1/2}$ to equalize modality scale ($\Delta\rho \leftrightarrow \Delta\chi$), depth decay, and cross-gradient stiffness across four orders of magnitude of regularization.
3. **Zero-Sync Kronecker-Factored PyTorch GPU/CPU Backend (`solvers_torch.py`)**
   - Replaces sparse COO launches with exact dense 1D Kronecker-factored stencils on `(B, nz, nx)` tensors — matching CPU `float64` to `< 1e-9` while eliminating per-iteration CPU–GPU synchronization stalls.
   - Native batched solver (`solve_adap_adam_batched_torch`) executes $B$ simultaneous inversions (multi-$\lambda_{\mathrm{CG}}$ sweeps or multi-start ensembles) in a single batched GEMM loop on NVIDIA T4 / CUDA GPUs.
4. **Fair Multi-Algorithm Benchmarking & Independent Field Validation**
   - Benchmarks **Uncoupled (Morozov)**, **1-LR Standard ADAM** (direct Junian 2026 physical-space extension), **Dual-LR Tuned ADAM**, **Proposed `AdaP-ADAM` (CPU & GPU T4)**, **Jacobi L-BFGS-B**, and **GN-FISTA** (supervisor reference formulation) on identical objectives and box bounds.
   - Includes exact 2D FFT Blakely (1995) RTP & 3D ASA processing (`processing/rtp.py`), convex-hull masked profile extraction with real topography and distance-weighted $\sigma_i$ (`processing/field.py`), and an independent 2.5D Q1 FEM non-linear Gauss–Newton ERT solver (`validation/ert_25d.py`) for shallow structural validation.

---

## Repository Structure

```text
gravmag-joint/
├── pyproject.toml                         # PEP 621 installable package metadata (gravmag-joint v3.0.0)
├── CITATION.cff                           # Machine-readable academic citation metadata
├── LICENSE                                # MIT License
├── requirements.txt                       # Core + optional runtime dependencies
├── .github/workflows/ci.yml               # Automated pytest + ruff CI pipeline
├── src/gravmag_joint/                     # Installable scientific Python library
│   ├── constants.py                       # Physical constants & Umbul Niti IGRF-13 parameters
│   ├── mesh.py                            # Uniform & geometrically padded 2D subsurface meshes
│   ├── forward/                           # Exact 2D/2.5D gravity & TMI kernels (with M_y)
│   ├── regularization/                    # Depth weights, sparse operators, cross-gradient GN diag, Morozov & DGHC
│   ├── inversion/                         # Objective, CPU solvers, zero-sync PyTorch GPU solvers, SA-AdaP-CG
│   ├── processing/                        # 2D FFT RTP/ASA & convex-hull topographic profile extraction
│   ├── validation/                        # Independent 2.5D FEM non-linear Gauss-Newton ERT solver
│   ├── benchmarks/                        # Synthetic Models 0-4 & quantitative metrics (SSIM, Silhouette, Ghost Leakage)
│   └── plotting/                          # Publication-grade 300 DPI geophysical figure generators
├── data/
│   ├── synthetic/                         # 9 reproducible ASCII synthetic datasets (Data_Synthetic_Model_*.txt)
│   └── umbul_niti/                        # Committed QC'd Umbul Niti CSVs + forensic QC audit JSON
├── experiments/                           # Reproducible CLI data generator & experiment runners
├── notebooks/                             # Clean GitHub-first Colab / Jupyter notebooks (ZERO Drive mount!)
└── tests/                                 # Comprehensive physics, math, I/O, parity, and adaptive unit test suite
```

---

## Quickstart

### Local Installation
```bash
git clone https://github.com/ahmaddidan/gravmag-joint.git
cd gravmag-joint
pip install -e ".[all]"
pytest -v
```

### Run Reproducible Experiments (CLI)
```bash
# 0. Generate all 9 frozen ASCII synthetic datasets under data/synthetic/ (optional; already committed)
python experiments/generate_synthetic_data.py --out-dir data/synthetic

# 1. Synthetic Benchmark Suite (loads data/synthetic/*.txt; Models 0-4, Morozov noise sweep + 0% L-curve, regime sweep, 2.5D strike)
python experiments/run_02_synthetic_suite.py --synthetic-dir data/synthetic --device auto --out-dir outputs

# 2. Umbul Niti Real Field Joint Inversion (Profiles P1 & P2 directly from data/umbul_niti/)
python experiments/run_03_field_umbul_niti.py --device auto --out-dir outputs

# 3. Computational Scaling Benchmark (Batched B=1..64 & Mesh M=1,200..10,800)
python experiments/run_04_gpu_scaling.py --device auto --out-dir outputs
```

### Run Directly on Google Colab (GPU T4 Ready — No Drive Mount Needed)
| Notebook | Description | Launch |
| :--- | :--- | :--- |
| `00_setup_and_physics_tests.ipynb` | Clone repo, install `gravmag-joint`, verify all 17 physics/math/GPU-parity tests | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/00_setup_and_physics_tests.ipynb) |
| `01_synthetic_self_adaptive_benchmark.ipynb` | Models 0–4, `SA-AdaP-CG` auto-selection, 4-way optimizer benchmark, regime & noise sweeps | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/01_synthetic_self_adaptive_benchmark.ipynb) |
| `02_umbul_niti_field_case_study.ipynb` | Umbul Niti P1 & P2 real field maps, convex-hull profiles, DGHC trade-off & joint sections | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/02_umbul_niti_field_case_study.ipynb) |
| `03_gpu_t4_batched_scaling_benchmark.ipynb` | NVIDIA T4 vs CPU batched (`B=1..64`) and mesh-resolution (`M=1.2k..10.8k`) scaling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/03_gpu_t4_batched_scaling_benchmark.ipynb) |

---

## Scientific Scope & Field Interpretation Notes

- Gravity and magnetic potential fields are inherently non-unique and insensitive to direct temperature or fluid chemistry; therefore, the Umbul Niti field sections characterize **structural density–susceptibility boundaries and hydrothermal alteration/demagnetization zones**, corroborated independently at shallow depth ($\le 45\text{ m}$) by 2.5D ERT resistivity sections rather than claiming direct detection of a productive deep geothermal reservoir.
- Profiles `P1` and `P2` are strictly clipped to the intersection of the gravity ($N=25$) and magnetic ($N=49$) convex hulls, with the outer $10\%$ lateral margins shaded to denote reduced potential-field boundary coverage.

---

## Authors & Citation

Developed at **Program Studi Teknik Geofisika, Institut Teknologi Sumatera (ITERA)**:
- **Ahmad Didane Setyawan Putra** (Lead Developer & First Author)
- **Fahmi Abdullah Kurniawan** (Co-Researcher, Umbul Niti Field Validation)
- **Wahyu Eko Junian** (Thesis Supervisor & Corresponding Author)

If you use this codebase, please cite via [`CITATION.cff`](CITATION.cff) and acknowledge the foundational literature: Gallardo & Meju (2003, 2004), Li & Oldenburg (1996, 1998, 2000), Blakely (1995), Kingma & Ba (2015), and Junian et al. (2026).
