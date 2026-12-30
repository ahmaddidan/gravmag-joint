# `gravmag-joint`: Self-Adaptive Preconditioned ADAM for 2D Cross-Gradient Gravity–Magnetic Joint Inversion (`SA-AdaP-CG`)

[![CI](https://github.com/ahmaddidan/gravmag-joint/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmaddidan/gravmag-joint/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![Open In Colab — Setup & Tests](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/00_setup_and_physics_tests.ipynb)

`gravmag-joint` is an open-source scientific Python package implementing **SA-AdaP-CG** (*Self-Adaptive Curvature-Preconditioned ADAM with Discrepancy-Guarded Homotopy Cross-Gradient Continuation*) for 2D joint inversion of gravity and total magnetic intensity (TMI) anomalies. It was developed for subsurface structural modeling of the **Umbul Niti Geothermal Area, South Lampung, Indonesia**.

All source modules, unit tests, synthetic datasets (`data/synthetic/`), and quality-controlled Umbul Niti station tables (`data/umbul_niti/`) are bundled directly in this repository so every experiment runs cleanly on local machines or Google Colab without mounting external cloud drives.

---

## Core Scientific Capabilities

1. **Closed-Form 2D and 2.5D Potential-Field Forward Modeling (`gravmag_joint.forward`)**
   - 2D Talwani/Blakely rectangular-prism gravity kernel (`mGal`) and finite-strike 2.5D kernel ($\pm Y$).
   - 2D and 2.5D total magnetic intensity (TMI, `nT`) kernels for arbitrary geomagnetic inclination, declination, and profile azimuth (e.g., Umbul Niti reference field: $I = -27.42^\circ$, $D = 0.584^\circ$, $B_0 = 44{,}213\text{ nT}$), including the out-of-plane strike magnetization component $M_y$ and $T_{yy}$ for finite-strike error analysis.
2. **Three-Stage Self-Adaptive Joint Inversion (`SA-AdaP-CG`)**
   - **Stage 1 — Depth Weighting and Decoupled Regularization Calibration**: Noise-normalized column sensitivity weighting (Li & Oldenburg, 2000), decoupled warm-started Morozov discrepancy bisection targeting $\chi^2_g \approx 1.0$ and $\chi^2_m \approx 1.0$ (with a scale-invariant discrete Hansen 1992 L-curve fallback for noiseless resolution tests), and contrast-scaled cross-gradient gradient stabilizers $(\varepsilon_g, \varepsilon_m)$.
   - **Stage 2 — Discrepancy-Guarded Homotopy Continuation (DGHC)**: Warm-started geometric ramp and bisection over the cross-gradient weight $\lambda_{\mathrm{CG}}$ up to the largest coupling satisfying $\max(\chi^2_g, \chi^2_m) \le \chi^2_{\mathrm{tol}}$ (default $1.10$).
   - **Stage 3 — Curvature-Preconditioned ADAM (`AdaP-ADAM`)**: Stage-refreshed $O(M)$ Gauss–Newton diagonal preconditioning $D = \operatorname{diag}(H_{\mathrm{data}} + \lambda R + \lambda_{\mathrm{CG}} J_{\mathrm{CG}}^\top J_{\mathrm{CG}})^{-1/2}$ that equalizes gravity–magnetic parameter scaling ($\Delta\rho \leftrightarrow \Delta\chi$), depth sensitivity decay, and cross-gradient stiffness across multiple regularization regimes.
3. **Kronecker-Factored PyTorch Backend (`solvers_torch.py`)**
   - Formulates 2D regularization and cross-gradient stencils as dense 1D Kronecker matrix products on `(B, nz, nx)` tensors, matching CPU `float64` solutions to `< 1e-9` relative error while supporting batched multi-$\lambda_{\mathrm{CG}}$ and multi-start sweeps on both CPU and CUDA GPUs.
4. **Multi-Solver Benchmarking and Field Validation**
   - Compares **Uncoupled (Morozov / L-Curve)**, **Standard ADAM (1-LR)**, **Dual-LR ADAM (Tuned)**, **AdaP-ADAM**, **Jacobi L-BFGS-B**, and **GN-FISTA** on identical objectives and physical box constraints.
   - Includes 2D FFT Blakely (1995) RTP, 3D Analytic Signal Amplitude (ASA), Tilt Derivative (TDR), convex-hull topographic profile extraction with inverse-distance observational uncertainties (`processing/`), and an independent 2.5D Q1 finite-element non-linear Gauss–Newton ERT solver with topography preservation (`validation/ert_25d.py`).

---

## Repository Structure

```text
gravmag-joint/
├── pyproject.toml                         # PEP 621 package configuration (gravmag-joint v3.0.0)
├── CITATION.cff                           # Machine-readable academic citation metadata
├── CONTRIBUTING.md                        # Development setup, lint, and test guidelines
├── LICENSE                                # MIT License
├── requirements.txt                       # Core and optional runtime dependencies
├── .github/workflows/ci.yml               # GitHub Actions CI (Ruff E,F,W,B,I + pytest on Python 3.10-3.12)
├── src/gravmag_joint/                     # Installable Python library
│   ├── constants.py                       # Physical constants & Umbul Niti geomagnetic/survey parameters
│   ├── mesh.py                            # Uniform & geometrically padded 2D subsurface meshes
│   ├── forward/                           # 2D & 2.5D gravity and TMI kernels (with M_y)
│   ├── regularization/                    # Depth weights, sparse operators, cross-gradient GN diag, Morozov & DGHC
│   ├── inversion/                         # Objective, CPU solvers, Kronecker PyTorch solvers, SA-AdaP-CG
│   ├── processing/                        # 2D FFT RTP/ASA/TDR & convex-hull topographic profile extraction
│   ├── validation/                        # 2.5D Q1 FEM non-linear Gauss-Newton ERT solver
│   ├── benchmarks/                        # Synthetic Models 0-4, ASCII I/O, and quantitative metrics
│   └── plotting/                          # 300 DPI geophysical figure generators
├── data/
│   ├── README.md                          # Documentation for both synthetic and Umbul Niti datasets
│   ├── synthetic/                         # 9 ASCII synthetic datasets (Data_Synthetic_Model_*.txt) + catalog
│   └── umbul_niti/                        # Quality-controlled Umbul Niti station CSVs + QC audit JSON
├── experiments/                           # Reproducible CLI data generator and experiment runners
├── notebooks/                             # Self-contained Jupyter / Google Colab notebooks
└── tests/                                 # Automated physics, numerical, I/O, parity, and QC test suite
```

---

## Quickstart

### Local Installation
```bash
git clone https://github.com/ahmaddidan/gravmag-joint.git
cd gravmag-joint
pip install -e ".[all]"
ruff check src tests experiments
pytest -v
```

### Run Reproducible Experiments (CLI)
```bash
# 0. Regenerate the 9 ASCII synthetic datasets under data/synthetic/ (optional; already committed)
python experiments/generate_synthetic_data.py --out-dir data/synthetic

# 1. Synthetic Benchmark Suite (Models 0-4, noise sweep, regime sweep, 2.5D strike audit)
python experiments/run_02_synthetic_suite.py --synthetic-dir data/synthetic --device auto --out-dir outputs

# 2. Umbul Niti Real Field Joint Inversion (Profiles P1 and P2 from data/umbul_niti/)
python experiments/run_03_field_umbul_niti.py --device auto --out-dir outputs

# 3. Computational Scaling Benchmark (Batched B=1..64 & Mesh M=1,200..10,800)
python experiments/run_04_computational_scaling.py --device auto --out-dir outputs
```

### Google Colab Notebooks
| Notebook | Description | Launch |
| :--- | :--- | :--- |
| `00_setup_and_physics_tests.ipynb` | Clone repository, install `gravmag-joint`, run `ruff` and full `pytest` verification suite | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/00_setup_and_physics_tests.ipynb) |
| `01_synthetic_self_adaptive_benchmark.ipynb` | Models 0–4, `SA-AdaP-CG` calibration, multi-solver benchmark, regime and noise sweeps | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/01_synthetic_self_adaptive_benchmark.ipynb) |
| `02_umbul_niti_field_case_study.ipynb` | Umbul Niti P1 & P2 maps, convex-hull profiles, DGHC trade-off, and joint sections | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/02_umbul_niti_field_case_study.ipynb) |
| `03_kronecker_batched_mesh_scaling.ipynb` | Batched (`B=1..64`) and mesh-resolution (`M=1,200..10,800`) Kronecker PyTorch vs CPU scaling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmaddidan/gravmag-joint/blob/main/notebooks/03_kronecker_batched_mesh_scaling.ipynb) |

---

## Scientific Scope and Field Interpretation Notes

- Potential-field anomalies are inherently non-unique and do not directly measure subsurface temperature or fluid chemistry. The Umbul Niti joint inversion sections therefore delineate **structural density–susceptibility boundaries and hydrothermal alteration/demagnetization signatures**, cross-checked at shallow depth ($\le 45\text{ m}$) by independent 2.5D ERT resistivity imaging rather than claiming direct detection of a deep productive reservoir.
- Field profiles `P1` and `P2` are clipped strictly to the intersection of the gravity ($N=25$) and magnetic ($N=49$) station convex hulls, with the outer $10\%$ lateral margins shaded to mark lower station coverage. Gravity station `T-5` is retained at its internally consistent GPS position (`534658 E, 9411348 N`) and explicitly flagged (`KML_OFFSET_1083M_RETAINED`) for being $1{,}083\text{ m}$ NNE of the planned KML design point.

---

## Authors and Citation

Developed at **Program Studi Teknik Geofisika, Institut Teknologi Sumatera (ITERA)**:
- **Ahmad Didane Setyawan Putra** (Lead Developer & First Author)
- **Fahmi Abdullah Kurniawan** (Co-Researcher, Umbul Niti Field Validation)
- **Wahyu Eko Junian** (Thesis Supervisor & Corresponding Author)

Please cite via [`CITATION.cff`](CITATION.cff) and credit the foundational methods: Gallardo & Meju (2003, 2004), Li & Oldenburg (1996, 1998, 2000), Blakely (1995), Hansen (1992), Loke et al. (2003), Kingma & Ba (2015), and Junian (2026).
