"""
Progressive Synthetic Benchmark Suite (Models 0 through 4), aligned with
Bimbingan 1-3 progressive complexity standards and Scopus Q2 validation rigor:

  - Model 0: Single Calibration Prism (verifies exact depth-weighting peak recovery,
             pole I=-90 vs low-latitude Lampung I=-27.42, and L-curve convexity)
  - Model 1: Dipping Normal Fault / Two-Block Offset (tests fault boundary sharpening)
  - Model 2: Horst-Graben Geothermal Structural Analog (3 distinct units, positive Silhouette)
  - Model 3: Flagship Hydrothermal Fault-Alteration System (QTl Umbul Niti analog:
             dense magnetic basement + low-density demagnetized altered fault corridor
             + hanging-wall unit; used for 3-way optimizer benchmark & 0-10% noise sweep)
  - Model 4: Partially Non-Coincident Safeguard Model (proves cross-gradient does NOT
             fabricate false anomalies where gravity and magnetic sources do not coincide!)
"""
from dataclasses import dataclass
import numpy as np
from ..mesh import Mesh2D, make_uniform_mesh


@dataclass
class SyntheticCase:
    name: str
    description: str
    mesh: Mesh2D
    obs_x: np.ndarray
    obs_z: np.ndarray
    rho_true: np.ndarray       # shape (n_cells,) in g/cm^3
    chi_true: np.ndarray       # shape (n_cells,) in SI
    unit_labels: np.ndarray    # shape (n_cells,) integer labels (0=bg, 1..K=units)


def _default_synthetic_grid():
    """Core 2000 m x 600 m mesh (dx = 40 m -> nx = 50, dz = 25 m -> nz = 24, M = 1200)."""
    mesh = make_uniform_mesh(0.0, 2000.0, 50, 0.0, 600.0, 24)
    obs_x = np.linspace(100.0, 1900.0, 61)
    obs_z = np.full_like(obs_x, -1.5)  # 1.5 m sensor height above surface z=0
    return mesh, obs_x, obs_z


def build_model_0_single_block() -> SyntheticCase:
    """Model 0: Single buried prism for depth-weighting & L-curve calibration."""
    mesh, obs_x, obs_z = _default_synthetic_grid()
    X, Z = mesh.cell_centers_grid()
    rho = np.zeros_like(X)
    chi = np.zeros_like(X)
    labels = np.zeros_like(X, dtype=int)

    mask = (X >= 800.0) & (X <= 1200.0) & (Z >= 125.0) & (Z <= 300.0)
    rho[mask] = +0.35
    chi[mask] = +0.025
    labels[mask] = 1

    return SyntheticCase(
        name="Model_0_SingleBlock",
        description="Single prism (+0.35 g/cm3, +0.025 SI) at z=125-300 m for depth-weighting & L-curve calibration.",
        mesh=mesh,
        obs_x=obs_x,
        obs_z=obs_z,
        rho_true=rho.ravel(),
        chi_true=chi.ravel(),
        unit_labels=labels.ravel(),
    )


def build_model_1_normal_fault() -> SyntheticCase:
    """Model 1: Two-block normal fault offset with opposing/contrasting petrophysical properties."""
    mesh, obs_x, obs_z = _default_synthetic_grid()
    X, Z = mesh.cell_centers_grid()
    rho = np.zeros_like(X)
    chi = np.zeros_like(X)
    labels = np.zeros_like(X, dtype=int)

    # Footwall block (left, shallower, dense & magnetic)
    m1 = (X >= 400.0) & (X <= 960.0) & (Z >= 100.0) & (Z <= 275.0)
    # Hanging wall block (right, downthrown, denser basement or altered zone)
    m2 = (X >= 1040.0) & (X <= 1600.0) & (Z >= 200.0) & (Z <= 375.0)

    rho[m1], chi[m1], labels[m1] = +0.35, +0.025, 1
    rho[m2], chi[m2], labels[m2] = -0.30, -0.020, 2

    return SyntheticCase(
        name="Model_1_NormalFault",
        description="Two-block offset fault (+0.35/+0.025 left shallow vs -0.30/-0.020 right deeper).",
        mesh=mesh,
        obs_x=obs_x,
        obs_z=obs_z,
        rho_true=rho.ravel(),
        chi_true=chi.ravel(),
        unit_labels=labels.ravel(),
    )


def build_model_2_horst_graben() -> SyntheticCase:
    """Model 2: Three-block Horst-Graben geothermal basement analog."""
    mesh, obs_x, obs_z = _default_synthetic_grid()
    X, Z = mesh.cell_centers_grid()
    rho = np.zeros_like(X)
    chi = np.zeros_like(X)
    labels = np.zeros_like(X, dtype=int)

    # Left horst (dense volcanic basement, high susceptibility)
    m1 = (X >= 280.0) & (X <= 720.0) & (Z >= 125.0) & (Z <= 325.0)
    # Central fractured graben (low density, hydrothermally demagnetized)
    m2 = (X >= 840.0) & (X <= 1160.0) & (Z >= 100.0) & (Z <= 300.0)
    # Right horst (dense basement, moderate-high susceptibility)
    m3 = (X >= 1280.0) & (X <= 1720.0) & (Z >= 150.0) & (Z <= 350.0)

    rho[m1], chi[m1], labels[m1] = +0.35, +0.030, 1
    rho[m2], chi[m2], labels[m2] = -0.35, -0.025, 2
    rho[m3], chi[m3], labels[m3] = +0.30, +0.020, 3

    return SyntheticCase(
        name="Model_2_HorstGraben",
        description="Three-body Horst-Graben structural analog (2 dense/magnetic horsts flanking a demagnetized graben).",
        mesh=mesh,
        obs_x=obs_x,
        obs_z=obs_z,
        rho_true=rho.ravel(),
        chi_true=chi.ravel(),
        unit_labels=labels.ravel(),
    )


def build_model_3_geothermal_qtl() -> SyntheticCase:
    """
    Model 3 (FLAGSHIP): Umbul Niti Geothermal Fault-Alteration System Analog (QTl):
      - Unit 1 (SW Intact Volcanic Basement): dense (+0.38 g/cm3), strongly magnetic (+0.032 SI)
      - Unit 2 (Central Dipping Hydrothermal Alteration / Upflow Fault Corridor):
                fractured & argillic-altered -> low density (-0.32 g/cm3), demagnetized (-0.026 SI)
      - Unit 3 (NE Hanging-Wall Tuffaceous/Andesitic Block): moderate positive density (+0.22 g/cm3),
                weakly negative/altered susceptibility (-0.012 SI) — tests NON-LINEAR petrophysical
                relationship where structural cross-gradient excels over linear petrophysical coupling!
    """
    mesh, obs_x, obs_z = _default_synthetic_grid()
    X, Z = mesh.cell_centers_grid()
    rho = np.zeros_like(X)
    chi = np.zeros_like(X)
    labels = np.zeros_like(X, dtype=int)

    # Dipping fault corridor centered at x = 1000 + 0.35*(z - 200)
    x_fault_center = 980.0 + 0.35 * (Z - 150.0)
    m_fault = (np.abs(X - x_fault_center) <= 140.0) & (Z >= 75.0) & (Z <= 350.0)
    # SW intact magnetic basement
    m_sw = (X >= 280.0) & (X <= 760.0) & (Z >= 125.0) & (Z <= 350.0) & (~m_fault)
    # NE hanging-wall block (opposite sign of rho vs chi!)
    m_ne = (X >= 1240.0) & (X <= 1720.0) & (Z >= 150.0) & (Z <= 350.0) & (~m_fault)

    rho[m_sw], chi[m_sw], labels[m_sw] = +0.38, +0.032, 1
    rho[m_fault], chi[m_fault], labels[m_fault] = -0.32, -0.026, 2
    rho[m_ne], chi[m_ne], labels[m_ne] = +0.22, -0.012, 3

    return SyntheticCase(
        name="Model_3_Geothermal_QTl",
        description="Flagship Umbul Niti hydrothermal fault-alteration analog with dipping upflow corridor & mixed petrophysical signs.",
        mesh=mesh,
        obs_x=obs_x,
        obs_z=obs_z,
        rho_true=rho.ravel(),
        chi_true=chi.ravel(),
        unit_labels=labels.ravel(),
    )


def build_model_4_noncoincident_safeguard() -> SyntheticCase:
    """
    Model 4 (SAFEGUARD): Partially Non-Coincident Anomalies.
      - Body A (left): COINCIDENT density (+0.35) AND susceptibility (+0.028)
      - Body B (center-right): GRAVITY-ONLY dense non-magnetic limestone/sediment (+0.35, chi=0.0)
      - Body C (far-right): MAGNETIC-ONLY shallow thin dike/volcanic plug (rho=0.0, +0.030)
    Tests that cross-gradient sharpens Body A WITHOUT creating ghost anomalies in Bodies B & C!
    """
    mesh, obs_x, obs_z = _default_synthetic_grid()
    X, Z = mesh.cell_centers_grid()
    rho = np.zeros_like(X)
    chi = np.zeros_like(X)
    labels = np.zeros_like(X, dtype=int)

    mA = (X >= 280.0) & (X <= 640.0) & (Z >= 125.0) & (Z <= 300.0)
    mB = (X >= 840.0) & (X <= 1200.0) & (Z >= 125.0) & (Z <= 300.0)
    mC = (X >= 1400.0) & (X <= 1720.0) & (Z >= 125.0) & (Z <= 300.0)

    rho[mA], chi[mA], labels[mA] = +0.35, +0.028, 1
    rho[mB], chi[mB], labels[mB] = +0.35, 0.000, 2
    rho[mC], chi[mC], labels[mC] = 0.00, +0.030, 3

    return SyntheticCase(
        name="Model_4_NonCoincident_Safeguard",
        description="Safeguard test: 1 coincident body + 1 gravity-only body + 1 magnetic-only body.",
        mesh=mesh,
        obs_x=obs_x,
        obs_z=obs_z,
        rho_true=rho.ravel(),
        chi_true=chi.ravel(),
        unit_labels=labels.ravel(),
    )
