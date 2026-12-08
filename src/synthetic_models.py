"""Progressive synthetic 2D density & susceptibility test models (1 to 3+ bodies).

Designed specifically to validate cross-gradient joint inversion in progressive stages:
  - 'model1_single'     : 1 horizontal prism (fundamental resolution & depth check,
                          positive correlated rho & chi).
  - 'model2_two_prisms' : 2 blocks — 1 horizontal prism + 1 dipping dyke/prism with
                          DIFFERENT density-to-susceptibility ratios (non-proportional
                          amplitudes, similar geometry to Junian 2026 Model 2).
  - 'model3_three_mixed': 3 blocks — geothermal-inspired composite scenario:
                          * Block A (left)  : +rho, +chi (dense magnetic intrusion)
                          * Block B (center): -rho, -chi (hydrothermal fractured / demagnetized upflow)
                          * Block C (right) : +rho, -chi (anti-correlated: hot dense basement
                            demagnetized above Curie temperature / altered rim)
                          Demonstrates that cross-gradient handles BOTH positive AND
                          negative (anti-parallel) gradient coupling where linear petrophysics fails!
  - 'model4_partial'    : 3 blocks with partial structural decoupling (shared intrusion,
                          gravity-only shallow low-density basin/clay cap, magnetic-only dyke)
                          to test robustness against false structural leakage!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .forward import Grid2D


@dataclass
class SyntheticScenario:
    """Container describing a paired 2D synthetic density & susceptibility model."""

    name: str
    title: str
    description: str
    grid: Grid2D
    rho_true: np.ndarray      # shape (nz, nx), g/cm^3
    sus_true: np.ndarray      # shape (nz, nx), SI
    rho_bounds: Tuple[float, float]
    sus_bounds: Tuple[float, float]
    rho_scale: float          # characteristic scale for dimensionless normalization
    sus_scale: float
    allow_negative: bool


def list_available_models() -> Tuple[str, ...]:
    return (
        "model1_single",
        "model2_two_prisms",
        "model3_three_mixed",
        "model4_partial",
    )


def build_synthetic_model(name: str, grid: Grid2D | None = None) -> SyntheticScenario:
    """Construct a named 2D synthetic density & susceptibility benchmark model."""
    if grid is None:
        grid = Grid2D(nx=80, nz=20, dx=100.0, dz=100.0)

    nz, nx = grid.shape
    rho = np.zeros((nz, nx), dtype=float)
    sus = np.zeros((nz, nx), dtype=float)

    if name == "model1_single":
        # 1 horizontal rectangular prism: depth 400-900 m, width 1000 m, centered at x = 4.0 km
        rho[4:9, 35:45] = 0.80   # g/cm^3
        sus[4:9, 35:45] = 0.050  # SI (typical mafic/andesitic intrusion)
        return SyntheticScenario(
            name=name,
            title="Model 1: Single Horizontal Prism (1 Block)",
            description=(
                "1 prisma horizontal (z = 0.4–0.9 km, x = 3.5–4.5 km), "
                "Δρ = +0.80 g/cm³, Δχ = +0.050 SI."
            ),
            grid=grid,
            rho_true=rho,
            sus_true=sus,
            rho_bounds=(0.0, 1.0),
            sus_bounds=(0.0, 0.065),
            rho_scale=0.80,
            sus_scale=0.050,
            allow_negative=False,
        )

    if name == "model2_two_prisms":
        # Block 1: horizontal prism (left), depth 400-900 m, x = 1.9-2.8 km
        rho[4:9, 19:28] = 1.00   # g/cm^3
        sus[4:9, 19:28] = 0.040  # SI (ratio chi/rho = 0.04)

        # Block 2: eastward-dipping prism (right), depth 400-1000 m, width 600 m
        for k, r in enumerate(range(4, 10)):
            c = 49 + k
            rho[r, c:c + 6] = 0.65   # g/cm^3 (weaker density)
            sus[r, c:c + 6] = 0.060  # SI     (stronger susceptibility -> non-proportional!)

        return SyntheticScenario(
            name=name,
            title="Model 2: Horizontal + Dipping Prisms (2 Blocks, Non-Proportional)",
            description=(
                "2 blok (prisma horizontal Δρ=+1.00 g/cm³, Δχ=+0.040 SI; "
                "dyke miring Δρ=+0.65 g/cm³, Δχ=+0.060 SI)."
            ),
            grid=grid,
            rho_true=rho,
            sus_true=sus,
            rho_bounds=(0.0, 1.2),
            sus_bounds=(0.0, 0.075),
            rho_scale=1.00,
            sus_scale=0.060,
            allow_negative=False,
        )

    if name == "model3_three_mixed":
        # 3-block geothermal-inspired scenario with positive, negative, AND anti-correlated blocks
        # Block A (left): intact dense & magnetic basement/intrusion (+rho, +chi)
        rho[4:9, 13:22] = 0.70
        sus[4:9, 13:22] = 0.050

        # Block B (center): hydrothermally altered / fractured upflow zone (-rho, -chi)
        rho[3:8, 35:45] = -0.55
        sus[3:8, 35:45] = -0.040

        # Block C (right): deep hot dense body, demagnetized above Curie point (+rho, -chi)
        rho[5:10, 57:66] = 0.65
        sus[5:10, 57:66] = -0.045

        return SyntheticScenario(
            name=name,
            title="Model 3: Three Geothermal Prisms (Positive, Negative & Anti-Correlated)",
            description=(
                "3 blok: Intrusi padat magnetik (+0.70 g/cm³, +0.050 SI), "
                "zona alterasi/upflow (-0.55 g/cm³, -0.040 SI), "
                "dan tubuh padat terdemagnetisasi (+0.65 g/cm³, -0.045 SI)."
            ),
            grid=grid,
            rho_true=rho,
            sus_true=sus,
            rho_bounds=(-0.80, 0.90),
            sus_bounds=(-0.065, 0.065),
            rho_scale=0.70,
            sus_scale=0.050,
            allow_negative=True,
        )

    if name == "model4_partial":
        # 3-block partial decoupling test (to check whether cross-gradient creates false artifacts)
        # Block A (left): gravity-only shallow low-density sedimentary basin / clay cap
        rho[3:7, 13:24] = -0.60
        sus[3:7, 13:24] = 0.0

        # Block B (center): shared dense & magnetic dipping intrusion
        for k, r in enumerate(range(4, 10)):
            c = 35 + k
            rho[r, c:c + 7] = 0.75
            sus[r, c:c + 7] = 0.055

        # Block C (right): magnetic-only mineralized dyke (negligible density contrast)
        rho[4:9, 59:66] = 0.0
        sus[4:9, 59:66] = 0.050

        return SyntheticScenario(
            name=name,
            title="Model 4: Partial Structural Decoupling (Leakage Stress Test)",
            description=(
                "3 blok: clay cap hanya gravitasi (-0.60 g/cm³, 0 SI), "
                "intrusi bersama (+0.75 g/cm³, +0.055 SI), "
                "dyke hanya magnetik (0 g/cm³, +0.050 SI)."
            ),
            grid=grid,
            rho_true=rho,
            sus_true=sus,
            rho_bounds=(-0.80, 0.95),
            sus_bounds=(-0.015, 0.070),
            rho_scale=0.75,
            sus_scale=0.055,
            allow_negative=True,
        )

    raise ValueError(
        f"Unknown model '{name}'. Choose from {list_available_models()}."
    )


def summarize_scenarios() -> Dict[str, str]:
    return {m: build_synthetic_model(m).description for m in list_available_models()}
