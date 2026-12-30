"""
Structured 2D subsurface mesh with optional surface topography support.

Coordinate convention (right-handed geophysical frame):
  - x : distance along profile (m), increasing from x_min to x_max
  - z : depth positive DOWNWARD (m). Surface topography z_topo(x) <= 0 or relative datum.
  - Cells are indexed in row-major (nz, nx) order:
      cell_idx = iz * nx + ix
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh2D:
    x_edges: np.ndarray   # shape (nx + 1,)
    z_edges: np.ndarray   # shape (nz + 1,)

    def __post_init__(self):
        self.x_edges = np.asarray(self.x_edges, dtype=np.float64)
        self.z_edges = np.asarray(self.z_edges, dtype=np.float64)
        if np.any(np.diff(self.x_edges) <= 0):
            raise ValueError("x_edges must be strictly increasing.")
        if np.any(np.diff(self.z_edges) <= 0):
            raise ValueError("z_edges must be strictly increasing.")

    @property
    def nx(self) -> int:
        return len(self.x_edges) - 1

    @property
    def nz(self) -> int:
        return len(self.z_edges) - 1

    @property
    def n_cells(self) -> int:
        return self.nx * self.nz

    @property
    def dx(self) -> np.ndarray:
        return np.diff(self.x_edges)

    @property
    def dz(self) -> np.ndarray:
        return np.diff(self.z_edges)

    @property
    def x_centers(self) -> np.ndarray:
        return 0.5 * (self.x_edges[:-1] + self.x_edges[1:])

    @property
    def z_centers(self) -> np.ndarray:
        return 0.5 * (self.z_edges[:-1] + self.z_edges[1:])

    @property
    def dx_mean(self) -> float:
        return float(np.mean(self.dx))

    @property
    def dz_mean(self) -> float:
        return float(np.mean(self.dz))

    def cell_bounds(self):
        """Return flattened (x1, x2, z1, z2) arrays each of shape (n_cells,)."""
        x1_2d, z1_2d = np.meshgrid(self.x_edges[:-1], self.z_edges[:-1])
        x2_2d, z2_2d = np.meshgrid(self.x_edges[1:], self.z_edges[1:])
        return x1_2d.ravel(), x2_2d.ravel(), z1_2d.ravel(), z2_2d.ravel()

    def cell_centers_grid(self):
        """Return (X, Z) 2D meshgrids of shape (nz, nx)."""
        return np.meshgrid(self.x_centers, self.z_centers)

    def cell_areas(self) -> np.ndarray:
        """Return cell cross-sectional areas dx*dz of shape (n_cells,)."""
        dx_2d, dz_2d = np.meshgrid(self.dx, self.dz)
        return (dx_2d * dz_2d).ravel()

    def reshape_2d(self, vec: np.ndarray) -> np.ndarray:
        return np.asarray(vec, dtype=np.float64).reshape(self.nz, self.nx)


def make_uniform_mesh(
    x_min: float,
    x_max: float,
    nx: int,
    z_min: float,
    z_max: float,
    nz: int,
) -> Mesh2D:
    """Create a uniform rectangular 2D mesh."""
    return Mesh2D(
        x_edges=np.linspace(x_min, x_max, nx + 1, dtype=np.float64),
        z_edges=np.linspace(z_min, z_max, nz + 1, dtype=np.float64),
    )


def make_padded_mesh(
    core_x_min: float,
    core_x_max: float,
    dx_core: float,
    z_top: float,
    z_max: float,
    nz: int,
    pad_left: int = 4,
    pad_right: int = 4,
    pad_factor: float = 1.35,
    dz_growth: float = 1.0,
) -> Mesh2D:
    """
    Create a 2D mesh with geometric horizontal padding outside the core profile
    to suppress boundary edge artifacts.
    """
    n_core = max(2, int(round((core_x_max - core_x_min) / dx_core)))
    x_core = np.linspace(core_x_min, core_x_max, n_core + 1)
    dx_actual = float(x_core[1] - x_core[0])

    left_widths = [dx_actual * (pad_factor ** k) for k in range(1, pad_left + 1)]
    x_left = core_x_min - np.cumsum(left_widths)[::-1]

    right_widths = [dx_actual * (pad_factor ** k) for k in range(1, pad_right + 1)]
    x_right = core_x_max + np.cumsum(right_widths)

    x_edges = np.concatenate([x_left, x_core, x_right])

    if abs(dz_growth - 1.0) < 1e-9:
        z_edges = np.linspace(z_top, z_max, nz + 1)
    else:
        weights = dz_growth ** np.arange(nz, dtype=np.float64)
        dzs = (z_max - z_top) * weights / np.sum(weights)
        z_edges = np.concatenate([[z_top], z_top + np.cumsum(dzs)])

    return Mesh2D(x_edges=x_edges, z_edges=z_edges)
