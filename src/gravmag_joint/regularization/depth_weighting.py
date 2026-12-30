"""
Continuous Depth and Sensitivity Weighting (Li & Oldenburg, 1996, 1998, 2000).

Supports smooth, topography-aware depth weighting without flat-floor clipping:
  (a) Geometric depth weighting:
        w(x, z) = ((z_ref + z0) / (z_depth(x, z) + z0))^(beta / 2)
  (b) Sensitivity-based depth weighting (Li & Oldenburg, 2000):
        w_j = (sum_i (w_d,i * A[i, j])^2 + eps)^(gamma / 2)
"""
import numpy as np

from ..mesh import Mesh2D


def geometric_depth_weight(
    mesh: Mesh2D,
    beta: float,
    z0: float | None = None,
    topo_x: np.ndarray | None = None,
    topo_z: np.ndarray | None = None,
    normalize_mode: str = "rms",
) -> np.ndarray:
    """
    Compute continuous geometric depth-weighting vector w of shape (n_cells,).
    """
    X, Z = mesh.cell_centers_grid()
    if topo_x is not None and topo_z is not None:
        tx = np.asarray(topo_x, dtype=np.float64)
        tz = np.asarray(topo_z, dtype=np.float64)
        order = np.argsort(tx)
        z_surf = np.interp(X.ravel(), tx[order], tz[order])
    else:
        z_surf = np.full(mesh.n_cells, mesh.z_edges[0], dtype=np.float64)

    z_depth = np.maximum(Z.ravel() - z_surf, 0.25 * mesh.dz_mean)
    z0_val = 0.5 * mesh.dz_mean if z0 is None else float(z0)
    z_ref = float(np.min(z_depth))

    w = ((z_ref + z0_val) / (z_depth + z0_val)) ** (0.5 * beta)

    if normalize_mode == "rms":
        w = w / np.sqrt(np.mean(w**2))
    elif normalize_mode == "max":
        w = w / np.max(w)
    elif normalize_mode != "none":
        raise ValueError(f"Unknown normalize_mode: {normalize_mode}")

    return w


def sensitivity_depth_weight(
    A: np.ndarray,
    data_weights: np.ndarray | None = None,
    gamma: float = 0.5,
    eps_frac: float = 1e-4,
    normalize_mode: str = "rms",
) -> np.ndarray:
    """
    Compute sensitivity-based depth weighting (Li & Oldenburg, 2000):
      w_j = (sum_i (w_d,i * A_ij)^2 + eps)^(gamma / 2)
    normalized by RMS, max, or unnormalized.
    """
    if data_weights is None:
        Aw = A
    else:
        dw = np.asarray(data_weights, dtype=np.float64)
        Aw = (dw * A) if dw.ndim == 0 else (dw[:, None] * A)
    col_energy = np.sum(Aw * Aw, axis=0)
    max_energy = float(np.max(col_energy)) if col_energy.size > 0 else 0.0
    if max_energy <= 0.0:
        return np.ones(A.shape[1], dtype=np.float64)
    eps = eps_frac * max_energy
    w = (col_energy + eps) ** (0.5 * gamma)

    if normalize_mode == "rms":
        w = w / np.sqrt(np.mean(w**2))
    elif normalize_mode == "max":
        w = w / np.max(w)
    elif normalize_mode != "none":
        raise ValueError(f"Unknown normalize_mode: {normalize_mode}")
    return w


def check_depth_weight_continuity(w: np.ndarray, mesh: Mesh2D) -> dict:
    """Diagnostic verifying depth-weight monotonicity and absence of flat layers."""
    w2d = mesh.reshape_2d(w)
    z_profile = np.mean(w2d, axis=1)
    if len(z_profile) <= 1:
        return {
            "w_min": float(w.min()),
            "w_max": float(w.max()),
            "dynamic_ratio": float(w.max() / max(w.min(), 1e-15)),
            "strictly_decreasing_with_depth": True,
            "flat_layer_fraction": 0.0,
        }
    dz_diffs = np.diff(z_profile)
    flat_frac = float(np.mean(np.abs(dz_diffs) < 1e-6 * np.max(z_profile)))
    return {
        "w_min": float(w.min()),
        "w_max": float(w.max()),
        "dynamic_ratio": float(w.max() / max(w.min(), 1e-15)),
        "strictly_decreasing_with_depth": bool(np.all(dz_diffs < 0)),
        "flat_layer_fraction": flat_frac,
    }
