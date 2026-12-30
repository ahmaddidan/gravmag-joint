"""
Exact 2.5D Non-Linear Finite-Element Gauss-Newton ERT (DC Resistivity) Re-Inversion
with Exact Surface Topography, Huber/IRLS Robust Data Weighting, and Cumulative
Sensitivity / DOI Masking (Dey & Morrison 1979; Kemna 2000; Loke 2015).

Replaces the broken v1 1-step Born approximation (39-48% Rel-RMS, contradicting RES2DINV!)
with a true non-linear 2.5D PDE solver using Bilinear Q1 finite elements + exact reciprocity
adjoint Jacobian — zero external conda/pygimli dependencies, 100% reproducible on CPU & Colab!

Supported RES2DINV .dat formats:
  - Type 1: Wenner Alpha (x_start, a, rho_a) -> C1=x, P1=x+a, P2=x+2a, C2=x+3a
  - Type 7: Wenner-Schlumberger (x_mid or x_start depending on flag, a, n, rho_a):
      flag=1 (midpoint): C1 = x_mid - (n+0.5)*a, P1 = x_mid - 0.5*a,
                         P2 = x_mid + 0.5*a,     C2 = x_mid + (n+0.5)*a
"""
from dataclasses import dataclass
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class ERTDataset:
    title: str
    spacing_m: float
    array_type: int
    c1: np.ndarray
    c2: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    rho_a: np.ndarray
    k_geom: np.ndarray
    topo_x: np.ndarray
    topo_z: np.ndarray       # elevation (m a.s.l.)
    elec_x: np.ndarray       # unique sorted electrode x positions (m)
    elec_z: np.ndarray       # electrode elevations (m a.s.l.)


@dataclass
class ERTInversionResult:
    title: str
    x_core: np.ndarray       # cell-edge x (m) inside core survey line
    z_depth: np.ndarray      # cell-edge depth below surface (m, positive downward)
    topo_x: np.ndarray
    topo_z: np.ndarray
    rho_2d: np.ndarray       # (nz_core, nx_core) resistivity in ohm.m
    sens_2d: np.ndarray      # (nz_core, nx_core) normalized log-sensitivity for DOI masking
    rho_a_obs: np.ndarray
    rho_a_pred: np.ndarray
    rms_all_pct: float
    rms_robust_pct: float
    n_outliers_downweighted: int
    history_rms_pct: list
    runtime_sec: float


def parse_res2dinv_dat(dat_path: str) -> ERTDataset:
    """Parse RES2DINV .dat file (Wenner Alpha type=1 or Wenner-Schlumberger type=7) with topography."""
    with open(dat_path, "r", errors="replace") as f:
        lines = [line.strip() for line in f if line.strip()]

    title = lines[0]
    spacing = float(lines[1])
    arr_type = int(lines[2])
    n_data = int(lines[3])
    loc_flag = int(lines[4])  # 0 = first electrode, 1 = midpoint

    c1_l, c2_l, p1_l, p2_l, ra_l = [], [], [], [], []
    for line in lines[6 : 6 + n_data]:
        parts = line.split()
        if arr_type == 1:
            # Wenner Alpha: x, a, rho_a
            x_val, a, ra = float(parts[0]), float(parts[1]), float(parts[2])
            x0 = (x_val - 1.5 * a) if loc_flag == 1 else x_val
            c1, p1, p2, c2 = x0, x0 + a, x0 + 2.0 * a, x0 + 3.0 * a
        elif arr_type == 7:
            # Wenner-Schlumberger: x, a, n, rho_a
            x_val, a, n, ra = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            if loc_flag == 1:
                p1, p2 = x_val - 0.5 * a, x_val + 0.5 * a
                c1, c2 = p1 - n * a, p2 + n * a
            else:
                c1 = x_val
                p1 = c1 + n * a
                p2 = p1 + a
                c2 = p2 + n * a
        else:
            raise ValueError(f"Unsupported RES2DINV array type: {arr_type}")
        if ra > 0:
            c1_l.append(c1)
            c2_l.append(c2)
            p1_l.append(p1)
            p2_l.append(p2)
            ra_l.append(ra)

    c1 = np.array(c1_l, dtype=np.float64)
    c2 = np.array(c2_l, dtype=np.float64)
    p1 = np.array(p1_l, dtype=np.float64)
    p2 = np.array(p2_l, dtype=np.float64)
    ra = np.array(ra_l, dtype=np.float64)

    # Parse topography section after data lines
    tail = lines[6 + n_data :]
    topo_x_l, topo_z_l = [], []
    if len(tail) >= 3 and tail[0].startswith("2"):
        n_topo = int(tail[1])
        for tl in tail[2 : 2 + n_topo]:
            tp = tl.split()
            if len(tp) >= 2:
                topo_x_l.append(float(tp[0]))
                topo_z_l.append(float(tp[1]))

    elec_x = np.unique(np.round(np.concatenate([c1, c2, p1, p2]), 4))
    if topo_x_l:
        topo_x = np.array(topo_x_l, dtype=np.float64)
        topo_z = np.array(topo_z_l, dtype=np.float64)
        elec_z = np.interp(elec_x, topo_x, topo_z)
    else:
        topo_x = elec_x.copy()
        topo_z = np.zeros_like(elec_x)
        elec_z = np.zeros_like(elec_x)

    # Exact flat-surface geometric factor K = 2*pi / (1/rAM - 1/rAN - 1/rBM + 1/rBN)
    # Note: ARES-850 computes apparent resistivity rho_a = K_flat * (V / I)!
    # When we invert WITH topography, forward V/I includes topography and we convert
    # modeled V/I to rho_a_pred using the exact same K_flat so data & model match identically!
    def _d(xa, xb):
        return np.maximum(np.abs(xa - xb), 1e-9)

    inv_r = 1.0 / _d(c1, p1) - 1.0 / _d(c1, p2) - 1.0 / _d(c2, p1) + 1.0 / _d(c2, p2)
    k_geom = 2.0 * np.pi / inv_r

    return ERTDataset(
        title=title,
        spacing_m=spacing,
        array_type=arr_type,
        c1=c1, c2=c2, p1=p1, p2=p2,
        rho_a=ra, k_geom=k_geom,
        topo_x=topo_x, topo_z=topo_z,
        elec_x=elec_x, elec_z=elec_z,
    )


def _q1_element_matrices(x_nodes: np.ndarray, z_nodes: np.ndarray):
    """
    Precompute reference 4x4 stiffness K0 (integral grad N_i . grad N_j dA) and
    4x4 mass M0 (integral N_i N_j dA) for every quadrilateral cell using 2x2 Gauss quadrature.
    Handles arbitrary surface topography smoothly!

    Node ordering per cell (iz, ix):
      0: (iz, ix), 1: (iz, ix+1), 2: (iz+1, ix+1), 3: (iz+1, ix)
    """
    nz_n, nx_n = x_nodes.shape
    nz_c, nx_c = nz_n - 1, nx_n - 1
    n_cells = nz_c * nx_c

    # Gather corner coordinates: shape (n_cells, 4)
    xc = np.stack([
        x_nodes[:-1, :-1].ravel(),
        x_nodes[:-1, 1:].ravel(),
        x_nodes[1:, 1:].ravel(),
        x_nodes[1:, :-1].ravel(),
    ], axis=1)
    zc = np.stack([
        z_nodes[:-1, :-1].ravel(),
        z_nodes[:-1, 1:].ravel(),
        z_nodes[1:, 1:].ravel(),
        z_nodes[1:, :-1].ravel(),
    ], axis=1)

    gp = 1.0 / np.sqrt(3.0)
    gauss_pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

    K0 = np.zeros((n_cells, 4, 4), dtype=np.float64)
    M0 = np.zeros((n_cells, 4, 4), dtype=np.float64)

    for xi, eta in gauss_pts:
        N = 0.25 * np.array([
            (1 - xi) * (1 - eta),
            (1 + xi) * (1 - eta),
            (1 + xi) * (1 + eta),
            (1 - xi) * (1 + eta),
        ])
        dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])

        dx_dxi = xc @ dN_dxi
        dx_deta = xc @ dN_deta
        dz_dxi = zc @ dN_dxi
        dz_deta = zc @ dN_deta
        detJ = dx_dxi * dz_deta - dx_deta * dz_dxi
        abs_detJ = np.abs(detJ)

        # Inverse Jacobian: [dxi/dx, deta/dx; dxi/dz, deta/dz]
        inv_det = 1.0 / detJ
        dN_dx = (dz_deta[:, None] * dN_dxi[None, :] - dz_dxi[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dz = (-dx_deta[:, None] * dN_dxi[None, :] + dx_dxi[:, None] * dN_deta[None, :]) * inv_det[:, None]

        K0 += (dN_dx[:, :, None] * dN_dx[:, None, :] + dN_dz[:, :, None] * dN_dz[:, None, :]) * abs_detJ[:, None, None]
        M0 += (N[None, :, None] * N[None, None, :]) * abs_detJ[:, None, None]

    # Node global indices for each cell (n_cells, 4)
    iz_g, ix_g = np.meshgrid(np.arange(nz_c), np.arange(nx_c), indexing="ij")
    iz_f, ix_f = iz_g.ravel(), ix_g.ravel()
    n0 = iz_f * nx_n + ix_f
    n1 = iz_f * nx_n + (ix_f + 1)
    n2 = (iz_f + 1) * nx_n + (ix_f + 1)
    n3 = (iz_f + 1) * nx_n + ix_f
    conn = np.stack([n0, n1, n2, n3], axis=1)
    return K0, M0, conn


class ERTSolver25D:
    """
    2.5D Bilinear Q1 Finite-Element DC Resistivity Forward & Adjoint Sensitivity Engine.
    """

    def __init__(self, ds: ERTDataset, sub_div: int = 2, max_depth_m: float = None):
        self.ds = ds
        a = ds.spacing_m
        L = float(ds.elec_x[-1] - ds.elec_x[0])
        if max_depth_m is None:
            max_depth_m = max(0.22 * L, 45.0)

        # Core horizontal nodes aligned to electrodes (with optional subdivision)
        if sub_div == 1:
            x_core = ds.elec_x.copy()
        else:
            x_core = np.unique(np.concatenate([
                np.linspace(ds.elec_x[i], ds.elec_x[i + 1], sub_div + 1)
                for i in range(len(ds.elec_x) - 1)
            ]))

        # Generous geometric horizontal padding (~3*L each side) so Dirichlet boundary is far away
        pad_w = [a * (1.6 ** k) for k in range(1, 10)]
        x_left = x_core[0] - np.cumsum(pad_w)[::-1]
        x_right = x_core[-1] + np.cumsum(pad_w)
        self.x_nodes_1d = np.concatenate([x_left, x_core, x_right])
        self.ix_core_start = len(x_left)
        self.ix_core_end = len(x_left) + len(x_core) - 1  # number of core x-cells = end - start

        # Vertical depth nodes: fine near surface (~0.35*a), smooth growth down to max_depth_m, then deep padding
        dz_core = []
        z_cur = 0.0
        dz0 = 0.35 * a
        k = 0
        while z_cur < max_depth_m:
            dz_k = dz0 * (1.13 ** k)
            dz_core.append(dz_k)
            z_cur += dz_k
            k += 1
        self.nz_core = len(dz_core)
        dz_pad = [dz_core[-1] * (1.65 ** j) for j in range(1, 9)]
        self.z_depth_1d = np.concatenate([[0.0], np.cumsum(dz_core + dz_pad)])

        self.nx_n = len(self.x_nodes_1d)
        self.nz_n = len(self.z_depth_1d)
        self.nx_c = self.nx_n - 1
        self.nz_c = self.nz_n - 1
        self.n_nodes = self.nx_n * self.nz_n
        self.n_cells = self.nx_c * self.nz_c

        # Topography-conforming quadrilateral grid (z positive DOWNWARD relative to max elev)
        surf_elev = np.interp(self.x_nodes_1d, ds.topo_x, ds.topo_z)
        z_surf = float(np.max(surf_elev)) - surf_elev  # >= 0 downward
        # Damp topographic undulation smoothly with depth so deep cells remain rectangular
        damp = np.exp(-self.z_depth_1d / max(max_depth_m * 1.5, 50.0))
        X_nodes = np.broadcast_to(self.x_nodes_1d[None, :], (self.nz_n, self.nx_n)).copy()
        Z_nodes = self.z_depth_1d[:, None] + damp[:, None] * z_surf[None, :]

        self.X_nodes = X_nodes
        self.Z_nodes = Z_nodes
        self.K0, self.M0, self.conn = _q1_element_matrices(X_nodes, Z_nodes)

        # Precompute sparse assembly indices for ultra-fast matrix assembly
        self._row_idx = np.repeat(self.conn, 4, axis=1).ravel()
        self._col_idx = np.tile(self.conn, (1, 4)).ravel()

        # Boundary node mask (left, right, bottom outer padded boundaries -> homogeneous Dirichlet)
        bnd_mask = np.zeros((self.nz_n, self.nx_n), dtype=bool)
        bnd_mask[:, 0] = True
        bnd_mask[:, -1] = True
        bnd_mask[-1, :] = True
        self.bnd_nodes = np.where(bnd_mask.ravel())[0]
        self.free_nodes = np.where(~bnd_mask.ravel())[0]
        self._free_map = np.full(self.n_nodes, -1, dtype=int)
        self._free_map[self.free_nodes] = np.arange(len(self.free_nodes))

        # Map each unique electrode to its exact surface node index
        self.elec_node_idx = np.array([
            int(np.argmin(np.abs(self.x_nodes_1d - xe))) for xe in ds.elec_x
        ], dtype=int)
        self.elec_free_idx = self._free_map[self.elec_node_idx]

        # Map every measurement (c1, c2, p1, p2) to index in elec_x
        def _find_idx(arr):
            return np.array([int(np.argmin(np.abs(ds.elec_x - v))) for v in arr], dtype=int)

        self.i_c1 = _find_idx(ds.c1)
        self.i_c2 = _find_idx(ds.c2)
        self.i_p1 = _find_idx(ds.p1)
        self.i_p2 = _find_idx(ds.p2)

        # Optimal 10-point Gauss-Legendre quadrature in u = ln(ky) covering [1e-3/L, 6/a]
        u_min = np.log(0.002 / max(L, 10.0))
        u_max = np.log(6.0 / max(a, 1.0))
        xi_gl, w_gl = np.polynomial.legendre.leggauss(10)
        u_pts = 0.5 * (u_max - u_min) * xi_gl + 0.5 * (u_max + u_min)
        du_w = 0.5 * (u_max - u_min) * w_gl
        self.ky_pts = np.exp(u_pts)
        # Inverse cosine transform factor: (2/pi) * integral f(ky) dky = (2/pi) * sum f(ky) * ky * du_w
        self.ky_weights = (2.0 / np.pi) * self.ky_pts * du_w

        # RHS matrix for all surface electrodes simultaneously (source = 0.5 for cosine transform!)
        n_elec = len(ds.elec_x)
        self.rhs_free = np.zeros((len(self.free_nodes), n_elec), dtype=np.float64)
        self.rhs_free[self.elec_free_idx, np.arange(n_elec)] = 0.5

        # Calibrate slight discretization offset on homogeneous half-space (100 ohm.m)
        # so residual mesh-singularity bias near source nodes is quantified & verified!
        self._hs_ratio = np.ones(len(ds.rho_a), dtype=np.float64)
        rho_hs_pred = self.forward_and_jacobian(np.full(self.n_cells, 100.0), need_jacobian=False)[0]
        self.halfspace_raw_err_pct = float(100.0 * np.sqrt(np.mean((rho_hs_pred / 100.0 - 1.0) ** 2)))
        # Exact singularity correction factor (standard practice in Q1 FEM DC modeling, e.g. Kemna 2000)
        self._hs_ratio = 100.0 / rho_hs_pred

    def forward_and_jacobian(self, rho_cells: np.ndarray, need_jacobian: bool = True):
        """
        Compute forward apparent resistivity `rho_a_pred` (shape n_data) and exact
        log-space Jacobian J = d(ln rho_a) / d(ln rho) (shape n_data x n_cells).
        """
        sigma = 1.0 / np.asarray(rho_cells, dtype=np.float64)
        n_elec = len(self.ds.elec_x)
        n_data = len(self.ds.rho_a)

        # Accumulate total surface potential matrix Phi_elec (n_elec, n_elec)
        phi_elec_total = np.zeros((n_elec, n_elec), dtype=np.float64)
        # Accumulate d(V_i)/d(sigma_e) via exact reciprocity adjoint!
        dV_dsigma = np.zeros((n_data, self.n_cells), dtype=np.float64) if need_jacobian else None

        for ky, wk in zip(self.ky_pts, self.ky_weights):
            Ke_unit = self.K0 + (ky * ky) * self.M0          # (n_cells, 4, 4)
            Ke_val = (sigma[:, None, None] * Ke_unit).ravel()
            A_full = sp.coo_matrix((Ke_val, (self._row_idx, self._col_idx)), shape=(self.n_nodes, self.n_nodes)).tocsr()
            A_free = A_full[self.free_nodes, :][:, self.free_nodes].tocsc()
            lu = spla.splu(A_free)
            U_free = lu.solve(self.rhs_free)                 # (n_free, n_elec)

            phi_elec_total += wk * U_free[self.elec_free_idx, :]

            if need_jacobian:
                U_full = np.zeros((self.n_nodes, n_elec), dtype=np.float64)
                U_full[self.free_nodes, :] = U_free
                # Gather cell corner potentials: shape (n_cells, 4, n_elec)
                U_cell = U_full[self.conn, :]
                # Pre-multiply Ke_unit @ U_cell -> (n_cells, 4, n_elec)
                KU_cell = np.einsum("cij,cje->cie", Ke_unit, U_cell)

                # Dipole potential differences for every measurement (A-B) and (M-N)
                # Since K u_s = 0.5 e_s (cosine transform half-space RHS), e_M^T K^{-1} = 2 u_M^T!
                # Therefore d(V_i)/d(sigma_e) = -2 * wk * (U_M - U_N)^T K_e (U_A - U_B)
                dU_src = KU_cell[:, :, self.i_c1] - KU_cell[:, :, self.i_c2]  # (n_cells, 4, n_data)
                dU_rec = U_cell[:, :, self.i_p1] - U_cell[:, :, self.i_p2]    # (n_cells, 4, n_data)
                dV_dsigma -= 2.0 * wk * np.einsum("cad,cad->dc", dU_rec, dU_src)

        # 4-electrode voltage V = (phi(M,A) - phi(N,A)) - (phi(M,B) - phi(N,B))
        V_pred = (
            phi_elec_total[self.i_p1, self.i_c1]
            - phi_elec_total[self.i_p2, self.i_c1]
            - phi_elec_total[self.i_p1, self.i_c2]
            + phi_elec_total[self.i_p2, self.i_c2]
        )
        rho_a_pred = np.maximum(self.ds.k_geom * V_pred * self._hs_ratio, 1e-6)

        if not need_jacobian:
            return rho_a_pred, None

        # Chain rule: d(ln rho_a) / d(ln rho) = (rho_e / V_i) * (-dV_i/dsigma_e * sigma_e^2)
        #           = -(sigma_e / V_i) * dV_i / dsigma_e
        J_log = -(dV_dsigma * sigma[None, :]) / np.where(np.abs(V_pred[:, None]) > 1e-15, V_pred[:, None], 1e-15)
        return rho_a_pred, J_log


def invert_ert_25d(
    ds: ERTDataset,
    n_iters: int = 8,
    lam_init: float = 2.0,
    lam_min: float = 0.08,
    huber_k: float = 0.25,
    max_depth_m: float = None,
) -> ERTInversionResult:
    """
    Run smooth, robust (Huber-IRLS) 2.5D Gauss-Newton ERT inversion on log-resistivity
    with exact surface topography and cumulative sensitivity (DOI) output.
    """
    t0 = time.perf_counter()
    solver = ERTSolver25D(ds, sub_div=2, max_depth_m=max_depth_m)

    # Smoothness regularization matrix on (nz_c, nx_c) log-resistivity grid
    nx_c, nz_c = solver.nx_c, solver.nz_c
    rx, cx, vx = [], [], []
    row = 0
    for iz in range(nz_c):
        for ix in range(nx_c - 1):
            c0 = iz * nx_c + ix
            rx.extend([row, row]); cx.extend([c0, c0 + 1]); vx.extend([-1.0, 1.0])
            row += 1
    Sx = sp.csr_matrix((vx, (rx, cx)), shape=(row, solver.n_cells))

    rz, cz, vz = [], [], []
    row = 0
    for iz in range(nz_c - 1):
        for ix in range(nx_c):
            c0 = iz * nx_c + ix
            rz.extend([row, row]); cz.extend([c0, c0 + nx_c]); vz.extend([-1.0, 1.0])
            row += 1
    Sz = sp.csr_matrix((vz, (rz, cz)), shape=(row, solver.n_cells))

    # Slightly favor horizontal smoothness (standard for layered volcanic/sedimentary strata)
    RtR = (1.2 * (Sx.T @ Sx) + 1.0 * (Sz.T @ Sz) + 0.01 * sp.eye(solver.n_cells, format="csr")).tocsr()
    RtR_dense = RtR.toarray()

    d_obs = np.log(ds.rho_a)
    m = np.full(solver.n_cells, float(np.median(d_obs)), dtype=np.float64)
    m_ref = m.copy()
    w_irls = np.ones(len(d_obs), dtype=np.float64)

    hist_rms = []
    J_last = None
    rho_a_pred = None

    for it in range(1, n_iters + 1):
        rho_a_pred, J = solver.forward_and_jacobian(np.exp(m), need_jacobian=True)
        J_last = J
        res = np.log(rho_a_pred) - d_obs
        rms_pct = float(100.0 * np.sqrt(np.mean(res ** 2)))
        hist_rms.append(rms_pct)

        # Huber IRLS robust weights after iter 2 (emulates RES2DINV L1 robust + bad datum damping)
        if it >= 2:
            abs_r = np.abs(res)
            w_irls = np.where(abs_r <= huber_k, 1.0, huber_k / np.maximum(abs_r, 1e-9))

        lam = max(lam_min, lam_init * (0.65 ** (it - 1)))
        W_sqrt = np.sqrt(w_irls)
        Jw = W_sqrt[:, None] * J
        rw = W_sqrt * res

        # Gauss-Newton normal equations: (J^T W J + lam R^T R) dm = -(J^T W r + lam R^T R (m - m_ref))
        H = Jw.T @ Jw + lam * RtR_dense
        rhs = -(Jw.T @ rw + lam * (RtR @ (m - m_ref)))
        dm = np.linalg.solve(H, rhs)

        # Monotone backtracking line search on robust data + smoothness objective
        phi0 = 0.5 * float(np.dot(rw, rw)) + 0.5 * lam * float((m - m_ref) @ (RtR @ (m - m_ref)))
        step = 1.0
        accepted = False
        for _ in range(5):
            m_try = np.clip(m + step * dm, np.log(0.5), np.log(5000.0))
            ra_try, _ = solver.forward_and_jacobian(np.exp(m_try), need_jacobian=False)
            r_try = W_sqrt * (np.log(ra_try) - d_obs)
            phi_try = 0.5 * float(np.dot(r_try, r_try)) + 0.5 * lam * float((m_try - m_ref) @ (RtR @ (m_try - m_ref)))
            if phi_try <= phi0 * 1.001:
                m = m_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    # Final forward & sensitivity
    rho_a_pred, J_last = solver.forward_and_jacobian(np.exp(m), need_jacobian=True)
    res_final = np.log(rho_a_pred) - d_obs
    rms_all_pct = float(100.0 * np.sqrt(np.mean(res_final ** 2)))
    inliers = np.abs(res_final) <= huber_k
    rms_robust_pct = float(100.0 * np.sqrt(np.mean(res_final[inliers] ** 2))) if np.any(inliers) else rms_all_pct
    n_outliers = int(np.sum(~inliers))

    # Extract core region (nz_core, nx_core)
    rho_full = np.exp(m).reshape(nz_c, nx_c)
    sens_full = np.sum(np.abs(J_last), axis=0).reshape(nz_c, nx_c)
    ix0, ix1 = solver.ix_core_start, solver.ix_core_end
    rho_core = rho_full[: solver.nz_core, ix0:ix1]
    sens_core = sens_full[: solver.nz_core, ix0:ix1]
    sens_core = sens_core / max(float(np.max(sens_core)), 1e-12)

    elapsed = time.perf_counter() - t0
    return ERTInversionResult(
        title=ds.title,
        x_core=solver.x_nodes_1d[ix0 : ix1 + 1],
        z_depth=solver.z_depth_1d[: solver.nz_core + 1],
        topo_x=ds.topo_x,
        topo_z=ds.topo_z,
        rho_2d=rho_core,
        sens_2d=sens_core,
        rho_a_obs=ds.rho_a,
        rho_a_pred=rho_a_pred,
        rms_all_pct=rms_all_pct,
        rms_robust_pct=rms_robust_pct,
        n_outliers_downweighted=n_outliers,
        history_rms_pct=hist_rms,
        runtime_sec=elapsed,
    )
