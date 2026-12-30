"""Typed result containers for single-run and self-adaptive joint inversions."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class InversionResult:
    solver_name: str
    m_g: np.ndarray
    m_m: np.ndarray
    d_g_pred: np.ndarray
    d_m_pred: np.ndarray
    history: dict = field(default_factory=dict)
    final_metrics: dict = field(default_factory=dict)
    runtime_sec: float = 0.0
    setup_time_sec: float = 0.0
    n_iters: int = 0
    converged: bool = False


@dataclass
class AdaptiveInversionResult:
    """Complete provenance and output of the SA-AdaP-CG self-adaptive joint inversion."""
    lambda_g: float
    lambda_m: float
    lambda_cg: float
    eps_g: float
    eps_m: float
    chi2_tol: float
    flag_g: str
    flag_m: str
    uncoupled_result: InversionResult
    joint_result: InversionResult
    dghc_trace: pd.DataFrame
    morozov_log: pd.DataFrame
    total_runtime_sec: float = 0.0
