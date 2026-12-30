"""
2D FFT Reduction to the Pole (RTP), 3D Analytic Signal Amplitude (ASA), and
Tilt Derivative (TDR) following Blakely (1995, Ch. 12), Roest et al. (1992),
Miller & Singh (1994), and low-latitude azimuthal stabilization (Li, 2008).
"""
import numpy as np


def rtp_2d_fft(
    grid_tmi: np.ndarray,
    dx: float,
    dy: float,
    inclination_deg: float,
    declination_deg: float,
    pseudo_inclination_deg: float | None = None,
    pad_fraction: float = 0.5,
) -> np.ndarray:
    """
    Compute 2D FFT Reduction to the Pole (RTP) on a regular grid `grid_tmi`
    indexed as (ny, nx) where axis 0 = Northing (y, increasing with row index)
    and axis 1 = Easting (x, increasing with column index).

    Uses Blakely (1995, Eq. 12.23) for induced magnetization with optional
    low-latitude amplitude stabilization via `pseudo_inclination_deg` (Li, 2008),
    which bounds |Theta| while preserving exact phase. When `pseudo_inclination_deg`
    is None and |I| < 25 deg, a default 30 deg pseudo-inclination is applied.
    """
    data = np.asarray(grid_tmi, dtype=np.float64)
    ny, nx = data.shape
    mean_val = float(np.mean(data))
    centered = data - mean_val

    py = max(16, int(round(pad_fraction * ny)))
    px = max(16, int(round(pad_fraction * nx)))
    padded = np.pad(centered, ((py, py), (px, px)), mode="reflect")
    wy = np.ones(padded.shape[0], dtype=np.float64)
    wx = np.ones(padded.shape[1], dtype=np.float64)
    taper_y = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0, 1, py)))
    taper_x = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0, 1, px)))
    wy[:py] = taper_y
    wy[-py:] = taper_y[::-1]
    wx[:px] = taper_x
    wx[-px:] = taper_x[::-1]
    padded = padded * wy[:, None] * wx[None, :]

    ny_p, nx_p = padded.shape
    kx = 2.0 * np.pi * np.fft.fftfreq(nx_p, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny_p, d=dy)
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)

    inc = np.deg2rad(inclination_deg)
    dec = np.deg2rad(declination_deg)
    mx = np.cos(inc) * np.sin(dec)
    my = np.cos(inc) * np.cos(dec)
    mz = np.sin(inc)

    K_safe = np.where(K > 0.0, K, 1.0)
    # Under NumPy FFT exp(-i(kx*x + ky*y)) with z positive downward,
    # Theta(kx, ky) = mz + i*(mx*kx + my*ky)/k (Blakely, 1995, Eq. 12.23).
    theta = mz + 1j * (mx * KX + my * KY) / K_safe

    eff_pseudo = pseudo_inclination_deg
    if eff_pseudo is None and abs(inclination_deg) < 25.0:
        eff_pseudo = 30.0

    if eff_pseudo is not None and abs(eff_pseudo) > abs(inclination_deg):
        sign_i = -1.0 if inclination_deg < 0.0 else 1.0
        inc_p = np.deg2rad(sign_i * abs(eff_pseudo))
        mx_p = np.cos(inc_p) * np.sin(dec)
        my_p = np.cos(inc_p) * np.cos(dec)
        mz_p = np.sin(inc_p)
        theta_amp = np.abs(mz_p + 1j * (mx_p * KX + my_p * KY) / K_safe)
        phase = np.conj(theta) / np.maximum(np.abs(theta), 1e-12)
        H_rtp = (phase * phase) / np.maximum(theta_amp * theta_amp, 1e-12)
    else:
        theta2 = theta * theta
        H_rtp = np.where(np.abs(theta2) > 1e-12, 1.0 / np.where(np.abs(theta2) > 1e-12, theta2, 1.0), 0.0 + 0.0j)

    H_rtp = np.where(K > 0.0, H_rtp, 1.0 + 0.0j)

    F_tmi = np.fft.fft2(padded)
    rtp_padded = np.real(np.fft.ifft2(F_tmi * H_rtp))
    return rtp_padded[py : py + ny, px : px + nx] + mean_val


def _fft_derivatives_2d(grid_tmi: np.ndarray, dx: float, dy: float):
    """Compute (dT/dx, dT/dy, dT/dz) via reflected-padding 2D FFT."""
    data = np.asarray(grid_tmi, dtype=np.float64)
    ny, nx = data.shape
    py, px = max(16, ny // 2), max(16, nx // 2)
    padded = np.pad(data - np.mean(data), ((py, py), (px, px)), mode="reflect")
    ny_p, nx_p = padded.shape

    kx = 2.0 * np.pi * np.fft.fftfreq(nx_p, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny_p, d=dy)
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)

    F = np.fft.fft2(padded)
    dtdx = np.real(np.fft.ifft2(1j * KX * F))[py : py + ny, px : px + nx]
    dtdy = np.real(np.fft.ifft2(1j * KY * F))[py : py + ny, px : px + nx]
    dtdz = np.real(np.fft.ifft2(K * F))[py : py + ny, px : px + nx]
    return dtdx, dtdy, dtdz


def analytic_signal_2d(grid_tmi: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    Compute 3D Analytic Signal Amplitude (Roest et al., 1992):
      ASA = sqrt((dT/dx)^2 + (dT/dy)^2 + (dT/dz)^2).
    """
    dtdx, dtdy, dtdz = _fft_derivatives_2d(grid_tmi, dx, dy)
    return np.sqrt(dtdx**2 + dtdy**2 + dtdz**2)


def tilt_derivative_2d(grid_tmi: np.ndarray, dx: float, dy: float, degrees: bool = False) -> np.ndarray:
    """
    Compute Tilt Derivative (Miller & Singh, 1994):
      TDR = arctan2(dT/dz, sqrt((dT/dx)^2 + (dT/dy)^2)).
    """
    dtdx, dtdy, dtdz = _fft_derivatives_2d(grid_tmi, dx, dy)
    hgrad = np.hypot(dtdx, dtdy)
    tdr = np.arctan2(dtdz, np.maximum(hgrad, 1e-15))
    return np.rad2deg(tdr) if degrees else tdr
