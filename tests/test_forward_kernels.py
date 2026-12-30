"""Unit tests for exact 2D and 2.5D gravity and magnetic forward kernels."""
import numpy as np
import pytest

from gravmag_joint.constants import G_SI, GRAV_2D_PREFACTOR_MGAL, UMBUL_NITI_IGRF, GeomagneticField
from gravmag_joint.forward.gravity import gravity_kernel_2d, gravity_kernel_25d
from gravmag_joint.forward.magnetic import (
    magnetic_kernel_2d,
    magnetic_kernel_25d,
    magnetic_tensor_25d,
    unit_vector_profile_frame,
)
from gravmag_joint.mesh import Mesh2D


def _gauss_quad_2d_grav(x1, x2, z1, z2, obs_x, obs_z, nq=20):
    pts, wts = np.polynomial.legendre.leggauss(nq)
    xq = 0.5 * (x2 - x1) * pts + 0.5 * (x2 + x1)
    wx = 0.5 * (x2 - x1) * wts
    zq = 0.5 * (z2 - z1) * pts + 0.5 * (z2 + z1)
    wz = 0.5 * (z2 - z1) * wts
    XX, ZZ = np.meshgrid(xq, zq)
    WW = np.outer(wz, wx)
    out = np.zeros(len(obs_x))
    for i, (xo, zo) in enumerate(zip(obs_x, obs_z, strict=True)):
        dx = XX - xo
        dz = ZZ - zo
        out[i] = GRAV_2D_PREFACTOR_MGAL * np.sum(WW * dz / (dx**2 + dz**2))
    return out


def _gauss_quad_3d_grav_and_mag(x1, x2, Y, z1, z2, obs_x, obs_z, B0, f_vec, m_vec, nq=32):
    pts, wts = np.polynomial.legendre.leggauss(nq)
    xq = 0.5 * (x2 - x1) * pts + 0.5 * (x2 + x1)
    wx = 0.5 * (x2 - x1) * wts
    yq = Y * pts
    wy = Y * wts
    zq = 0.5 * (z2 - z1) * pts + 0.5 * (z2 + z1)
    wz = 0.5 * (z2 - z1) * wts
    XX, YY, ZZ = np.meshgrid(xq, yq, zq, indexing="ij")
    WW = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]

    gz_out = np.zeros(len(obs_x))
    tm_out = np.zeros(len(obs_x))
    for i, (xo, zo) in enumerate(zip(obs_x, obs_z, strict=True)):
        rx, ry, rz = XX - xo, YY, ZZ - zo
        r2 = rx * rx + ry * ry + rz * rz
        r3, r5 = r2**1.5, r2**2.5
        gz_out[i] = (G_SI * 1e8) * np.sum(WW * rz / r3)
        Txx = np.sum(WW * (3 * rx * rx - r2) / r5)
        Tyy = np.sum(WW * (3 * ry * ry - r2) / r5)
        Tzz = np.sum(WW * (3 * rz * rz - r2) / r5)
        Txz = np.sum(WW * (3 * rx * rz) / r5)
        tm_out[i] = (B0 / (4.0 * np.pi)) * (
            f_vec[0] * m_vec[0] * Txx
            + f_vec[1] * m_vec[1] * Tyy
            + f_vec[2] * m_vec[2] * Tzz
            + (f_vec[0] * m_vec[2] + f_vec[2] * m_vec[0]) * Txz
        )
    return gz_out, tm_out


def test_gravity_2d_exact_bouguer_slab_and_quadrature():
    mesh = Mesh2D(x_edges=np.array([200.0, 350.0]), z_edges=np.array([80.0, 200.0]))
    obs_x = np.linspace(-100.0, 650.0, 15)
    obs_z = np.full_like(obs_x, -2.0)

    A_g = gravity_kernel_2d(mesh, obs_x, obs_z)[:, 0]
    ref = _gauss_quad_2d_grav(200.0, 350.0, 80.0, 200.0, obs_x, obs_z, nq=20)
    assert np.linalg.norm(A_g - ref) / np.linalg.norm(ref) < 1e-10

    h = 100.0
    slab = Mesh2D(x_edges=np.array([-1e6, 1e6]), z_edges=np.array([10.0, 10.0 + h]))
    g_slab = gravity_kernel_2d(slab, np.array([0.0]), np.array([0.0]))[0, 0]
    g_bouguer = 2.0 * np.pi * G_SI * 1e8 * h
    assert abs(g_slab - g_bouguer) / g_bouguer < 1e-3


def test_gravity_25d_converges_to_2d_and_matches_3d_quadrature():
    mesh = Mesh2D(x_edges=np.array([200.0, 320.0]), z_edges=np.array([100.0, 220.0]))
    obs_x = np.linspace(0.0, 520.0, 11)
    obs_z = np.full_like(obs_x, -1.5)
    Y = 250.0

    A_25d = gravity_kernel_25d(mesh, obs_x, obs_z, half_strike_y=Y)[:, 0]
    f = unit_vector_profile_frame(-27.42, 0.584, 63.4)
    gz_ref, _ = _gauss_quad_3d_grav_and_mag(
        200.0, 320.0, Y, 100.0, 220.0, obs_x, obs_z, 44213.0, f, f, nq=32
    )
    assert np.linalg.norm(A_25d - gz_ref) / np.linalg.norm(gz_ref) < 1e-10

    A_2d = gravity_kernel_2d(mesh, obs_x, obs_z)[:, 0]
    A_25d_large = gravity_kernel_25d(mesh, obs_x, obs_z, half_strike_y=1e6)[:, 0]
    assert np.linalg.norm(A_25d_large - A_2d) / np.linalg.norm(A_2d) < 1e-6


def test_magnetic_2d_exact_poisson_and_pole_equator_limits():
    mesh = Mesh2D(x_edges=np.array([-10.0, 10.0]), z_edges=np.array([190.0, 210.0]))
    obs_x = np.array([0.0])
    obs_z = np.array([0.0])
    B0, area, z0 = 44213.0, 400.0, 200.0
    expected_pole = B0 * area / (2.0 * np.pi * z0**2)

    t_np = magnetic_kernel_2d(mesh, obs_x, obs_z, GeomagneticField(B0, +90.0, 0.0))[0, 0]
    t_sp = magnetic_kernel_2d(mesh, obs_x, obs_z, GeomagneticField(B0, -90.0, 0.0))[0, 0]
    t_eq = magnetic_kernel_2d(
        mesh, obs_x, obs_z, GeomagneticField(B0, 0.0, 0.0), profile_azimuth_deg=0.0
    )[0, 0]

    assert abs(t_np - expected_pole) / expected_pole < 2e-3
    assert abs(t_sp - expected_pole) / expected_pole < 2e-3
    assert abs(t_eq - (-expected_pole)) / expected_pole < 2e-3


def test_magnetic_25d_laplace_my_component_and_3d_quadrature():
    mesh = Mesh2D(x_edges=np.array([200.0, 320.0]), z_edges=np.array([100.0, 220.0]))
    obs_x = np.linspace(0.0, 520.0, 11)
    obs_z = np.full_like(obs_x, -1.5)
    Y = 250.0

    Txx, Tyy, Tzz, _ = magnetic_tensor_25d(mesh, obs_x, obs_z, half_strike_y=Y)
    assert np.max(np.abs(Txx + Tyy + Tzz)) < 1e-13
    assert np.max(np.abs(Tyy)) > 1e-3

    for az in [0.0, 63.4, 90.0, 117.7]:
        f = unit_vector_profile_frame(
            UMBUL_NITI_IGRF.inclination_deg, UMBUL_NITI_IGRF.declination_deg, az
        )
        A_m = magnetic_kernel_25d(mesh, obs_x, obs_z, Y, UMBUL_NITI_IGRF, profile_azimuth_deg=az)[:, 0]
        _, tm_ref = _gauss_quad_3d_grav_and_mag(
            200.0, 320.0, Y, 100.0, 220.0, obs_x, obs_z, UMBUL_NITI_IGRF.B0_nT, f, f, nq=32
        )
        assert np.linalg.norm(A_m - tm_ref) / max(np.linalg.norm(tm_ref), 1e-12) < 1e-9

    A_2d = magnetic_kernel_2d(mesh, obs_x, obs_z, UMBUL_NITI_IGRF, profile_azimuth_deg=63.4)[:, 0]
    A_big = magnetic_kernel_25d(mesh, obs_x, obs_z, 1e6, UMBUL_NITI_IGRF, profile_azimuth_deg=63.4)[:, 0]
    assert np.linalg.norm(A_big - A_2d) / np.linalg.norm(A_2d) < 1e-6


def test_forward_kernel_input_validation_guards():
    mesh = Mesh2D(x_edges=np.array([0.0, 100.0]), z_edges=np.array([10.0, 60.0]))
    with pytest.raises(ValueError, match="finite"):
        gravity_kernel_2d(mesh, np.array([np.nan]), np.array([-1.0]))
    with pytest.raises(ValueError, match="does not match"):
        gravity_kernel_2d(mesh, np.array([10.0, 20.0, 30.0]), np.array([-1.0, -2.0]))
    with pytest.raises(ValueError, match="strictly above"):
        gravity_kernel_2d(mesh, np.array([50.0]), np.array([25.0]))
    with pytest.raises(ValueError, match="half_strike_y"):
        gravity_kernel_25d(mesh, np.array([50.0]), np.array([-1.0]), half_strike_y=0.0)
    with pytest.raises(ValueError, match="half_strike_y"):
        magnetic_kernel_25d(mesh, np.array([50.0]), np.array([-1.0]), half_strike_y=-5.0, field=UMBUL_NITI_IGRF)
