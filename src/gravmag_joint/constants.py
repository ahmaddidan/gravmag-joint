"""
Physical constants, IGRF parameters, and default configuration for Umbul Niti
(South Lampung) and synthetic benchmark suites.
"""
from dataclasses import dataclass

# Universal physical constants (CODATA 2018 / SI)
G_SI: float = 6.67430e-11          # m^3 kg^-1 s^-2
MU0_SI: float = 4.0 * 3.141592653589793e-7  # T m A^-1

# Exact conversion factor for 2D gravity prism:
# Delta_rho in g/cm^3 (= 1000 kg/m^3), geometry in m -> g_z in mGal (1e5 mGal per m/s^2)
# 2 * G * 1000 * 1e5 = 2 * G * 1e8 mGal * cm^3 / (g * m)
GRAV_2D_PREFACTOR_MGAL: float = 2.0 * G_SI * 1.0e8  # = 0.0133486 mGal cm^3 / (g m)
GRAV_3D_PREFACTOR_MGAL: float = G_SI * 1.0e8        # = 0.0066743 mGal cm^3 / (g m)


@dataclass(frozen=True)
class GeomagneticField:
    """Ambient Earth magnetic field parameters (IGRF)."""
    B0_nT: float = 44213.0         # Total field intensity (nT) at Umbul Niti (2026)
    inclination_deg: float = -27.42 # Positive downward (Southern Hemisphere < 0)
    declination_deg: float = 0.584  # Positive East of North


@dataclass(frozen=True)
class PhysicalBounds:
    """Physically realistic box constraints for volcanic/geothermal crust."""
    rho_min: float = -0.60         # g/cm^3
    rho_max: float = 0.60          # g/cm^3
    chi_min: float = -0.050        # SI (contrast Delta_chi; negative = hydrothermal demagnetization)
    chi_max: float = 0.080         # SI


# Verified Umbul Niti (Desa Jatimulyo, Jati Agung, Lampung Selatan) reference parameters
UMBUL_NITI_IGRF = GeomagneticField(
    B0_nT=44213.0,
    inclination_deg=-27.42,
    declination_deg=0.584,
)

# Verified raw hot spring coordinates (WGS84 / UTM Zone 48S)
# Source 1: AKUISISI_GEOFISIKA_GEOTHERMAL.kml ("Manifesti Air Panas": lon=105.312916, lat=-5.329481)
HOTSPRING_KML_UTM = (534670.41, 9410906.42)
# Source 2: TestPanas.txt inside Geotermal_Gravity_A.rar
HOTSPRING_TESTPANAS_UTM = (534665.0, 9410955.0)
# Bouguer reduction density from Parasnis regression in Worksheet Geotermal.xlsx
UMBUL_NITI_BOUGUER_RHO = 2.0518  # g/cm^3
