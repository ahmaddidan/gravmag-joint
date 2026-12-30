"""
gravmag_joint: Self-Adaptive Preconditioned ADAM Optimization for 2D Locally Normalized
Cross-Gradient Joint Inversion of Gravity and Magnetic Data.
"""

__version__ = "3.0.0"

from .constants import HOTSPRING_KML_UTM, HOTSPRING_TESTPANAS_UTM, UMBUL_NITI_IGRF, GeomagneticField
from .mesh import Mesh2D, make_padded_mesh, make_uniform_mesh

__all__ = [
    "__version__",
    "GeomagneticField",
    "UMBUL_NITI_IGRF",
    "HOTSPRING_KML_UTM",
    "HOTSPRING_TESTPANAS_UTM",
    "Mesh2D",
    "make_uniform_mesh",
    "make_padded_mesh",
]
