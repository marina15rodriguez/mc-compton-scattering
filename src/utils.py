"""Compatibility shim — re-exports all public API so the notebooks can do `import utils`."""

from cross_section import get_compton_crosssection          # noqa: F401
from physics import kappa, klein_nishina_pdf as get_pdf, compton_energy_ratio  # noqa: F401
from sampling import (                                       # noqa: F401
    distance_travelled_before_interaction,
    rejection_sampling,
    get_phi,
    get_theta,
    get_direction,
)
from detector import Image, get_detector_position_co        # noqa: F401
