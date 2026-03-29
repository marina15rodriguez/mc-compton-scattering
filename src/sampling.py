"""Monte Carlo sampling: path length, rejection sampling, and scattering angles."""

import numpy as np


def distance_travelled_before_interaction(mu):
    """Sample the path length before a Compton interaction via inversion.

    Uses the inverse-CDF method for an exponential distribution:
        s = -ln(1 - ξ) / μ

    Args:
        mu: linear attenuation coefficient [1/cm]
    Returns:
        path length s [cm]
    """
    xi = np.random.random()
    return -np.log(1.0 - xi) / mu


def rejection_sampling(min_x, max_x, pdf):
    """Accept-reject sampling from a normalised PDF in [min_x, max_x].

    The PDF must be normalised to its own maximum (i.e. lie in [0, 1]).

    Args:
        min_x: lower bound of the sampling range
        max_x: upper bound of the sampling range
        pdf:   callable returning values in [0, 1]

    Returns:
        (accepted: bool, x: float)
    """
    x = np.random.uniform(min_x, max_x)
    y = np.random.uniform(0.0, 1.0)
    return y <= pdf(x), x


def get_phi():
    """Sample the azimuthal angle φ uniformly in [0, 2π].

    Returns:
        φ [radians]
    """
    return np.random.uniform(0.0, 2.0 * np.pi)


def get_theta(tau, k):
    """Compute the polar scattering angle θ from τ and κ.

    From Compton kinematics:
        cos θ = 1 − (1/κ)(1/τ − 1)

    Args:
        tau: energy ratio E'/E  (dimensionless)
        k:   κ = E / m_e c²    (dimensionless)
    Returns:
        θ [radians] in [0, π]
    """
    cos_theta = 1.0 - (1.0 / k) * (1.0 / tau - 1.0)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)   # guard against floating-point noise
    return np.arccos(cos_theta)


def get_direction(phi, theta):
    """Convert spherical angles to a Cartesian unit direction vector.

    The beam travels along +z, so the scattered direction in the lab frame is:
        d = [sin θ cos φ, sin θ sin φ, cos θ]

    Args:
        phi:   azimuthal angle [radians]
        theta: polar angle from beam axis [radians]
    Returns:
        d: (3,) unit vector
    """
    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])
