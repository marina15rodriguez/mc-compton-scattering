"""Klein-Nishina physics: kappa, PDF, energy ratio, scattering angles."""

import numpy as np
import sympy as sp

# Electron rest energy [eV]
MEC2_EV = 5.11e5


def kappa(energy_kev):
    """Dimensionless photon energy: κ = E / m_e c².

    Args:
        energy_kev: photon energy [keV]
    Returns:
        κ (dimensionless)
    """
    return energy_kev * 1000 / MEC2_EV


def tau_limits(energy_kev):
    """Compute the kinematic limits of τ = E'/E for Compton scattering.

    Args:
        energy_kev: incident photon energy [keV]
    Returns:
        (min_tau, max_tau)
    """
    k = kappa(energy_kev)
    min_tau = 1.0 / (1.0 + 2.0 * k)
    max_tau = 1.0
    return min_tau, max_tau


def klein_nishina_pdf(energy_kev):
    """Build a numerical Klein-Nishina PDF for τ at fixed incident energy.

    The differential cross section in terms of τ = E'/E is proportional to:
        f(τ) = 1/τ² + (κ²−2κ−2)/τ + (2κ+1) + κ²τ

    The returned function is normalised to its maximum value so that it lies
    in [0, 1] — ready for use in rejection sampling.

    Args:
        energy_kev: incident photon energy [keV]

    Returns:
        pdf_func:  callable f(τ) → normalised PDF value
        min_tau:   minimum τ
        max_tau:   maximum τ (= 1)
    """
    k = kappa(energy_kev)
    min_tau, max_tau = tau_limits(energy_kev)

    tau_s = sp.Symbol("tau", real=True, positive=True)
    expr = (1 / tau_s**2
            + (k**2 - 2 * k - 2) / tau_s
            + (2 * k + 1)
            + k**2 * tau_s)

    raw_func = sp.lambdify(tau_s, expr, modules="numpy")

    # Normalise to maximum over the kinematic range
    tau_grid = np.linspace(min_tau, max_tau, 2000)
    max_val = np.max(raw_func(tau_grid))

    def pdf_func(tau):
        return raw_func(tau) / max_val

    return pdf_func, min_tau, max_tau


def compton_energy_ratio(theta_deg, energy_kev):
    """Scattered-to-incident energy ratio τ = E'/E₀ for a given angle.

    Args:
        theta_deg:  scattering angle [degrees]
        energy_kev: incident photon energy [keV]
    Returns:
        τ = E'/E₀  (dimensionless)
    """
    theta = np.deg2rad(theta_deg)
    eps = energy_kev / 511.0  # E₀ / m_e c²  (m_e c² = 511 keV)
    return 1.0 / (1.0 + eps * (1.0 - np.cos(theta)))
