"""Full Monte Carlo Compton scattering simulation."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from physics import kappa, klein_nishina_pdf
from cross_section import get_compton_crosssection
from sampling import (distance_travelled_before_interaction,
                      rejection_sampling, get_phi, get_theta, get_direction)
from detector import Image, get_detector_position_co


def mc_compton(n, incoming_energy_kev, mu, thickness_slab,
               z_d, xs_detector, ys_detector, pixelsize,
               output_path=None):
    """Simulate N Compton scattering events and record hits on a 2D detector.

    Photons travel along +z and interact stochastically inside a slab of
    thickness `thickness_slab`. Scattered photons are tracked to a flat
    detector at z = z_d.

    Args:
        n:                   number of photon histories
        incoming_energy_kev: incident photon energy [keV]
        mu:                  Compton linear attenuation coefficient [1/cm]
        thickness_slab:      slab thickness [cm]
        z_d:                 detector z position [cm]
        xs_detector:         detector width  [cm]
        ys_detector:         detector height [cm]
        pixelsize:           pixel side length [cm]
        output_path:         save path for the detector image (None → show)

    Returns:
        image: 2D numpy array of photon counts on the detector
    """
    pdf, min_tau, max_tau = klein_nishina_pdf(incoming_energy_kev)
    kappa_v = kappa(incoming_energy_kev)
    im = Image(xs_detector=xs_detector, ys_detector=ys_detector,
               pixelsize=pixelsize)

    n_primary = 0
    n_rejected = 0
    n_out_of_bounce = 0

    for _ in range(n):
        s = distance_travelled_before_interaction(mu)
        if s > thickness_slab:
            n_primary += 1
            continue

        co_i = np.array([0.0, 0.0, s])
        accepted, tau_out = rejection_sampling(min_tau, max_tau, pdf)

        if accepted:
            phi_out   = get_phi()
            theta_out = get_theta(tau_out, kappa_v)
            d         = get_direction(phi_out, theta_out)
            co_e = get_detector_position_co(
                co_i, d,
                z_detector=z_d,
                xs_detector=xs_detector,
                ys_detector=ys_detector,
            )
            if co_e is not None:
                im.add_count(co_e)
            else:
                n_out_of_bounce += 1
        else:
            n_rejected += 1

    # Statistics
    rejection_rate    = 0 if n == n_primary else round(n_rejected / (n - n_primary) * 100)
    out_of_bounce_rate = (0 if n == n_primary + n_rejected
                         else round(n_out_of_bounce / (n - n_primary - n_rejected) * 100))
    primary_rate = round(n_primary / n * 100)

    print(f"  E = {incoming_energy_kev} keV | "
          f"rejection={rejection_rate}% | "
          f"out-of-bounce={out_of_bounce_rate}% | "
          f"primary={primary_rate}%")

    # Plot detector image
    fig, ax = plt.subplots(figsize=(5, 5))
    img = ax.imshow(im.image, cmap="hot", origin="lower")
    plt.colorbar(img, ax=ax, label="Counts")
    ax.set_title(f"Compton detector image — E₀ = {incoming_energy_kev} keV")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    fig.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"  Detector image saved to {output_path}")
    else:
        plt.show()

    return im.image
