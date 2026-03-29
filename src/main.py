"""Main script: Monte Carlo Compton scattering simulation pipeline."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_section import get_compton_crosssection
from physics import klein_nishina_pdf, tau_limits, kappa, compton_energy_ratio
from sampling import (distance_travelled_before_interaction,
                      rejection_sampling, get_phi, get_theta)
from simulation import mc_compton

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

ENERGIES_KEV = [10, 30, 120, 1000, 10000]

# ---------------------------------------------------------------------------
# 1. Cross-section and mean free path
# ---------------------------------------------------------------------------
print("=== 1. Cross-section (Z=20, ρ=1.63 g/cm³) ===")
for E in ENERGIES_KEV:
    mu = get_compton_crosssection(E, atomic_number=20, density=1.63,
                                  data_dir=DATA_DIR)
    print(f"  E={E:6d} keV  μ={mu:.4f} cm⁻¹  MFP={1/mu:.2f} cm")

# ---------------------------------------------------------------------------
# 2. Path-length distribution (30 keV)
# ---------------------------------------------------------------------------
print("\n=== 2. Path-length distribution (E=30 keV) ===")
mu30 = get_compton_crosssection(30, 20, 1.63, data_dir=DATA_DIR)
N = 10_000
distances = np.array([distance_travelled_before_interaction(mu30) for _ in range(N)])
print(f"  Mean distance = {distances.mean():.2f} ± {distances.std():.2f} cm  "
      f"(expected {1/mu30:.2f} ± {1/mu30:.2f} cm)")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(distances, bins=100, color="steelblue", edgecolor="none")
ax.set_xlabel("Distance before interaction [cm]")
ax.set_ylabel("Counts")
ax.set_title("Path-length distribution (E=30 keV)")
ax.grid(alpha=0.3)
fig.tight_layout()
plt.savefig(RESULTS_DIR / "path_length_distribution.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Klein-Nishina τ distributions (rejection sampling)
# ---------------------------------------------------------------------------
print("\n=== 3. Klein-Nishina τ distributions ===")
for E in ENERGIES_KEV:
    pdf, min_tau, max_tau = klein_nishina_pdf(E)
    N = 50_000
    accepted = []
    for _ in range(N):
        res, x = rejection_sampling(min_tau, max_tau, pdf)
        if res:
            accepted.append(x)
    accepted = np.array(accepted)
    print(f"  E={E:6d} keV  acceptance={len(accepted)/N*100:.1f}%")

    tau_arr = np.linspace(min_tau, max_tau, 500)
    pdf_arr = pdf(tau_arr)

    fig, ax = plt.subplots(figsize=(7, 4))
    counts, edges, _ = ax.hist(accepted, bins=80, density=True,
                                alpha=0.6, color="steelblue", label="Rejection sampling")
    ax.plot(tau_arr, pdf_arr / np.trapz(pdf_arr, tau_arr),
            color="crimson", linewidth=2, label="Klein-Nishina PDF")
    ax.set_xlabel("τ = E'/E")
    ax.set_ylabel("Probability density")
    ax.set_title(f"Klein-Nishina τ distribution — E₀ = {E} keV")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(RESULTS_DIR / f"tau_distribution_{E}keV.png", dpi=150)
    plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Energy ratio vs scattering angle
# ---------------------------------------------------------------------------
print("\n=== 4. Energy ratio vs scattering angle ===")
theta_deg = np.linspace(0, 180, 1000)
fig, ax = plt.subplots(figsize=(9, 5))
for E in ENERGIES_KEV:
    ratios = compton_energy_ratio(theta_deg, E)
    ax.plot(theta_deg, ratios, label=f"E₀ = {E} keV")
ax.axvline(90, color="gray", linestyle="--", alpha=0.4)
ax.axvline(180, color="gray", linestyle="--", alpha=0.4)
ax.set_xlabel("Scattering angle θ [degrees]")
ax.set_ylabel("Energy ratio E'/E₀")
ax.set_title("Compton scattering: energy ratio vs angle")
ax.legend()
ax.grid(alpha=0.3)
ax.set_ylim(0, 1.1)
fig.tight_layout()
plt.savefig(RESULTS_DIR / "energy_ratio_vs_angle.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Full MC simulation at multiple energies
# ---------------------------------------------------------------------------
print("\n=== 5. Full MC simulation (slab + detector) ===")
for E in ENERGIES_KEV:
    mu = get_compton_crosssection(E, 20, 1.63, data_dir=DATA_DIR)
    mc_compton(
        n=20_000,
        incoming_energy_kev=E,
        mu=mu,
        thickness_slab=2,
        z_d=23,
        xs_detector=100,
        ys_detector=100,
        pixelsize=1,
        output_path=RESULTS_DIR / f"detector_{E}keV.png",
    )

print(f"\nDone. All results saved to {RESULTS_DIR}/")
