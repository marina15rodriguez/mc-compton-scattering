# Monte Carlo Compton Scattering Simulation

Monte Carlo simulation of Compton photon scattering through a material slab with 2D detector imaging. Developed as part of the LGBIO2070 course at UCLouvain.

## Overview

The simulation covers the full Compton scattering chain:

1. **Cross-section** — NIST tabulated Compton μ/ρ data, interpolated to the requested energy and scaled by material density
2. **Path length** — exponential sampling via inversion: s = −ln(1−ξ)/μ
3. **Energy ratio τ** — Klein-Nishina differential cross section sampled by rejection sampling
4. **Scattering angles** — φ uniform in [0, 2π]; θ derived from τ via Compton kinematics
5. **Detector imaging** — scattered photons propagated to a flat 2D pixel detector

### Klein-Nishina PDF

The differential cross section in terms of τ = E'/E:

```
f(τ) ∝ 1/τ² + (κ²−2κ−2)/τ + (2κ+1) + κ²τ
```

where κ = E / m_e c². Sampled via accept-reject.

### Compton kinematics

```
cos θ = 1 − (1/κ)(1/τ − 1)
τ_min = 1/(1 + 2κ),  τ_max = 1
```

## Project Structure

```
mc-compton-scattering/
├── src/
│   ├── physics.py        # κ, Klein-Nishina PDF, energy ratio
│   ├── cross_section.py  # NIST cross-section I/O
│   ├── sampling.py       # Path length, rejection sampling, angles
│   ├── detector.py       # Image class, ray–plane intersection
│   ├── simulation.py     # mc_compton() full simulation
│   ├── utils.py          # Re-exports for notebook compatibility
│   └── main.py           # Full pipeline
├── notebooks/
│   ├── MC_Compton_part1.ipynb  # Cross-section, path length, τ sampling
│   └── MC_Compton_part2.ipynb  # Full MC simulation + detector imaging
├── data/                 # Not tracked — NIST cross-section files
├── results/              # Generated plots (not tracked)
├── requirements.txt
└── README.md
```

## Data

Place the following NIST files in `data/`:

| File | Description |
|------|-------------|
| `CrossSection_Compton_Z<Z>.txt` | NIST Compton cross-section table for element Z (columns: E [MeV], μ/ρ [cm²/g]) |

The simulation uses Z=20 (Calcium), ρ=1.63 g/cm³ by default.

## Installation

```bash
git clone https://github.com/marina15rodriguez/mc-compton-scattering.git
cd mc-compton-scattering
pip install -r requirements.txt
```

## Usage

```bash
python src/main.py
```

Results (τ distributions, detector images, path-length histogram) are saved to `results/`.

## Simulated Energies

| Energy | Primary rate | Notes |
|--------|-------------|-------|
| 10 keV | high | Most photons interact near the front |
| 30 keV | moderate | — |
| 120 keV | lower | Wider angular spread |
| 1 MeV  | low | Forward scattering dominates |
| 10 MeV | very low | Strongly forward |

## Authors

Marina Rodríguez — LGBIO2070, UCLouvain
