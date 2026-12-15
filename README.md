# Prescription-Dependent Isotropization and Late-Time Breakdown in Inflaton-Coupled Loop Quantum Kantowski-Sachs Cosmogenesis

**Author:** Shlok Bendkule ([ORCID: 0009-0004-8376-4387](https://orcid.org/0009-0004-8376-4387))  
**Version:** v1.0.0 (2026-12-15)

## Overview

We present a high-precision numerical comparison of two Loop Quantum Gravity (LQG) polymerization prescriptions in an inflaton-coupled anisotropic Kantowski-Sachs (R x S^2) black hole interior with a Starobinsky (R^2) plateau potential: improved dynamics (mu-bar scheme) versus bounce-matched trajectory-constant (mu_0/AOS-like) polymerization. Using exact analytic Hamilton's equations verified to < 2.4e-10 against central finite differences and integrated with eighth-order Dormand-Prince (DOP853) conserving the Hamiltonian constraint to |C_H|/H_phi <= 5.7e-14 (mu-bar) and <= 6.6e-11 (const-delta), we uncover a sharp dynamical dichotomy. In the mu-bar scheme, a fiducial bounce (anisotropy shift 0.35 rad, phi_0 = -6.8 M_Pl) drives dimensionless shear sigma^2/(3H^2) down to 5.68e-32 and 2-sphere curvature |Omega_K| down to 4.94e-67 over N_inf = 72.94 inflationary e-folds. By contrast, trajectory-constant polymerization suffers holonomy re-entry (delta_b b -> pi/2) at t ~ 7.68e6 t_Pl, triggering late-time quantum oscillations, shear rebound (sigma^2/(3H^2) -> 0.392), and premature inflationary cutoff at 8.6-8.9 e-folds. Integrating the exact Mukhanov-Sasaki scalar and tensor mode equations for 37 wavenumbers at N_* = 55 yields A_s = 2.100e-9, n_s = 0.9649, alpha_s = -6.21e-4, and r = 0.00355, matching Planck 2018 + BK18.

## Verified Key Results (`v1.0.0`)

| Metric | Improved Dynamics (`mu-bar`) | Constant-`delta` (`mu_0`/AOS-like) |
| :--- | :---: | :---: |
| Fiducial Bounce Density `rho_max / rho_c` | `0.892` | `0.902` |
| Peak Bounce Shear `sigma^2_max` (`t_Pl^-2`) | `1.975` | `1.915` |
| Inflationary e-Folds `N_inf` (`phi_0 = -6.8 M_Pl`, `shift = 0.35 rad`) | **`72.94`** | `8.84` (holonomy breakdown) |
| Final Dimensionless Shear `sigma^2 / (3 H^2)` | `5.68e-32` | `0.392` (rebound) |
| Final 2-Sphere Curvature `|Omega_K|` | `4.94e-67` | `7.99e-11` |
| Max Relative Constraint Violation `|C_H| / H_phi` | `5.68e-14` | `3.79e-11` |
| Primordial Spectrum (`N_* = 55`, 37 exact MS modes) | `A_s = 2.100e-9`, `n_s = 0.9649`, `r = 0.00355` | Excluded (premature cutoff) |

## Repository Structure

- `lqg_ks_cosmogenesis_v1.py` — Self-contained `DOP853` Hamiltonian + Mukhanov–Sasaki solver (~16.5s runtime).
- `paper/LQG_KS_Cosmogenesis_Preprint.pdf` — Compiled 7-page LaTeX preprint (+ `.tex`, `.bib`, and 4 figures).
- `data/v1_results.json` — Complete machine-readable numerical receipt across all 49 phase-space runs and 37 perturbation modes.
- `data/verified_references.json` — 12 DOI-verified peer-reviewed references.
- `docs/index.html` — Interactive zero-backend browser observatory.

## Quick Reproduction

```bash
pip install numpy scipy matplotlib
python3 lqg_ks_cosmogenesis_v1.py
```

## License

- Code: MIT License
- Preprint & Data: CC BY 4.0
