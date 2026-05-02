# Pauli Crystal Thesis — Simulation Code

This repository contains the numerical simulation code used in the M.S. thesis:

> **Semiclassical Effective Potential and Pauli Crystal of Non-interacting Fermions in a 2D Harmonic Trap**
> Sangeun Oh (오상은), M.S. Physics, Sogang University, 2026
> Advisor: Prof. Jeong-Hyuck Park (박정혁)

## Contents

| File | Description |
|------|-------------|
| `density_ho.py` | Computes the single-particle density profile $\rho(\vec{x})$ of $N$ non-interacting fermions in a 2D isotropic harmonic trap, using the Slater-determinant identity $\rho = \sum_n f_{\rm FD}(E_n) \|\psi_n\|^2$. Generates Section 5.2--5.3 figures. |
| `mcmc_circ.py` | Metropolis--Hastings MCMC sampling of the configuration probability $P(X) \propto e^{-\beta_\varphi V_{\rm total}(X)}$, where $V_{\rm total} = V_{\rm trap} + V_{\rm stat}$ with $V_{\rm stat} = -(1/\beta)\ln\det[K_{ab}]$. Generates Section 5.4 figures. |
| `force_figures.py` | Computes and visualizes the statistical force $\vec{F}_a = -\nabla_a V_{\rm stat}$ pairwise structure. Used for Section 3.6 analysis. |

## Dependencies

```
python >= 3.8
numpy
scipy
matplotlib
```

## Usage

```bash
python density_ho.py
python mcmc_circ.py
python force_figures.py
```

Each script generates `.png` / `.pdf` figures in the working directory or `figures/` subfolder.

## Key formulas implemented

- **One-body density (T = 0, harmonic trap):**
  $\rho(x, y) = \sum_{n_x, n_y} f_{\rm FD}(E_{n_x n_y}) |\psi_{n_x}(x)|^2 |\psi_{n_y}(y)|^2$, where $E_{n_x n_y} = \hbar\omega(n_x + n_y + 1)$.

- **Statistical potential (free fermions in harmonic trap):**
  $V_{\rm stat}(\beta_\varphi, X) = -\dfrac{1}{\beta_\varphi} \ln\det\!\left[\exp\!\left(-\dfrac{\|\vec{y}_a - \vec{y}_b\|^2}{2\sinh\varphi}\right)\right]_{a,b=1}^{N}$
  where $\vec{y}_a = \vec{x}_a / a_0$, $a_0 = \sqrt{\hbar/(m\omega)}$, and $\varphi = \beta\hbar\omega$.

- **Total effective potential:**
  $V_{\rm total}(X) = \tfrac{1}{2} m \omega_\varphi^2 |X|^2 + V_{\rm stat}(\beta_\varphi, X)$
  with $\omega_\varphi = \omega/\cosh(\varphi/2)$, $\beta_\varphi = (\sinh\varphi/\varphi)\beta$.

## Citation

If you use this code, please cite the thesis (and the companion paper [Lee2024Pauli] when published).

## License

Free for academic use.
