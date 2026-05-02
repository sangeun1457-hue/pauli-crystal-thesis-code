# density_ho.py
# 2D isotropic harmonic oscillator (HO) density distribution
# Natural units: hbar = m = omega = kB = 1
# Energy eigenvalues: E_{nx,ny} = nx + ny + 1  (nx,ny = 0,1,2,...)
# Eigenfunctions: psi_{nx,ny}(x,y) = psi_{nx}(x) * psi_{ny}(y)
# Density: rho(x,y) = sum_{nx,ny} f_FD(E) |psi_{nx}(x)|^2 |psi_{ny}(y)|^2
# Display: circular mask applied to square grid

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hermite, factorial
from scipy.optimize import brentq
import os

# ── Output folder ──────────────────────────────────────────────────────────────
OUTDIR = r'D:\Claude\석사논문 관련\code\figures'
os.makedirs(OUTDIR, exist_ok=True)

# ── 1D HO wavefunction (normalized) ───────────────────────────────────────────
def ho_wf_1d(n, x):
    """
    Normalized 1-D harmonic oscillator eigenfunction in natural units.
    psi_n(x) = (2^n n! sqrt(pi))^{-1/2} H_n(x) exp(-x^2/2)
    """
    Hn = hermite(n)                                         # physicists' Hermite
    norm = 1.0 / np.sqrt(float(2**n) * float(factorial(n)) * np.sqrt(np.pi))
    return norm * Hn(x) * np.exp(-0.5 * x**2)

# ── Fermi–Dirac distribution ───────────────────────────────────────────────────
def f_FD(E, mu, T):
    if T == 0:
        return 1.0 if E < mu else 0.0
    return 1.0 / (np.exp((E - mu) / T) + 1.0)

# ── Build list of (nx,ny) states and energies ─────────────────────────────────
def get_states(n_max):
    states   = [(nx, ny) for nx in range(n_max + 1) for ny in range(n_max + 1)]
    energies = np.array([nx + ny + 1.0 for (nx, ny) in states])
    return states, energies

# ── Chemical potential ─────────────────────────────────────────────────────────
def chemical_potential_ho(N, T, n_max):
    states, Es = get_states(n_max)

    if T == 0:
        Es_sorted = np.sort(Es)
        E_N    = Es_sorted[N - 1]
        E_next = Es_sorted[N] if N < len(Es_sorted) else E_N + 1e-10
        return 0.5 * (E_N + E_next)

    def func(mu):
        return N - sum(f_FD(e, mu, T) for e in Es)

    mu_lo = Es.min() - 20 * T
    mu_hi = Es.max() + 20 * T
    return brentq(func, mu_lo, mu_hi, xtol=1e-10)

# ── Density on 2-D grid ────────────────────────────────────────────────────────
def calc_density_ho(X, Y, N, T, n_max):
    """
    Compute rho(x,y) = sum_{nx,ny} f_FD(E_{nx,ny}) |psi_{nx}(x)|^2 |psi_{ny}(y)|^2
    """
    states, Es = get_states(n_max)
    mu = chemical_potential_ho(N, T, n_max)
    print(f"  mu = {mu:.4f}")

    rho = np.zeros_like(X, dtype=float)
    for (nx, ny), E in zip(states, Es):
        f = f_FD(E, mu, T)
        if f < 1e-12:
            continue
        # outer product: psi_x^2 shape (ngrid,1) * psi_y^2 shape (1,ngrid)
        psi_x2 = ho_wf_1d(nx, X[:, 0:1]) ** 2     # (ngrid, 1)
        psi_y2 = ho_wf_1d(ny, Y[0:1, :]) ** 2     # (1, ngrid)
        rho += f * (psi_x2 * psi_y2)

    return rho

# ── Plot with circular mask ────────────────────────────────────────────────────
def plot_and_save(N, T, n_max, label):
    """
    label: string used in filename, e.g. 'T0p0', 'T0p5', 'T1p5'
    """
    print(f"[N={N}, T={T}] Computing...")

    # Grid range: cover ~3*classical turning radius + margin
    L = max(4.5, np.sqrt(2 * N) + 3.5)
    ngrid = 220
    x = np.linspace(-L, L, ngrid)
    y = np.linspace(-L, L, ngrid)
    X, Y = np.meshgrid(x, y, indexing='ij')   # shape (ngrid, ngrid)
    R    = np.sqrt(X**2 + Y**2)

    rho = calc_density_ho(X, Y, N, T, n_max)

    # Circular mask: set outside circle to NaN → shown as white
    R_clip = L * 0.95
    rho_masked = rho.copy()
    rho_masked[R > R_clip] = np.nan

    # ── Figure ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(
        rho_masked.T,                          # transpose: x→col, y→row
        extent=(-L, L, -L, L),
        origin='lower',
        cmap='viridis',
        aspect='equal',
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r'$\rho(x,y)$', fontsize=11)

    # White circle boundary
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(R_clip * np.cos(theta), R_clip * np.sin(theta),
            'w-', linewidth=0.8, zorder=5)

    ax.set_xlabel(r'$x\;[a_0]$', fontsize=12)
    ax.set_ylabel(r'$y\;[a_0]$', fontsize=12)
    T_str = f'$T = {T}\,\hbar\omega/k_B$' if T > 0 else '$T = 0$'
    ax.set_title(f'$N = {N}$,  {T_str}', fontsize=12)
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)

    fname = os.path.join(OUTDIR, f'density_ho_N{N}_{label}.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {fname}")

# ── Run ────────────────────────────────────────────────────────────────────────
# N-series at T = 0
N_list = [1, 3, 5, 7, 8, 15, 22, 30, 40]
for N in N_list:
    n_max = int(np.ceil(np.sqrt(N))) + 10
    plot_and_save(N, T=0, n_max=n_max, label='T0p0')

# Temperature series  (T in units of hbar*omega / kB)
N_temp  = [1, 5, 15]
T_temps = [0, 0.5, 1.5]
T_labels = ['T0p0', 'T0p5', 'T1p5']
for N in N_temp:
    n_max = int(np.ceil(np.sqrt(N))) + 12
    for T, lbl in zip(T_temps, T_labels):
        plot_and_save(N, T=T, n_max=n_max, label=lbl)

print("\nAll density figures done.")
