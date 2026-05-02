# mcmc_circ.py
# Configuration probability via MCMC under effective harmonic potential
# Uses EXACT Mehler kernel for the harmonic trap:
#   K_ab = exp(-|x_a - x_b|^2 / (2 sinh(varphi))),  varphi = beta*hbar*omega
#   V_total = (1/2)*omega_phi^2*|X|^2 + V_stat(beta_phi, X)
# Natural units: hbar = m = omega = kB = 1
# Output: circular 2-D histogram of aligned configurations

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import itertools
import os

OUTDIR = r'D:\Claude\석사논문 관련\code\figures'
os.makedirs(OUTDIR, exist_ok=True)

# ── Physics (natural units) ────────────────────────────────────────────────────
m = omega = kB = hbar = 1.0

def renorm_params(T_phys):
    """Renormalized parameters from the exact Mehler kernel."""
    varphi = 1.0 / T_phys                          # beta * hbar * omega
    beta_phi = np.sinh(varphi)                      # renormalized inverse temp
    omega_phi = 1.0 / np.cosh(varphi / 2.0)         # renormalized frequency
    return varphi, beta_phi, omega_phi

def V_stat(positions, T_phys):
    """Statistical potential using exact Mehler kernel."""
    N = positions.shape[0]
    varphi, beta_phi, _ = renorm_params(T_phys)
    coeff = 1.0 / (2.0 * np.sinh(varphi))           # exact harmonic kernel
    diff  = positions[:, None, :] - positions[None, :, :]
    dist2 = np.sum(diff**2, axis=2)
    K     = np.exp(-coeff * dist2)
    det_val = np.real(np.linalg.det(K))
    if det_val <= 0.0:
        return 1e9
    return -(1.0 / beta_phi) * np.log(det_val)

def V_trap(positions, T_phys):
    """Harmonic trap with renormalized frequency."""
    _, _, omega_phi = renorm_params(T_phys)
    return 0.5 * omega_phi**2 * np.sum(positions**2)

def V_total(positions, T_phys):
    return V_trap(positions, T_phys) + V_stat(positions, T_phys)

# ── Simulated annealing for ground state pattern ────────────────────────────────
def simulated_annealing(N, T_phys, n_steps=250000, T0=0.5, Tf=1e-4,
                        step_size=0.18, seed=None):
    if seed is not None:
        np.random.seed(seed)
    pos = np.random.normal(scale=1.0, size=(N, 2))
    pos -= pos.mean(axis=0)
    V_cur  = V_total(pos, T_phys)
    best_pos, best_V = pos.copy(), V_cur

    for step in range(n_steps):
        T_ann = T0 * (Tf / T0) ** (step / n_steps)
        trial = pos.copy()
        trial[np.random.randint(N)] += np.random.normal(scale=step_size, size=2)
        trial -= trial.mean(axis=0)
        V_tri = V_total(trial, T_phys)
        dV = V_tri - V_cur
        if dV <= 0 or np.random.rand() < np.exp(-dV / T_ann):
            pos, V_cur = trial, V_tri
            if V_cur < best_V:
                best_V, best_pos = V_cur, pos.copy()

    best_pos -= best_pos.mean(axis=0)
    return best_pos, best_V

# ── Shell structure from radii ───────────────────────────────────────────────────
def infer_shells(pattern, gap_factor=2.5):
    r = np.hypot(pattern[:, 0], pattern[:, 1])
    sr = np.sort(r)
    dr = np.diff(sr)
    nonzero = dr[dr > 1e-8]
    if len(nonzero) == 0:
        return [len(pattern)]
    med = np.median(nonzero)
    idx = np.where(dr > gap_factor * med)[0] + 1
    bounds = np.concatenate(([0], idx, [len(pattern)]))
    return list(np.diff(bounds))

def build_shell_indices(positions, shell_sizes):
    r = np.hypot(positions[:, 0], positions[:, 1])
    order = np.argsort(r)
    shells, start = [], 0
    for n in shell_sizes:
        shells.append(order[start:start + n])
        start += n
    return shells

# ── Metropolis sampling ──────────────────────────────────────────────────────────
def metropolis(N, T_phys, n_steps=800000, burn_in=100000,
               sample_interval=40, step_size=0.10, seed=None):
    if seed is not None:
        np.random.seed(seed)
    _, beta_phi, _ = renorm_params(T_phys)
    pos   = np.random.normal(scale=1.0, size=(N, 2))
    V_cur = V_total(pos, T_phys)
    samples, n_acc = [], 0

    for _ in range(burn_in):
        trial = pos.copy()
        trial[np.random.randint(N)] += np.random.normal(scale=step_size, size=2)
        V_tri = V_total(trial, T_phys)
        dV = V_tri - V_cur
        if dV <= 0 or np.random.rand() < np.exp(-beta_phi * dV):
            pos, V_cur = trial, V_tri

    for step in range(n_steps):
        trial = pos.copy()
        trial[np.random.randint(N)] += np.random.normal(scale=step_size, size=2)
        V_tri = V_total(trial, T_phys)
        dV = V_tri - V_cur
        if dV <= 0 or np.random.rand() < np.exp(-beta_phi * dV):
            pos, V_cur = trial, V_tri
            n_acc += 1
        if (step + 1) % sample_interval == 0:
            samples.append((pos - pos.mean(axis=0)).copy())

    print(f"  acc = {n_acc/n_steps:.3f}, samples = {len(samples)}")
    return np.array(samples)

# ── Alignment helpers ────────────────────────────────────────────────────────────
def align_snapshot(snap, pattern, shell_sizes, n_alpha=360, max_perm=6):
    r_snap = np.hypot(snap[:, 0], snap[:, 1])
    phi_snap = np.arctan2(snap[:, 1], snap[:, 0])

    r_pat = np.hypot(pattern[:, 0], pattern[:, 1])
    phi_pat = np.arctan2(pattern[:, 1], pattern[:, 0])

    pat_shells  = build_shell_indices(pattern, shell_sizes)
    snap_shells = build_shell_indices(snap,    shell_sizes)

    k_fold   = shell_sizes[-1]
    alpha_rng = 2.0 * np.pi / max(k_fold, 1)
    alphas    = np.linspace(-alpha_rng / 2, alpha_rng / 2, n_alpha, endpoint=False)

    best_alpha, best_cost = 0.0, np.inf
    for alpha in alphas:
        phi_rot = (phi_snap + alpha + np.pi) % (2 * np.pi) - np.pi
        cost = 0.0
        for sh_idx, (s_idx, p_idx) in enumerate(zip(snap_shells, pat_shells)):
            r_s  = r_snap[s_idx];  th_s = phi_rot[s_idx]
            r_p  = r_pat[p_idx];   th_p = phi_pat[p_idx]
            n_sh = len(r_s)
            if n_sh == 1:
                cost += (r_s[0] - r_p[0])**2
                continue
            ord_s = np.argsort(th_s);  ord_p = np.argsort(th_p)
            r_ss, th_ss = r_s[ord_s], th_s[ord_s]
            r_pp, th_pp = r_p[ord_p], th_p[ord_p]
            if n_sh > max_perm:
                dth = (th_ss - th_pp + np.pi) % (2 * np.pi) - np.pi
                cost += np.sum(dth**2)
            else:
                sh_best = np.inf
                for perm in itertools.permutations(range(n_sh)):
                    p = np.array(perm)
                    dth = ((th_ss[p] - th_pp + np.pi) % (2 * np.pi) - np.pi)
                    c   = np.sum(dth**2)
                    if c < sh_best:
                        sh_best = c
                cost += sh_best
        if cost < best_cost:
            best_cost, best_alpha = cost, alpha

    c, s = np.cos(best_alpha), np.sin(best_alpha)
    R = np.array([[c, -s], [s, c]])
    return snap @ R.T

# ── Circular histogram plot ──────────────────────────────────────────────────────
def plot_circ_hist(x_all, y_all, N, T, fname):
    bins = 160
    H, xe, ye = np.histogram2d(x_all, y_all, bins=bins)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    Xc, Yc = np.meshgrid(xc, yc, indexing='ij')
    Rc = np.sqrt(Xc**2 + Yc**2)

    R_clip = np.percentile(np.sqrt(x_all**2 + y_all**2), 98)
    H_m = H.astype(float)
    H_m[Rc > R_clip] = np.nan

    fig, ax = plt.subplots(figsize=(5, 5))
    lim = R_clip * 1.15
    im = ax.imshow(H_m.T, extent=(xe[0], xe[-1], ye[0], ye[-1]),
                   origin='lower', cmap='jet', aspect='equal')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(R_clip * np.cos(theta), R_clip * np.sin(theta),
            'w-', linewidth=0.9, zorder=5)

    fig.colorbar(im, ax=ax, label='counts', fraction=0.046, pad=0.04)
    ax.axhline(0, ls='--', lw=0.4, color='white', alpha=0.5)
    ax.axvline(0, ls='--', lw=0.4, color='white', alpha=0.5)
    ax.set_aspect('equal')
    T_str = f'$T = {T}$' if T > 0 else '$T \\approx 0$'
    ax.set_title(f'$N = {N}$,  {T_str}', fontsize=12)
    ax.set_xlabel(r'$x\;[a_0]$', fontsize=11)
    ax.set_ylabel(r'$y\;[a_0]$', fontsize=11)

    full = os.path.join(OUTDIR, fname)
    fig.savefig(full, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {full}")

# ── Main loop ────────────────────────────────────────────────────────────────────
def run(N, T_phys, fname, sa_seed=1, mc_seed=2,
        mc_steps=800000, burn_in=100000, sample_interval=40, step_size=0.10,
        T_mc=None):
    """Run SA + MCMC. If T_mc is given, use it for MCMC (different from SA)."""
    T_sa = T_phys
    if T_mc is None:
        T_mc = T_phys

    print(f"\n[N={N}, T_SA={T_sa}, T_MC={T_mc}] SA pattern...")
    pattern, _ = simulated_annealing(N, T_sa, seed=sa_seed)
    shell_sizes = infer_shells(pattern)
    print(f"  shells = {shell_sizes}")

    print(f"[N={N}, T_MC={T_mc}] MCMC...")
    samples = metropolis(N, T_mc,
                         n_steps=mc_steps, burn_in=burn_in,
                         sample_interval=sample_interval,
                         step_size=step_size, seed=mc_seed)

    print(f"[N={N}] Aligning {len(samples)} snapshots...")
    aligned = np.concatenate([
        align_snapshot(s, pattern, shell_sizes, n_alpha=360)[np.newaxis]
        for s in tqdm(samples)
    ], axis=0)

    x_all = aligned[:, :, 0].ravel()
    y_all = aligned[:, :, 1].ravel()
    plot_circ_hist(x_all, y_all, N, T_mc, fname)


# ── N=3 temperature series ───────────────────────────────────────────────────────
cases_N3 = [
    (0.010, 'config_prob_circ_N3_T0.010.png', 0.05),
    (0.100, 'config_prob_circ_N3_T0.100.png', 0.08),
    (0.500, 'config_prob_circ_N3_T0.500.png', 0.10),
    (1.000, 'config_prob_circ_N3_T1.000.png', 0.12),
    (1.500, 'config_prob_circ_N3_T1.500.png', 0.14),
]
for T, fname, ss in cases_N3:
    run(N=3, T_phys=T, fname=fname, step_size=ss)

# ── N=6 ─────────────────────────────────────────────────────────────────────────
run(N=6, T_phys=0.010, fname='config_prob_circ_N6_T0.010.png', step_size=0.05)
run(N=6, T_phys=1.000, fname='config_prob_circ_N6_T1.000.png', step_size=0.12)
run(N=6, T_phys=1.500, fname='config_prob_circ_N6_SA_Tphys1.5_MC_T0.5.png',
    step_size=0.10, T_mc=0.5)

print("\nAll MCMC figures done.")
