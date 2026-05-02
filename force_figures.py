# force_figures.py
# Generate force visualization figures matching the published paper
# Fig.1: N=6 pairwise forces at V_total minimum
# Fig.2: N=55 pairwise forces at V_total minimum
# Fig.3: Temperature dependence of forces (N=6, N=55)
# Fig.4: (N,T) phase diagram
# Natural units: hbar = m = omega = kB = 1

import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import os

OUTDIR = r'D:\Claude\석사논문 관련\code\figures'
os.makedirs(OUTDIR, exist_ok=True)

# ── Physics ────────────────────────────────────────────────────────────────
def renorm(phi):
    beta_phi = np.sinh(phi)
    omega_phi = 1.0 / np.cosh(phi / 2.0)
    return beta_phi, omega_phi

def K_matrix(pos, phi):
    beta_phi, _ = renorm(phi)
    diff = pos[:, None, :] - pos[None, :, :]
    dist2 = np.sum(diff**2, axis=2)
    return np.exp(-dist2 / (2.0 * beta_phi))

def V_stat(pos, phi):
    beta_phi, _ = renorm(phi)
    K = K_matrix(pos, phi)
    det_val = np.real(np.linalg.det(K))
    if det_val <= 0:
        return 1e12
    return -(1.0 / beta_phi) * np.log(det_val)

def V_trap(pos, phi):
    _, omega_phi = renorm(phi)
    return 0.5 * omega_phi**2 * np.sum(pos**2)

def V_total(pos_flat, N, phi):
    pos = pos_flat.reshape(N, 2)
    return V_trap(pos, phi) + V_stat(pos, phi)

def V_total_grad(pos_flat, N, phi):
    eps = 1e-6
    grad = np.zeros_like(pos_flat)
    v0 = V_total(pos_flat, N, phi)
    for i in range(len(pos_flat)):
        pos_flat[i] += eps
        grad[i] = (V_total(pos_flat, N, phi) - v0) / eps
        pos_flat[i] -= eps
    return grad

# ── Minimization ───────────────────────────────────────────────────────────
def find_minimum(N, phi, n_seeds=200):
    best_V, best_pos = np.inf, None
    for seed in range(n_seeds):
        rng = np.random.RandomState(seed)
        r = rng.uniform(0, np.sqrt(2*N), N)
        theta = rng.uniform(0, 2*np.pi, N)
        x0 = np.column_stack([r*np.cos(theta), r*np.sin(theta)])
        x0 -= x0.mean(axis=0)
        res = minimize(V_total, x0.ravel(), args=(N, phi), method='L-BFGS-B',
                       jac=lambda x, N, phi: V_total_grad(x, N, phi),
                       options={'maxiter': 2000, 'ftol': 1e-12})
        if res.fun < best_V:
            best_V = res.fun
            best_pos = res.x.reshape(N, 2)
    best_pos -= best_pos.mean(axis=0)
    return best_pos, best_V

# ── Pairwise forces ────────────────────────────────────────────────────────
def compute_pairwise_forces(pos, phi):
    N = pos.shape[0]
    K = K_matrix(pos, phi)
    Kinv = np.linalg.inv(K)
    beta_phi, _ = renorm(phi)
    forces = np.zeros((N, N, 2))
    for a in range(N):
        for b in range(N):
            if a == b:
                continue
            coeff = 2.0 / beta_phi
            forces[a, b] = coeff * (pos[b] - pos[a]) * Kinv[a, b] * K[a, b]
    return forces

def classify_forces(forces):
    N = forces.shape[0]
    att_pairs, rep_pairs = [], []
    for a in range(N):
        for b in range(a+1, N):
            f_ab = forces[a, b]
            direction = pos_global[b] - pos_global[a]
            dot = np.dot(f_ab, direction)
            mag = np.linalg.norm(f_ab)
            if dot > 0:
                att_pairs.append((a, b, mag))
            else:
                rep_pairs.append((a, b, mag))
    return att_pairs, rep_pairs

# ── Fig 1 & 2: Force arrows ───────────────────────────────────────────────
def plot_force_arrows(pos, phi, N, fname):
    forces = compute_pairwise_forces(pos, phi)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax_idx, ax in enumerate(axes):
        ax.set_aspect('equal')
        ax.scatter(pos[:, 0], pos[:, 1], s=60, c='black', zorder=5)

        if ax_idx == 0:
            # All pairwise forces
            for a in range(N):
                for b in range(a+1, N):
                    f = forces[a, b]
                    d = pos[b] - pos[a]
                    dot = np.dot(f, d)
                    mag = np.linalg.norm(f)
                    if mag < 1e-10:
                        continue
                    color = 'red' if dot > 0 else 'blue'
                    lw = min(3.0, 0.3 + 2.5 * mag / max(1e-10, np.max(np.linalg.norm(forces, axis=2))))
                    ax.plot([pos[a, 0], pos[b, 0]], [pos[a, 1], pos[b, 1]],
                            color=color, linewidth=lw, alpha=0.6)
            ax.set_title(f'$N = {N}$', fontsize=13)
        else:
            # Dominant force on each particle
            n_att, n_rep = 0, 0
            for a in range(N):
                best_b, best_mag = -1, 0
                for b in range(N):
                    if a == b:
                        continue
                    mag = np.linalg.norm(forces[a, b])
                    if mag > best_mag:
                        best_mag = mag
                        best_b = b
                if best_b >= 0:
                    f = forces[a, best_b]
                    d = pos[best_b] - pos[a]
                    dot = np.dot(f, d)
                    color = 'red' if dot > 0 else 'blue'
                    if dot > 0:
                        n_att += 1
                    else:
                        n_rep += 1
                    ax.plot([pos[a, 0], pos[best_b, 0]], [pos[a, 1], pos[best_b, 1]],
                            color=color, linewidth=1.5, alpha=0.8)
            ax.set_title(f'$N = {N}$\nAttractive / Repulsive', fontsize=12)
            ax.legend([plt.Line2D([0],[0],color='red',lw=2),
                       plt.Line2D([0],[0],color='blue',lw=2)],
                      ['Attractive', 'Repulsive'], fontsize=9, loc='upper right')

        ax.set_xlabel(r'$x/a_0$', fontsize=11)
        ax.set_ylabel(r'$y/a_0$', fontsize=11)
        margin = np.max(np.abs(pos)) * 1.3
        ax.set_xlim(-margin, margin)
        ax.set_ylim(-margin, margin)
        ax.axhline(0, ls='--', lw=0.3, color='gray')
        ax.axvline(0, ls='--', lw=0.3, color='gray')

    fig.suptitle(f'$\\varphi = {phi}$  ($k_BT/\\hbar\\omega = {1/phi:.2f}$)', fontsize=12, y=1.02)
    fig.tight_layout()
    path = os.path.join(OUTDIR, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {path}")

# ── Fig 3: Temperature dependence ─────────────────────────────────────────
def plot_force_temperature(N, phi_range, fname):
    phis = np.linspace(phi_range[0], phi_range[1], 30)
    temps = 1.0 / phis

    sum_att, sum_rep, max_force, max_type = [], [], [], []
    n_att_list, n_rep_list = [], []

    for phi in phis:
        print(f"  N={N}, phi={phi:.2f}...")
        pos, _ = find_minimum(N, phi, n_seeds=100)
        forces = compute_pairwise_forces(pos, phi)

        s_att, s_rep = 0.0, 0.0
        n_a, n_r = 0, 0
        best_mag, best_type = 0.0, 'rep'

        for a in range(N):
            for b in range(a+1, N):
                f = forces[a, b]
                d = pos[b] - pos[a]
                dot = np.dot(f, d)
                mag = np.linalg.norm(f)
                if dot > 0:
                    s_att += mag
                    n_a += 1
                else:
                    s_rep += mag
                    n_r += 1
                if mag > best_mag:
                    best_mag = mag
                    best_type = 'att' if dot > 0 else 'rep'

        sum_att.append(s_att)
        sum_rep.append(s_rep)
        max_force.append(best_mag)
        max_type.append(best_type)
        n_att_list.append(n_a)
        n_rep_list.append(n_r)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # (a) Force sums
    ax = axes[0, 0]
    ax.semilogy(temps, np.array(sum_att) + np.array(sum_rep), 'k-', label='Total')
    ax.semilogy(temps, sum_att, 'r-', label='Attractive')
    ax.semilogy(temps, sum_rep, 'b-', label='Repulsive')
    ax.set_xlabel(r'$k_BT / \hbar\omega$')
    ax.set_ylabel(r'$\sum |F_{b \to a}|$')
    ax.legend(fontsize=8)
    ax.set_title('(a)', fontsize=11)

    # (b) r_min
    ax = axes[0, 1]
    r_mins = []
    for phi in phis:
        pos, _ = find_minimum(N, phi, n_seeds=50)
        r_mins.append(np.min(np.hypot(pos[:, 0], pos[:, 1])))
    ax.plot(temps, r_mins, 'ko-', markersize=3)
    ax.set_xlabel(r'$k_BT / \hbar\omega$')
    ax.set_ylabel(r'$r_{\min} / a_0$')
    ax.set_title('(b)', fontsize=11)

    # (c) Max pairwise force
    ax = axes[1, 0]
    for i, (t, mf, mt) in enumerate(zip(temps, max_force, max_type)):
        c = 'red' if mt == 'att' else 'blue'
        ax.semilogy(t, mf, 'o', color=c, markersize=4)
    ax.set_xlabel(r'$k_BT / \hbar\omega$')
    ax.set_ylabel(r'$\max |F_{b \to a}|$')
    ax.legend([plt.Line2D([0],[0],marker='o',color='red',ls=''),
               plt.Line2D([0],[0],marker='o',color='blue',ls='')],
              ['Attractive', 'Repulsive'], fontsize=8)
    ax.set_title('(c)', fontsize=11)

    # (d) Number of pairs
    ax = axes[1, 1]
    ax.plot(temps, n_att_list, 'r-o', markersize=3, label='Attractive')
    ax.plot(temps, n_rep_list, 'b-o', markersize=3, label='Repulsive')
    ax.set_xlabel(r'$k_BT / \hbar\omega$')
    ax.set_ylabel('Number of pairs')
    ax.legend(fontsize=8)
    ax.set_title('(d)', fontsize=11)

    fig.suptitle(f'$N = {N}$', fontsize=14)
    fig.tight_layout()
    path = os.path.join(OUTDIR, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {path}")

# ── Fig 4: (N,T) phase diagram ────────────────────────────────────────────
def plot_NT_diagram(fname):
    N_range = range(2, 56)
    phi_values = np.array([0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    temps = 1.0 / phi_values

    att_N, att_T = [], []
    rep_N, rep_T = [], []

    for N in N_range:
        for phi in phi_values:
            T = 1.0 / phi
            print(f"  N={N}, phi={phi:.2f}, T={T:.2f}")
            try:
                pos, _ = find_minimum(N, phi, n_seeds=50)
                forces = compute_pairwise_forces(pos, phi)

                best_mag, best_type = 0.0, 'rep'
                for a in range(N):
                    for b in range(a+1, N):
                        f = forces[a, b]
                        d = pos[b] - pos[a]
                        dot = np.dot(f, d)
                        mag = np.linalg.norm(f)
                        if mag > best_mag:
                            best_mag = mag
                            best_type = 'att' if dot > 0 else 'rep'

                if best_type == 'att':
                    att_N.append(N)
                    att_T.append(T)
                else:
                    rep_N.append(N)
                    rep_T.append(T)
            except Exception as e:
                print(f"    Error: {e}")
                rep_N.append(N)
                rep_T.append(T)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(rep_T, rep_N, c='blue', marker='o', s=20, label=r'$\max|F_{\rm rep}| > \max|F_{\rm att}|$')
    ax.scatter(att_T, att_N, c='red', marker='s', s=20, label=r'$\max|F_{\rm att}| > \max|F_{\rm rep}|$')

    magic = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55]
    for n in magic:
        if n <= 55:
            ax.axhline(n, ls=':', lw=0.5, color='gray', alpha=0.5)

    ax.set_xlabel(r'$k_BT / \hbar\omega$', fontsize=12)
    ax.set_ylabel(r'$N$', fontsize=12)
    ax.legend(fontsize=9)
    ax.set_title('Phase diagram of dominant pairwise force', fontsize=13)
    fig.tight_layout()
    path = os.path.join(OUTDIR, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {path}")

# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    phi = 2.0  # kBT/hbar*omega = 0.5

    # Fig 1: N=6
    print("\n=== Fig 1: N=6 force arrows ===")
    pos6, V6 = find_minimum(6, phi, n_seeds=200)
    pos_global = pos6
    plot_force_arrows(pos6, phi, 6, 'fig_force_N6.png')

    # Fig 2: N=55
    print("\n=== Fig 2: N=55 force arrows ===")
    pos55, V55 = find_minimum(55, phi, n_seeds=300)
    pos_global = pos55
    plot_force_arrows(pos55, phi, 55, 'fig_force_N55.png')

    # Fig 3: Temperature dependence
    print("\n=== Fig 3a: N=6 temperature ===")
    plot_force_temperature(6, (0.3, 3.0), 'fig_force_temp_N6.png')

    print("\n=== Fig 3b: N=55 temperature ===")
    plot_force_temperature(55, (0.3, 3.0), 'fig_force_temp_N55.png')

    # Fig 4: (N,T) diagram
    print("\n=== Fig 4: (N,T) phase diagram ===")
    plot_NT_diagram('fig_NT_phase_diagram.png')

    print("\n=== All force figures done ===")
