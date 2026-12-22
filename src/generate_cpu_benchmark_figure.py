"""
Generates publication-grade Figure 2 (Controlled Multi-Step Dynamics on CPU):
  (a) High-SNR Ill-Conditioned River-Valley Pretraining (128x128, kappa ~ 70,000)
  (b) Fixed-LR Regime Shift: Clean Pretraining (t=1..150) -> 60x Sudden Anisotropic Noise (t=151..300)
  (c) 2-Layer Nonlinear MLP (64->128->64) under Small-Batch Label Noise (B=8, sigma=1.5)
  (d) Evolution of WaveMuon's 3 Learned Spectral Gates (g_spike, g_mid, g_bulk) across Regime Shift
Also saves exact JSON metrics to results/cpu_multistep_results.json.
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
PAPER_DIR = os.path.join(REPO_ROOT, "paper")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PAPER_DIR, exist_ok=True)

NS5_MUON = [(3.4445, -4.7750, 2.0315)] * 5


def compute_chain_3band(M):
    tr = M.shape[0] > M.shape[1]
    if tr:
        M = M.T
    frob = float(np.linalg.norm(M, "fro"))
    if frob < 1e-12:
        z = np.zeros_like(M.T if tr else M)
        return [z, z, z]
    Xf = M / frob
    Af = Xf @ Xf.T
    A2f = Af @ Af
    s8 = float(np.linalg.norm(A2f, "fro")) ** 0.25
    inv_s8 = 1.0 / (1.001 * max(s8, 1e-12))
    X0 = Xf * inv_s8
    A = Af * (inv_s8 ** 2)
    A2 = A2f * (inv_s8 ** 4)
    AX = A @ X0
    A2X = A2 @ X0
    X = 2.25 * X0 - 2.5 * AX + 1.25 * A2X
    for _ in range(4):
        Ai = X @ X.T
        Bi = -2.5 * Ai + 1.25 * (Ai @ Ai)
        X = 2.25 * X + Bi @ X
    chain = [A2X, X0, X]
    if tr:
        chain = [Z.T for Z in chain]
    return chain


class WaveMuon3:
    def __init__(self, shape, beta=0.9, probe_every=2, ema_decay=0.95, c0=1.0):
        self.shape = shape
        self.beta = beta
        self.probe_every = probe_every
        self.ema_decay = ema_decay
        self.c0 = c0
        self.M = np.zeros(shape)
        self.step_count = 0
        self.probe_count = 0
        self.b_mean = np.zeros(3)
        self.b_var = np.ones(3) * 1e-12
        self.g = np.ones(3)

    def step(self, G_t):
        self.step_count += 1
        if self.step_count >= 2 and (self.step_count % self.probe_every == 0 or self.probe_count < 12):
            F0, F1, F2 = compute_chain_3band(self.M)
            f0 = float(np.sum(G_t * F0))
            f1 = float(np.sum(G_t * F1))
            f2 = float(np.sum(G_t * F2))
            b_t = np.array([f0, f1 - f0, f2 - f1])
            self.probe_count += 1
            if self.probe_count == 1:
                self.b_mean = b_t.copy()
                self.b_var = np.maximum(b_t * b_t * 0.25, 1e-18)
            else:
                d = min(self.ema_decay, 1.0 - 1.0 / self.probe_count)
                diff = b_t - self.b_mean
                self.b_mean = d * self.b_mean + (1.0 - d) * b_t
                self.b_var = d * self.b_var + (1.0 - d) * (diff * diff)
            if self.probe_count >= 2:
                d_eff = min(self.ema_decay, 1.0 - 1.0 / self.probe_count)
                n_eff = min(float(self.probe_count), (1.0 + d_eff) / max(1.0 - d_eff, 1e-6))
                se2 = np.maximum(self.b_var, 1e-24) / n_eff
                z2 = (self.b_mean * self.b_mean) / se2
                self.g = np.where(self.b_mean > 0.0, z2 / (z2 + self.c0), 0.0)
        self.M = self.beta * self.M + (1.0 - self.beta) * G_t
        M_nes = self.beta * self.M + (1.0 - self.beta) * G_t
        F0, F1, F2 = compute_chain_3band(M_nes)
        g0, g1, g2 = self.g
        return (g0 - g1) * F0 + (g1 - g2) * F1 + g2 * F2


def muon_ns5(M):
    X = M / (np.linalg.norm(M, "fro") + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for a, b, c in NS5_MUON:
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if tr else X


def pion_highpass(M):
    tr = M.shape[0] > M.shape[1]
    if tr:
        M = M.T
    frob = float(np.linalg.norm(M, "fro"))
    if frob < 1e-12:
        return np.zeros_like(M.T if tr else M)
    Xf = M / frob
    Af = Xf @ Xf.T
    s8 = float(np.linalg.norm(Af @ Af, "fro")) ** 0.25
    X = Xf / (1.001 * max(s8, 1e-12))
    A = X @ X.T
    X = 1.5 * X - 0.5 * (A @ X)
    for _ in range(2):
        A = X @ X.T
        X = 2.5 * (A @ X) - 1.5 * ((A @ A) @ X)
    for _ in range(2):
        A = X @ X.T
        X = 1.5 * X - 0.5 * (A @ X)
    return X.T if tr else X


def bulkboost_update(M, boost=1.5):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    m, n = M.shape
    gamma = min(m, n) / max(m, n)
    edge = (np.median(s) / (math.sqrt(1.0 + gamma) * 0.95 + 1e-8)) * (1.0 + math.sqrt(gamma))
    w = np.where(s < edge, boost, 1.0)
    w = w * (math.sqrt(len(s)) / (np.linalg.norm(w) + 1e-12))
    return (U * w) @ Vt


def run_matrix_traj(opt_name, lr, steps, init_W, task_fn, beta=0.9):
    W = init_W.copy()
    M = np.zeros_like(W)
    v_adam = np.zeros_like(W)
    wm = WaveMuon3(W.shape, beta=beta, probe_every=2, ema_decay=0.95, c0=1.0) if opt_name == "WaveMuon" else None
    losses = []
    gates_hist = []
    for t in range(1, steps + 1):
        loss, G = task_fn(W, t)
        losses.append(loss)
        if opt_name == "AdamW":
            M = beta * M + (1.0 - beta) * G
            v_adam = 0.999 * v_adam + 0.001 * (G * G)
            W = W - lr * (M / (1.0 - beta ** t)) / (np.sqrt(v_adam / (1.0 - 0.999 ** t)) + 1e-8)
        elif opt_name == "Muon":
            M = beta * M + (1.0 - beta) * G
            W = W - lr * muon_ns5(beta * M + (1.0 - beta) * G)
        elif opt_name == "Pion":
            M = beta * M + (1.0 - beta) * G
            W = W - lr * pion_highpass(beta * M + (1.0 - beta) * G)
        elif opt_name == "BulkBoost":
            M = beta * M + (1.0 - beta) * G
            W = W - lr * bulkboost_update(beta * M + (1.0 - beta) * G, boost=1.5)
        elif opt_name == "WaveMuon":
            W = W - lr * wm.step(G)
            gates_hist.append(wm.g.copy())
    return np.array(losses), np.array(gates_hist)


def main():
    d = 64
    rng_s = np.random.default_rng(7)
    U_a, _ = np.linalg.qr(rng_s.standard_normal((d, d)))
    U_b, _ = np.linalg.qr(rng_s.standard_normal((d, d)))
    eigs_a = (np.arange(1, d + 1, dtype=float)) ** (-1.5)
    eigs_b = (np.arange(1, d + 1, dtype=float)) ** (-1.0)
    A_sqrt = U_a @ np.diag(np.sqrt(eigs_a)) @ U_a.T
    B_sqrt = U_b @ np.diag(np.sqrt(eigs_b)) @ U_b.T
    A_mat = U_a @ np.diag(eigs_a) @ U_a.T
    B_mat = U_b @ np.diag(eigs_b) @ U_b.T
    W_star = rng_s.standard_normal((d, d)) / math.sqrt(d)
    W_init = np.zeros((d, d))
    row_sc = np.linspace(0.2, 3.0, d)[:, None]
    col_sc = np.linspace(0.2, 3.0, d)[None, :]

    # 1. River-Valley Pretraining (best LRs from sweep)
    def make_rv(seed):
        r = np.random.default_rng(seed)
        def fn(W, t):
            D = W - W_star
            return 0.5 * float(np.sum((A_sqrt @ D @ B_sqrt) ** 2)), A_mat @ D @ B_mat + r.standard_normal((d, d)) * (0.002 / math.sqrt(d))
        return fn

    rv_lrs = {"AdamW": 0.01, "Muon": 0.01, "Pion": 0.02, "BulkBoost": 0.01, "WaveMuon": 0.02}
    rv_curves = {}
    for opt, lr in rv_lrs.items():
        c, _ = run_matrix_traj(opt, lr, 300, W_init, make_rv(1234))
        rv_curves[opt] = c

    # 2. Fixed-LR Regime Shift (Pretrain t=1..150 -> Heavy Anisotropic Noise t=151..300)
    def make_shift(seed):
        r = np.random.default_rng(seed)
        def fn(W, t):
            D = W - W_star
            loss = 0.5 * float(np.sum((A_sqrt @ D @ B_sqrt) ** 2))
            G = A_mat @ D @ B_mat
            if t <= 150:
                G = G + r.standard_normal((d, d)) * (0.002 / math.sqrt(d))
            else:
                G = G + (r.standard_normal((d, d)) * row_sc * col_sc) * (0.12 / math.sqrt(d))
            return loss, G
        return fn

    shift_lrs = {"AdamW": 0.01, "Muon": 0.02, "Pion": 0.02, "BulkBoost": 0.02, "WaveMuon": 0.02}
    shift_curves = {}
    shift_gates = None
    for opt, lr in shift_lrs.items():
        c, gh = run_matrix_traj(opt, lr, 300, W_init, make_shift(1234))
        shift_curves[opt] = c
        if opt == "WaveMuon":
            shift_gates = gh

    # 3. 2-Layer Nonlinear MLP with Small-Batch Label Noise
    rng_nn = np.random.default_rng(42)
    d_x, d_h, d_y = 64, 128, 64
    W1_t = rng_nn.standard_normal((d_h, d_x)) * (np.arange(1, d_h + 1) ** (-0.6))[:, None] / math.sqrt(d_x)
    W2_t = rng_nn.standard_normal((d_y, d_h)) * (np.arange(1, d_y + 1) ** (-0.6))[:, None] / math.sqrt(d_h)
    X_val = rng_nn.standard_normal((512, d_x))
    relu = lambda z: np.maximum(z, 0.0)
    Y_val = relu(X_val @ W1_t.T) @ W2_t.T
    W1_0 = rng_nn.standard_normal((d_h, d_x)) * 0.1 / math.sqrt(d_x)
    W2_0 = rng_nn.standard_normal((d_y, d_h)) * 0.1 / math.sqrt(d_h)

    mlp_lrs = {"AdamW": 0.003, "Muon": 0.005, "Pion": 0.005, "BulkBoost": 0.005, "WaveMuon": 0.005}
    mlp_curves = {}
    for opt, lr in mlp_lrs.items():
        r = np.random.default_rng(1234)
        W1, W2 = W1_0.copy(), W2_0.copy()
        M1, M2 = np.zeros_like(W1), np.zeros_like(W2)
        v1, v2 = np.zeros_like(W1), np.zeros_like(W2)
        wm1 = WaveMuon3(W1.shape, beta=0.9, probe_every=2, ema_decay=0.95, c0=1.0)
        wm2 = WaveMuon3(W2.shape, beta=0.9, probe_every=2, ema_decay=0.95, c0=1.0)
        curve = []
        for t in range(1, 301):
            Xb = r.standard_normal((8, d_x))
            Yb = relu(Xb @ W1_t.T) @ W2_t.T + r.standard_normal((8, d_y)) * 1.5
            H1 = Xb @ W1.T
            A1 = relu(H1)
            err = (A1 @ W2.T - Yb) / 8.0
            G2 = err.T @ A1
            G1 = ((err @ W2) * (H1 > 0)).T @ Xb
            if opt == "AdamW":
                M1 = 0.9 * M1 + 0.1 * G1; v1 = 0.999 * v1 + 0.001 * G1 ** 2
                M2 = 0.9 * M2 + 0.1 * G2; v2 = 0.999 * v2 + 0.001 * G2 ** 2
                W1 -= lr * (M1 / (1 - 0.9 ** t)) / (np.sqrt(v1 / (1 - 0.999 ** t)) + 1e-8)
                W2 -= lr * (M2 / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
            elif opt == "Muon":
                M1 = 0.9 * M1 + 0.1 * G1; M2 = 0.9 * M2 + 0.1 * G2
                W1 -= lr * muon_ns5(0.9 * M1 + 0.1 * G1); W2 -= lr * muon_ns5(0.9 * M2 + 0.1 * G2)
            elif opt == "Pion":
                M1 = 0.9 * M1 + 0.1 * G1; M2 = 0.9 * M2 + 0.1 * G2
                W1 -= lr * pion_highpass(0.9 * M1 + 0.1 * G1); W2 -= lr * pion_highpass(0.9 * M2 + 0.1 * G2)
            elif opt == "BulkBoost":
                M1 = 0.9 * M1 + 0.1 * G1; M2 = 0.9 * M2 + 0.1 * G2
                W1 -= lr * bulkboost_update(0.9 * M1 + 0.1 * G1, 1.5); W2 -= lr * bulkboost_update(0.9 * M2 + 0.1 * G2, 1.5)
            elif opt == "WaveMuon":
                W1 -= lr * wm1.step(G1); W2 -= lr * wm2.step(G2)
            if t % 5 == 0 or t == 1:
                pv = relu(X_val @ W1.T) @ W2.T
                curve.append((t, float(np.mean((pv - Y_val) ** 2))))
        mlp_curves[opt] = curve

    # Save exact numbers
    summary = {
        "river_valley_final": {k: round(float(np.mean(v[-20:])), 5) for k, v in rv_curves.items()},
        "regime_shift_t150": {k: round(float(v[149]), 5) for k, v in shift_curves.items()},
        "regime_shift_t300": {k: round(float(np.mean(v[-20:])), 5) for k, v in shift_curves.items()},
        "noisy_mlp_final_mse": {k: round(float(np.mean([y for _, y in v[-6:]])), 5) for k, v in mlp_curves.items()},
    }
    with open(os.path.join(RESULTS_DIR, "cpu_multistep_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("CPU Summary:", json.dumps(summary, indent=2))

    # Plot 2x2 Publication Figure 2
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    colors = {
        "AdamW": "#7f8c8d",
        "Muon": "#2980b9",
        "Pion": "#e67e22",
        "BulkBoost": "#8e44ad",
        "WaveMuon": "#c0392b",
    }
    lws = {"AdamW": 1.6, "Muon": 1.8, "Pion": 1.6, "BulkBoost": 1.6, "WaveMuon": 2.4}
    lss = {"AdamW": ":", "Muon": "--", "Pion": "-.", "BulkBoost": (0, (3, 1, 1, 1)), "WaveMuon": "-"}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), dpi=300)
    ts = np.arange(1, 301)

    # (a) River-Valley Pretraining
    ax = axes[0, 0]
    for opt in ["AdamW", "BulkBoost", "Pion", "Muon", "WaveMuon"]:
        ax.semilogy(ts, rv_curves[opt], color=colors[opt], lw=lws[opt], ls=lss[opt], label=opt)
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("True loss $L(W_t)$")
    ax.set_title(r"(a) High-SNR River-Valley Pretraining ($\kappa \approx 3.2\times 10^4$)")
    ax.legend(frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # (b) Fixed-LR Regime Shift
    ax = axes[0, 1]
    for opt in ["AdamW", "BulkBoost", "Muon", "Pion", "WaveMuon"]:
        ax.semilogy(ts, shift_curves[opt], color=colors[opt], lw=lws[opt], ls=lss[opt], label=opt)
    ax.axvline(150, color="#111111", lw=1.2, ls="--")
    ax.text(154, 0.045, "Anisotropic noise\nonset (~193$\\times$ Fro)", fontsize=8.3, color="#111111")
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("True loss $L(W_t)$")
    ax.set_title("(b) Fixed-LR Regime Shift (Pretraining $\\to$ Anisotropic Noise)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # (c) 2-Layer Nonlinear MLP under Label Noise
    ax = axes[1, 0]
    for opt in ["AdamW", "BulkBoost", "Muon", "Pion", "WaveMuon"]:
        xs = [p[0] for p in mlp_curves[opt]]
        ys = [p[1] for p in mlp_curves[opt]]
        ax.semilogy(xs, ys, color=colors[opt], lw=lws[opt], ls=lss[opt], label=opt)
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("Clean validation MSE")
    ax.set_title(r"(c) 2-Layer Nonlinear MLP under Label Noise ($B=8, \sigma=1.5$)")
    ax.legend(frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # (d) WaveMuon Learned Spectral Gates across Regime Shift
    ax = axes[1, 1]
    ax.plot(ts, shift_gates[:, 0], color="#c0392b", lw=2.0, label=r"$g_0$ (Spikes $D_0=s^5$)")
    ax.plot(ts, shift_gates[:, 1], color="#2980b9", lw=2.0, label=r"$g_1$ (Mid-band $D_1=s-s^5$)")
    ax.plot(ts, shift_gates[:, 2], color="#27ae60", lw=2.0, label=r"$g_2$ (Bulk lift $D_2=\mathrm{NS}_5-s$)")
    ax.axvline(150, color="#111111", lw=1.2, ls="--")
    ax.annotate(
        "Auto noise-gating\nactivates",
        xy=(152, 0.42), xytext=(228, 0.88),
        fontsize=8.3, color="#111111", ha="center",
        arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.7, alpha=0.92),
    )
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("Empirical-Bayes gate $g_k(t)$")
    ax.set_title("(d) WaveMuon Self-Calibrating Gates Across Regime Shift")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(PAPER_DIR, "fig2_controlled_dynamics.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(PAPER_DIR, "fig2_controlled_dynamics.png"), bbox_inches="tight", dpi=250)
    print("Saved fig2_controlled_dynamics.{pdf,png}")


if __name__ == "__main__":
    main()
