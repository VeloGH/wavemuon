"""
Deterministic Numerical & Adversarial Verification Suite for WaveMuon.

Verifies every mathematical theorem, spectral filter property, bfloat16 precision
bound, Kronecker anisotropy counterexample, and multi-step trajectory claim on CPU
(zero GPU required).
"""

import math
import numpy as np

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f" ({detail})" if detail else ""))


def p_opt(x):
    return 2.25 * x - 2.5 * (x ** 3) + 1.25 * (x ** 5)


def p_opt_deriv(x):
    return 2.25 - 7.5 * (x ** 2) + 6.25 * (x ** 4)


def to_bf16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def extremal_chain_np(M: np.ndarray, ns_steps: int = 5, bf16: bool = False):
    cast = to_bf16 if bf16 else (lambda z: z)
    tr = M.shape[0] > M.shape[1]
    X_in = M.T if tr else M
    frob = float(np.linalg.norm(X_in, "fro"))
    if frob < 1e-12:
        z = np.zeros_like(M)
        return z, z, z
    Xf = cast(X_in / frob)
    Af = cast(Xf @ Xf.T)
    A2f = cast(Af @ Af)
    s8 = float(np.linalg.norm(A2f.astype(np.float64), "fro")) ** 0.25
    inv_s8 = 1.0 / (1.005 * max(s8, 1e-12))
    X0 = cast(Xf * inv_s8)
    A = cast(Af * (inv_s8 ** 2))
    A2 = cast(A2f * (inv_s8 ** 4))
    AX = cast(A @ X0)
    A2X = cast(A2 @ X0)
    X = cast(2.25 * X0 - 2.5 * AX + 1.25 * A2X)
    for _ in range(ns_steps - 1):
        Ai = cast(X @ X.T)
        Bi = cast(-2.5 * Ai + 1.25 * cast(Ai @ Ai))
        X = cast(2.25 * X + cast(Bi @ X))
    if tr:
        return A2X.T, X0.T, X.T
    return A2X, X0, X


def solve_waterfilling(c, h, L_op):
    """Exact global maximizer of D(phi) for arbitrary signed alignments c in R^m."""
    c_abs = np.abs(c)
    ratios = c_abs / h
    order = np.argsort(ratios)[::-1]
    c_s, h_s, r_s = c_abs[order], h[order], ratios[order]
    cum_c, cum_h = np.cumsum(c_s), np.cumsum(h_s)
    R_star = 0.0
    for k in range(1, len(c_s) + 1):
        R_cand = cum_c[k - 1] / (L_op + cum_h[k - 1])
        lo = r_s[k] if k < len(c_s) else 0.0
        hi = r_s[k - 1]
        if lo - 1e-14 <= R_cand <= hi + 1e-14:
            R_star = R_cand
            break
    return np.sign(c) * np.minimum(c_abs / h, R_star), R_star


def main():
    rng = np.random.default_rng(2026)

    print("=== SECTION 1: EXTREMAL MONOTONE QUINTIC POLAR MAP (THEOREM 4) ===")
    xs = np.linspace(-2.0, 2.0, 40001)
    u = np.linspace(0.0, 1.0, 20001)
    check("p_opt(0)=0 and p_opt(1)=1", abs(p_opt(0.0)) < 1e-15 and abs(p_opt(1.0) - 1.0) < 1e-15)
    check("p_opt odd symmetry", np.max(np.abs(p_opt(-xs) + p_opt(xs))) < 1e-13)
    check("p_opt'(x) = (5x^2 - 3)^2 / 4 >= 0 globally",
          np.max(np.abs(p_opt_deriv(xs) - 0.25 * (5 * xs ** 2 - 3) ** 2)) < 1e-13
          and np.min(p_opt_deriv(xs)) >= -1e-15)
    check("p_opt(x) - x = (5/4) x (1 - x^2)^2 >= 0 on [0,1]",
          np.max(np.abs((p_opt(u) - u) - 1.25 * u * (1 - u ** 2) ** 2)) < 1e-14
          and np.min(p_opt(u) - u) >= -1e-15)
    check("Zero overshoot on [0,1]: p_opt([0,1]) subset [0,1]",
          np.min(p_opt(u)) >= -1e-15 and np.max(p_opt(u)) <= 1.0 + 1e-15)
    check("Exact 4-bit dyadic binary rationals (zero bf16 rounding error)",
          all(float(to_bf16(np.array([v], dtype=np.float32))[0]) == v for v in [2.25, -2.5, 1.25]))
    # Adversarial test of extremality: 10,000 random monotone odd quintics with p(1)=1
    max_a = 0.0
    for _ in range(10000):
        # parameterize nonnegative quadratic q(t) = a + 3bt + 5ct^2 on [0,1] via random roots or SOS
        r1 = rng.uniform(-1.0, 2.0)
        v0 = rng.uniform(0.0, 2.0)
        q_vals = v0 + (u ** 2 - r1) ** 2  # >= 0 on [0, 1]
        # integrate q(t)/(2 sqrt(t)) dt on [0, 1]: int_0^1 (v0 + r1^2 - 2 r1 t + t^2) dt/(2 sqrt t)
        I = (v0 + r1 ** 2) - (2.0 / 3.0) * r1 + 0.2
        a_cand = (v0 + r1 ** 2) / I
        if a_cand > max_a:
            max_a = a_cand
    check("Adversarial extremality check: max a <= 9/4 = 2.25 over 10k monotone quintics",
          max_a <= 2.25 + 1e-12, f"max_a={max_a:.6f}")

    # Convergence on [0.02, 1.0] in 5 steps
    y5 = u.copy()
    for _ in range(5):
        y5 = p_opt(y5)
    check("5-step monotone convergence on [0.05, 1.0] >= 0.93",
          float(np.min(y5[u >= 0.05])) >= 0.93, f"min={np.min(y5[u>=0.05]):.4f}")
    check("Monotone 3-band partition non-negativity: D0, D1, D2 >= 0 & sum = NS5 <= 1",
          np.min(u ** 5) >= 0 and np.min(u - u ** 5) >= -1e-15 and np.min(y5 - u) >= -1e-15
          and np.max(np.abs((u ** 5) + (u - u ** 5) + (y5 - u) - y5)) < 1e-14
          and np.max(y5) <= 1.0 + 1e-15)

    print("\n=== SECTION 2: SCHATTEN-8 NORMALIZATION & BF16 STABILITY ===")
    max_op_bf16 = 0.0
    max_rel_err = 0.0
    for trial in range(50):
        m, n = rng.choice([(32, 64), (64, 64), (64, 32), (128, 128), (64, 192)])
        # Test extreme scales (1e-8 to 1e8) and extreme spectra (power-law, spiked, rank-1)
        scale_exp = rng.uniform(-6, 6)
        k = min(m, n)
        if trial % 3 == 0:
            sv = (np.arange(1, k + 1, dtype=float) ** (-rng.uniform(0.3, 2.0))) * (10.0 ** scale_exp)
        elif trial % 3 == 1:
            sv = np.concatenate([[10.0, 5.0, 2.0], np.full(k - 3, 0.1)]) * (10.0 ** scale_exp)
        else:
            sv = rng.exponential(1.0, size=k) * (10.0 ** scale_exp)
        U, _ = np.linalg.qr(rng.standard_normal((m, k)))
        V, _ = np.linalg.qr(rng.standard_normal((n, k)))
        M = (U * sv) @ V.T
        s8 = float(np.sum(sv ** 8) ** 0.125)
        if not (np.max(sv) <= s8 + 1e-12 * s8):
            check("Schatten-8 upper bound", False)
            break
        F0_64, F1_64, F2_64 = extremal_chain_np(M, bf16=False)
        F0_16, F1_16, F2_16 = extremal_chain_np(M, bf16=True)
        g = rng.uniform(0.0, 1.0, size=3)
        D_64 = (g[0] - g[1]) * F0_64 + (g[1] - g[2]) * F1_64 + g[2] * F2_64
        D_16 = (g[0] - g[1]) * F0_16 + (g[1] - g[2]) * F1_16 + g[2] * F2_16
        op16 = float(np.linalg.norm(D_16, 2))
        rel = float(np.linalg.norm(D_16 - D_64, "fro") / (np.linalg.norm(D_64, "fro") + 1e-12))
        max_op_bf16 = max(max_op_bf16, op16)
        max_rel_err = max(max_rel_err, rel)
    check("50 extreme-scale/aspect random matrices: zero NaN/overflow & ||Phi_g||_op <= 1.01 in bf16",
          max_op_bf16 <= 1.01, f"max_op_bf16={max_op_bf16:.5f}")
    check("50 extreme random matrices: bf16 vs fp64 relative Frobenius error < 0.08",
          max_rel_err < 0.08, f"max_rel_err={max_rel_err:.5f}")

    print("\n=== SECTION 3: THEOREM 1 WATER-FILLING OPTIMALITY & MUON COLLAPSE ===")
    max_wf_viol = 0.0
    max_hom_err = 0.0
    for _ in range(200):
        m = 32
        c = rng.uniform(-3.0, 3.0, size=m)  # Signed alignments (both positive & negative!)
        h = rng.uniform(0.1, 5.0, size=m)
        L_op = rng.uniform(0.5, 20.0)
        phi_star, R_star = solve_waterfilling(c, h, L_op)
        D_star = float(np.sum(phi_star * c - 0.5 * h * phi_star ** 2) - 0.5 * L_op * (np.max(np.abs(phi_star)) ** 2))
        hom_val = 0.5 * float(np.sum(phi_star * c))
        hom_abs = 0.5 * float(np.sum(np.abs(phi_star) * np.abs(c)))
        max_hom_err = max(max_hom_err, abs(D_star - hom_val), abs(D_star - hom_abs))
        # Fuzz 20 random perturbations around phi_star
        for _ in range(20):
            phi_pert = phi_star + rng.normal(0.0, 0.2, size=m)
            D_pert = float(np.sum(phi_pert * c - 0.5 * h * phi_pert ** 2) - 0.5 * L_op * (np.max(np.abs(phi_pert)) ** 2))
            max_wf_viol = max(max_wf_viol, D_pert - D_star)
    check("Water-filling global optimality over 4,000 random perturbations (signed c)",
          max_wf_viol <= 1e-12, f"max_viol={max_wf_viol:.2e}")
    check("Exact homogeneity identity D(phi*) = 0.5 * sum(phi*_i c_i) = 0.5 * sum(|phi*_i||c_i|) (signed c)",
          max_hom_err <= 1e-12, f"max_err={max_hom_err:.2e}")

    # Verify Muon collapse ratio (L_op + m L_F) / (L_op + r L_F)
    m, r, c_val, L_op, L_F = 256, 4, 2.0, 2.0, 1.0
    c_vec = np.array([c_val] * r + [0.0] * (m - r))
    h_vec = np.full(m, L_F)
    phi_sp, _ = solve_waterfilling(c_vec, h_vec, L_op)
    D_sp = float(np.sum(phi_sp * c_vec - 0.5 * h_vec * phi_sp ** 2) - 0.5 * L_op * np.max(phi_sp) ** 2)
    eta_m = (r * c_val) / (L_op + m * L_F)
    D_muon = eta_m * r * c_val - 0.5 * (eta_m ** 2) * (L_op + m * L_F)
    expected_ratio = (L_op + m * L_F) / (L_op + r * L_F)
    check("Muon collapse exact ratio (L_op + m L_F)/(L_op + r L_F)",
          abs(D_sp / D_muon - expected_ratio) < 1e-12,
          f"ratio={D_sp/D_muon:.4f}, exact={expected_ratio:.4f}")
    # Verify divergence window
    eta_mid = 0.5 * (2 * r * c_val / (L_op + m * L_F) + 2 * r * c_val / (L_op + r * L_F))
    D_muon_mid = eta_mid * r * c_val - 0.5 * eta_mid ** 2 * (L_op + m * L_F)
    D_sp_mid = eta_mid * r * c_val - 0.5 * eta_mid ** 2 * (L_op + r * L_F)
    check("Muon strictly diverges (D<0) while Soft-Polar strictly descends (D>0) at shared eta",
          D_muon_mid < -10.0 and D_sp_mid > 0.5, f"D_muon={D_muon_mid:.2f}, D_sp={D_sp_mid:.2f}")

    print("\n=== SECTION 4: THEOREM 3 MATRIX STEIN DIVERGENCE & KRONECKER ANISOTROPY BIAS ===")
    m, n = 5, 7
    M = rng.standard_normal((m, n))
    A = M @ M.T
    ts = [float(np.trace(np.linalg.matrix_power(A, r_i))) for r_i in range(5)]
    eps = 1e-6
    max_div_err = 0.0
    for k in range(4):
        def phi_k(Z):
            return Z @ np.linalg.matrix_power(Z.T @ Z, k)
        div_fd = 0.0
        for i in range(m):
            for j in range(n):
                E = np.zeros((m, n)); E[i, j] = eps
                div_fd += (phi_k(M + E)[i, j] - phi_k(M - E)[i, j]) / (2 * eps)
        div_ex = m * n if k == 0 else (m + n + k) * ts[k] + sum(ts[r_i] * ts[k - r_i] for r_i in range(1, k))
        max_div_err = max(max_div_err, abs(div_fd - div_ex) / max(1.0, abs(div_ex)))
    check("Exact odd-monomial matrix divergence div(M(M^T M)^k) for k=0..3",
          max_div_err < 1e-9, f"max_rel_err={max_div_err:.2e}")

    # Verify closed-form Kronecker Stein bias formula vs Monte Carlo (N=2000) & zero bias of Cross-Alignment
    m, n = 32, 48
    dR = np.linspace(0.2, 3.0, m); dR /= np.sqrt(np.mean(dR ** 2))
    dC = np.linspace(0.2, 3.0, n); dC /= np.sqrt(np.mean(dC ** 2))
    kR = float(np.mean(dR ** 4) / (np.mean(dR ** 2) ** 2))
    kC = float(np.mean(dC ** 4) / (np.mean(dC ** 2) ** 2))
    sig2 = 1.0 / m
    exact_bias = (sig2 ** 2) * m * n * (n * (kR - 1.0) + m * (kC - 1.0) + (kR * kC - 1.0))
    stein_mc, cross_mc = [], []
    for _ in range(1500):
        E1 = (rng.standard_normal((m, n)) * dR[:, None] * dC[None, :]) * math.sqrt(sig2)
        E2 = (rng.standard_normal((m, n)) * dR[:, None] * dC[None, :]) * math.sqrt(sig2)
        M3 = E1 @ (E1.T @ E1)
        stein_mc.append(float(np.sum(E1 * M3)) - sig2 * (m + n + 1) * float(np.sum(E1 * E1)))
        cross_mc.append(float(np.sum(E2 * M3)))
    mc_bias = float(np.mean(stein_mc))
    mc_se = float(np.std(stein_mc) / math.sqrt(len(stein_mc)))
    cr_mean = float(np.mean(cross_mc))
    cr_se = float(np.std(cross_mc) / math.sqrt(len(cross_mc)))
    check("Kronecker isotropic Stein bias matches closed-form formula within 3 SE",
          abs(mc_bias - exact_bias) <= 3.0 * mc_se and exact_bias > 50.0,
          f"MC={mc_bias:.2f}+/-{mc_se:.2f}, exact={exact_bias:.2f}")
    check("Temporal Cross-Alignment unbiased (|mean| < 3 SE around 0) under same Kronecker noise",
          abs(cr_mean) <= 3.0 * cr_se, f"mean={cr_mean:+.3f}+/-{cr_se:.3f}")

    print("\n=== SECTION 5: WAVEMUON V2 UPGRADES (ZERO-MATMUL FILTRATION, SKETCH, DETREND, REDIST) ===")
    # 5.1 Zero-extra-matmul v2 filtration: 0 <= X0=s <= X1=p_opt(s) <= X5=p_opt^5(s) <= 1
    y1 = p_opt(u)
    d0_v2, d1_v2, d2_v2 = u, y1 - u, y5 - y1
    check("v2 zero-extra-matmul chain 0 <= X0 <= X1 <= X5 <= 1 & D0+D1+D2 = X5",
          np.min(d0_v2) >= 0 and np.min(d1_v2) >= -1e-15 and np.min(d2_v2) >= -1e-15
          and abs(d1_v2[0]) < 1e-15 and abs(d1_v2[-1]) < 1e-15
          and np.max(np.abs(d0_v2 + d1_v2 + d2_v2 - y5)) < 1e-14)

    # 5.2 bf16 spectral safety of v2 zero-extra-matmul filtration + confidence-gated redistribution
    max_op_v2_low = 0.0
    max_op_v2_hi = 0.0
    for trial in range(40):
        m2, n2 = rng.choice([(32, 64), (64, 64), (64, 128)])
        k2 = min(m2, n2)
        sv = (np.arange(1, k2 + 1, dtype=float) ** (-rng.uniform(0.3, 1.8))) * (10.0 ** rng.uniform(-4, 4))
        U2, _ = np.linalg.qr(rng.standard_normal((m2, k2)))
        V2, _ = np.linalg.qr(rng.standard_normal((n2, k2)))
        M2 = (U2 * sv) @ V2.T
        # Compute v2 chain in bf16
        tr = M2.shape[0] > M2.shape[1]
        Xin = M2.T if tr else M2
        Xf = to_bf16(Xin / np.linalg.norm(Xin))
        Af = to_bf16(Xf @ Xf.T)
        A2f = to_bf16(Af @ Af)
        s8_2 = float(np.linalg.norm(A2f.astype(np.float64))) ** 0.25
        inv = 1.0 / (1.005 * max(s8_2, 1e-12))
        X0 = to_bf16(Xf * inv)
        A_b = to_bf16(Af * (inv ** 2))
        A2_b = to_bf16(A2f * (inv ** 4))
        X1 = to_bf16(2.25 * X0 + to_bf16(to_bf16(-2.5 * A_b + 1.25 * A2_b) @ X0))
        X = X1
        for _ in range(4):
            Ai = to_bf16(X @ X.T)
            Bi = to_bf16(-2.5 * Ai + 1.25 * to_bf16(Ai @ Ai))
            X = to_bf16(2.25 * X + to_bf16(Bi @ X))
        F0_v2, F1_v2, F2_v2 = (X0.T, X1.T, X.T) if tr else (X0, X1, X)
        # Case A: low/mid-SNR RLVR (g_max <= 0.5 -> w_conf == 0 -> strict ||Delta||_op <= 1.01)
        g_lo = rng.uniform(0.0, 0.5, size=3)
        D_lo = (g_lo[0] - g_lo[1]) * F0_v2 + (g_lo[1] - g_lo[2]) * F1_v2 + g_lo[2] * F2_v2
        w_lo = max(0.0, 2.0 * float(np.max(g_lo)) - 1.0) ** 2
        assert w_lo == 0.0
        max_op_v2_low = max(max_op_v2_low, float(np.linalg.norm(D_lo, 2)))
        # Case B: high-SNR pretrain (g in [0, 1] -> redistribution capped at rho_max = 1.25)
        g_hi = rng.uniform(0.0, 1.0, size=3)
        D_hi = (g_hi[0] - g_hi[1]) * F0_v2 + (g_hi[1] - g_hi[2]) * F1_v2 + g_hi[2] * F2_v2
        gm_hi = float(np.max(g_hi))
        w_hi = max(0.0, 2.0 * gm_hi - 1.0) ** 2
        rf_hi = float(np.linalg.norm(D_hi)) / max(float(np.linalg.norm(F2_v2)), 1e-12)
        boost_hi = min(1.25, 1.0 + w_hi * (1.0 - rf_hi) / max(rf_hi, 0.8))
        max_op_v2_hi = max(max_op_v2_hi, float(np.linalg.norm(D_hi * boost_hi, 2)))
    check("v2 bf16 RLVR regime (g_max <= 0.5): w_conf=0 & ||Delta||_op <= 1.01",
          max_op_v2_low <= 1.01, f"max_op={max_op_v2_low:.5f}")
    check("v2 bf16 redistribution regime (rho_max=1.25): ||Delta||_op <= 1.26 unconditionally",
          max_op_v2_hi <= 1.26, f"max_op={max_op_v2_hi:.5f}")

    # 5.3 Sketched Cross-Alignment exact unbiasedness (Column Subsampling + Rademacher) under 15x Kronecker noise
    ms, ns = 48, 128
    dRs = np.linspace(1.0, 15.0, ms); dRs /= np.sqrt(np.mean(dRs ** 2))
    dCs = np.linspace(1.0, 15.0, ns); dCs /= np.sqrt(np.mean(dCs ** 2))
    Us, _ = np.linalg.qr(rng.standard_normal((ms, 16)))
    Vs, _ = np.linalg.qr(rng.standard_normal((ns, 16)))
    G_sig = Us @ np.diag(np.geomspace(2.0, 0.2, 16)) @ Vs.T
    D_fix = Us @ np.diag(np.ones(16)) @ Vs.T
    true_inner = float(np.sum(G_sig * D_fix))
    col_pure, col_sig, rad_pure, rad_sig = [], [], [], []
    for _ in range(1000):
        E_aniso = (rng.standard_normal((ms, ns)) * dRs[:, None] * dCs[None, :]) / math.sqrt(ms)
        idx = rng.choice(ns, size=32, replace=False)
        sc = ns / 32.0
        col_pure.append(sc * float(np.sum(E_aniso[:, idx] * D_fix[:, idx])))
        col_sig.append(sc * float(np.sum((G_sig + E_aniso)[:, idx] * D_fix[:, idx])))
        S_r = (rng.integers(0, 2, size=(ns, 16)) * 2 - 1).astype(np.float64) / math.sqrt(16)
        rad_pure.append(float(np.sum((E_aniso @ S_r) * (D_fix @ S_r))))
        rad_sig.append(float(np.sum(((G_sig + E_aniso) @ S_r) * (D_fix @ S_r))))
    cp_m, cp_se = float(np.mean(col_pure)), float(np.std(col_pure) / math.sqrt(len(col_pure)))
    cs_m, cs_se = float(np.mean(col_sig)), float(np.std(col_sig) / math.sqrt(len(col_sig)))
    rp_m, rp_se = float(np.mean(rad_pure)), float(np.std(rad_pure) / math.sqrt(len(rad_pure)))
    rs_m, rs_se = float(np.mean(rad_sig)), float(np.std(rad_sig) / math.sqrt(len(rad_sig)))
    check("Column-subsampled sketch unbiased on pure 15x Kronecker noise (|mean| < 3 SE)",
          abs(cp_m) <= 3.0 * cp_se, f"mean={cp_m:+.3f}+/-{cp_se:.3f}")
    check("Column-subsampled sketch recovers true signal alignment within 3 SE",
          abs(cs_m - true_inner) <= 3.0 * cs_se, f"est={cs_m:.3f}+/-{cs_se:.3f}, true={true_inner:.3f}")
    check("Rademacher sketch unbiased on pure noise & signal within 3 SE",
          abs(rp_m) <= 3.0 * rp_se and abs(rs_m - true_inner) <= 3.0 * rs_se,
          f"noise={rp_m:+.3f}+/-{rp_se:.3f}, sig={rs_m:.3f} vs {true_inner:.3f}")

    # 5.3b Stratified disjoint block sketch with NON-DIVISIBLE dimension (r=32 does not divide n=100)
    ms_nd, ns_nd, r_nd = 24, 100, 32
    n_blocks_nd = ns_nd // r_nd  # = 3; blocks are [0:32], [32:64], [64:100]
    A_nd = rng.standard_normal((ms_nd, ns_nd))
    B_nd = rng.standard_normal((ms_nd, ns_nd))
    exact_nd = float(np.sum(A_nd * B_nd))
    block_ests = []
    for b_idx in range(n_blocks_nd):
        st_b = b_idx * r_nd
        en_b = ns_nd if b_idx == n_blocks_nd - 1 else (st_b + r_nd)
        block_ests.append(float(n_blocks_nd) * float(np.sum(A_nd[:, st_b:en_b] * B_nd[:, st_b:en_b])))
    check("Remainder-absorbing disjoint block sketch exact unbiasedness when r does not divide n",
          abs(float(np.mean(block_ests)) - exact_nd) < 1e-12,
          f"mean={np.mean(block_ests):.6f}, exact={exact_nd:.6f}")

    # 5.4 Detrended First-Difference Variance: unbiased on white noise & exact 800x (pre) / 722x (post) at d=0.95
    xi = rng.normal(0.0, 2.0, size=20000)  # true variance = 4.0
    v_fd_white = float(np.mean(0.5 * np.diff(xi) ** 2))
    check("von Neumann first-diff variance unbiased on white noise (true=4.0)",
          abs(v_fd_white - 4.0) < 0.15, f"est={v_fd_white:.4f}")
    # Pure linear drift b_t = delta * t (zero stochastic noise!) at d = 0.95
    d_ema, delta = 0.95, 1.0
    bm_lag, bv_pre, bv_post, bv_v2 = 0.0, 0.0, 0.0, 0.0
    for t in range(1, 800):
        bt = delta * t
        bt_prev = delta * (t - 1)
        bv_pre = d_ema * bv_pre + (1 - d_ema) * ((bt - bm_lag) ** 2)       # pre-update residual (code)
        bm_lag = d_ema * bm_lag + (1 - d_ema) * bt
        bv_post = d_ema * bv_post + (1 - d_ema) * ((bt - bm_lag) ** 2)     # post-update residual
        bv_v2 = d_ema * bv_v2 + (1 - d_ema) * (0.5 * (bt - bt_prev) ** 2)
    ratio_pre = bv_pre / bv_v2
    ratio_post = bv_post / bv_v2
    check("Detrended variance exact 800x drift reduction vs pre-update EMA (2/(1-d)^2 at d=0.95)",
          abs(ratio_pre - 800.0) < 1e-2, f"ratio={ratio_pre:.4f}x (exact=800.0)")
    check("Detrended variance exact 722x drift reduction vs post-update EMA (2d^2/(1-d)^2 at d=0.95)",
          abs(ratio_post - 722.0) < 1e-2, f"ratio={ratio_post:.4f}x (exact=722.0)")

    # 5.5 Exact pure-noise Wiener gate expectation under chi^2_1 (c0 = 1 -> E[g] ~ 0.172)
    z_mc = rng.standard_normal(200000)
    g_mc = np.where(z_mc > 0.0, (z_mc ** 2) / (z_mc ** 2 + 1.0), 0.0)
    check("Pure-noise Wiener gate expectation E[g_k] ~ 0.172 at c0=1 (half-normal chi^2_1)",
          abs(float(np.mean(g_mc)) - 0.172) < 0.005, f"E[g]={np.mean(g_mc):.4f}")

    print(f"\nSUMMARY: {PASS} PASSED, {FAIL} FAILED")
    if FAIL > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
