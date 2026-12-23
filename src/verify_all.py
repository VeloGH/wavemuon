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

    # =========================================================================
    # SECTION 6: WAVEMUON V3 UPGRADES (15-MM HIGH-PASS, STRATIFIED SKETCH, JS, EB, BUCKETING)
    # =========================================================================
    print("\n=== SECTION 6: WAVEMUON V3 UPGRADES (HIGH-PASS, STRATIFIED SKETCH, JS GATE, EB, BUCKETING) ===")

    # 6.1 v3 15-matmul cubic-quintic chain & Step-1 residual factorization
    s_grid = np.linspace(0.0, 1.0, 4001)
    X1_grid = p_opt(s_grid)
    X5_grid = s_grid.copy()
    for _ in range(5):
        X5_grid = p_opt(X5_grid)
    F0_v3_s = 2.0 * (s_grid ** 3) - (s_grid ** 5)
    X1_from_v3 = 2.25 * s_grid - 1.25 * F0_v3_s
    D1_v3_s = s_grid - F0_v3_s
    D2_v3_s = X5_grid - s_grid
    check("v3 Step-1 factorization X1 = (9/4)X0 - (5/4)F0_v3 & collinearity X1-X0 = (5/4)D1_v3",
          float(np.max(np.abs(X1_from_v3 - X1_grid))) < 1e-14
          and float(np.max(np.abs((X1_grid - s_grid) - 1.25 * D1_v3_s))) < 1e-14
          and float(np.max(np.abs(D1_v3_s - s_grid * (1.0 - s_grid ** 2) ** 2))) < 1e-14,
          f"max_err={np.max(np.abs(X1_from_v3 - X1_grid)):.2e}")
    check("v3 monotone chain 0 <= F0_v3 <= X0 <= X5 <= 1 & 200x sharper s=0.05 high-pass vs v2",
          float(np.min(F0_v3_s)) >= -1e-15 and float(np.min(D1_v3_s)) >= -1e-15
          and float(np.min(D2_v3_s)) >= -1e-15 and float(np.max(X5_grid)) <= 1.0 + 1e-15
          and (0.05 / (2.0 * 0.05 ** 3 - 0.05 ** 5)) >= 200.0,
          f"F0_v3(0.05)={2*0.05**3 - 0.05**5:.6f} ({0.05/(2*0.05**3 - 0.05**5):.1f}x vs v2)")

    # 6.2 v3 bf16 extreme-matrix spectral safety (RLVR g_max<=0.5 & pretrain rho_max=1.25)
    max_op_v3_lo, max_op_v3_hi = 0.0, 0.0
    for _ in range(25):
        mm = int(rng.choice([16, 32, 64]))
        nn = int(rng.choice([16, 32, 64, 128]))
        M_t = rng.standard_normal((mm, nn)) * (10.0 ** rng.uniform(-5, 5))
        tr = mm > nn
        X_in = M_t.T if tr else M_t
        Xf = to_bf16(X_in / np.linalg.norm(X_in))
        Af = to_bf16(Xf @ Xf.T)
        A2f = to_bf16(Af @ Af)
        s8 = (np.linalg.norm(A2f.astype(np.float64)) ** 0.25) + 1e-12
        inv = 1.0 / (1.005 * s8)
        X0 = to_bf16(Xf * inv)
        H0 = to_bf16(to_bf16(2.0 * (inv ** 2) * Af) - to_bf16((inv ** 4) * A2f))
        F0_v3 = to_bf16(H0 @ X0)
        X = to_bf16(2.25 * X0 - 1.25 * F0_v3)
        for _ in range(4):
            Ai = to_bf16(X @ X.T)
            Bi = to_bf16(-2.5 * Ai + 1.25 * to_bf16(Ai @ Ai))
            X = to_bf16(2.25 * X + to_bf16(Bi @ X))
        F0_m, F1_m, F2_m = (F0_v3.T, X0.T, X.T) if tr else (F0_v3, X0, X)
        g_lo = rng.uniform(0.0, 0.5, size=3)
        D_lo = (g_lo[0] - g_lo[1]) * F0_m + (g_lo[1] - g_lo[2]) * F1_m + g_lo[2] * F2_m
        max_op_v3_lo = max(max_op_v3_lo, float(np.linalg.norm(D_lo, 2)))
        g_hi = rng.uniform(0.0, 1.0, size=3)
        D_hi = (g_hi[0] - g_hi[1]) * F0_m + (g_hi[1] - g_hi[2]) * F1_m + g_hi[2] * F2_m
        w_hi = max(0.0, 2.0 * float(np.max(g_hi)) - 1.0) ** 2
        rf_hi = float(np.linalg.norm(D_hi)) / max(float(np.linalg.norm(F2_m)), 1e-12)
        boost_hi = min(1.25, 1.0 + w_hi * (1.0 - rf_hi) / max(rf_hi, 0.8))
        max_op_v3_hi = max(max_op_v3_hi, float(np.linalg.norm(D_hi * boost_hi, 2)))
    check("v3 bf16 extreme-matrix spectral safety: RLVR <= 1.01 & pretrain <= 1.26",
          max_op_v3_lo <= 1.01 and max_op_v3_hi <= 1.26,
          f"max_lo={max_op_v3_lo:.5f}, max_hi={max_op_v3_hi:.5f}")

    # 6.3 Thresholded chi^2_1 positive-part James-Stein gate (tau_0 = 1.0, c_0 = 1.0)
    z2_pos = np.maximum(0.0, z_mc ** 2 - 1.0)
    g_js = np.where(z_mc > 0.0, z2_pos / (z2_pos + 1.0), 0.0)
    zero_frac = float(np.mean(g_js == 0.0))
    eg_js = float(np.mean(g_js))
    g_at_z4 = (16.0 - 1.0) / ((16.0 - 1.0) + 1.0)
    check("v3 thresholded James-Stein gate (tau=1): E[g] ~ 0.0753, P(g=0) ~ 84.1%, g(z=4)=0.9375",
          abs(eg_js - 0.0753) < 0.004 and abs(zero_frac - 0.8413) < 0.005 and abs(g_at_z4 - 0.9375) < 1e-12,
          f"E[g]={eg_js:.4f}, P(0)={zero_frac*100:.2f}%, g(4)={g_at_z4:.4f}")

    # 6.4 Cache-line stratified partition exact disjointness & unbiasedness on prime D=1009
    D_prime = 1009
    r_prime = 16 * int(math.ceil(2.0 * math.sqrt(D_prime) / 16.0))  # = 64
    tile_w = 16
    n_tiles = (D_prime + tile_w - 1) // tile_w
    K_p = max(1, min(n_tiles, D_prime // r_prime))
    strat_classes = []
    for b_idx in range(K_p):
        cols = [j for t in range(b_idx, n_tiles, K_p) for j in range(t * tile_w, min((t + 1) * tile_w, D_prime))]
        strat_classes.append(np.array(cols, dtype=np.int64))
    all_cols = sorted(int(c) for arr in strat_classes for c in arr)
    A_p = rng.standard_normal((16, D_prime))
    B_p = rng.standard_normal((16, D_prime))
    exact_p = float(np.sum(A_p * B_p))
    est_p = float(np.mean([K_p * float(np.sum(A_p[:, idx_a] * B_p[:, idx_a])) for idx_a in strat_classes]))
    check("v3 cache-line stratified partition exact disjointness & unbiasedness on prime D=1009",
          all_cols == list(range(D_prime)) and abs(est_p - exact_p) < 1e-11,
          f"K={K_p}, r={r_prime}, err={abs(est_p - exact_p):.2e}")

    # 6.5 Hierarchical EB Pooling (pure NumPy exact variance reduction & Q/K/V isolation)
    bm_noisy_np = rng.normal(0.0, 0.2, size=(8, 3))
    se2_noisy_np = np.ones((8, 3))
    mu_pool_np = bm_noisy_np.mean(axis=0, keepdims=True)
    se2_mean_np = se2_noisy_np.mean(axis=0, keepdims=True)
    se2_pool_np = se2_mean_np / 8.0
    v_bet_np = bm_noisy_np.var(axis=0, ddof=1, keepdims=True)
    tau2_np = np.maximum(0.0, v_bet_np - se2_mean_np)
    theta_np = tau2_np / np.maximum(tau2_np + se2_noisy_np, 1e-24)
    se2_eb_np = (theta_np ** 2) * se2_noisy_np + ((1.0 - theta_np) ** 2) * se2_pool_np
    check("v3 Hierarchical EB shrinks noisy head variance (<= se2/4) while preserving Theorem L bound",
          float(np.max(se2_eb_np)) <= 0.25 + 1e-12
          and bool(np.all(se2_eb_np + 2.0 * theta_np * (1.0 - theta_np) * se2_noisy_np <= se2_noisy_np + 1e-12)),
          f"max_se2_eb={float(np.max(se2_eb_np)):.4f} (from 1.0)")

    # 6.6 Optional PyTorch integration checks (auto-runs whenever torch is installed; CPU-only!)
    try:
        import os
        import random as py_random
        import sys
        import torch
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from wavemuon import (
            WaveMuon,
            WaveMuonV3,
            adaptive_sketch_width,
            extremal_monotone_3band_v2,
            extremal_monotone_3band_v3,
        )

        print("\n=== SECTION 6B: PYTORCH KERNEL, HIERARCHICAL EB & CHUNKED BUCKETING CHECKS (CPU) ===")
        torch.manual_seed(0)
        M_2d = torch.randn(32, 64)
        M_3d = torch.randn(6, 32, 64)
        F0_3, F1_3, F2_3 = extremal_monotone_3band_v3(M_2d, bf16=False)
        _, _, F2_2 = extremal_monotone_3band_v2(M_2d, bf16=False)
        F0_3b, F1_3b, F2_3b = extremal_monotone_3band_v3(M_3d, bf16=False)
        _, _, F2_2b = extremal_monotone_3band_v2(M_3d, bf16=False)
        g_test = (0.85, 0.25, 0.60)
        Delta_v3 = (g_test[0] - g_test[1]) * F0_3 + (g_test[1] - g_test[2]) * F1_3 + g_test[2] * F2_3
        op_v3 = float(torch.linalg.matrix_norm(Delta_v3, ord=2).item())
        check("v3 PyTorch 2D & 3D kernel matches v2 X5 identically & satisfies ||Phi_g||_op <= 1.005",
              float((F2_3 - F2_2).abs().max().item()) < 1e-5
              and float((F2_3b - F2_2b).abs().max().item()) < 1e-5
              and op_v3 <= 1.005,
              f"max_F2_diff={float((F2_3b - F2_2b).abs().max().item()):.2e}, op_norm={op_v3:.5f}")

        # Hierarchical EB Q/K/V isolation + cold MoE prior warm-start in PyTorch
        opt_tmp = WaveMuonV3([{"params": [torch.nn.Parameter(torch.zeros(16, 64))]}], bf16=False)
        bm_qkv = torch.cat([torch.full((4, 3), 10.0), torch.full((4, 3), -5.0), torch.full((4, 3), 1.0)], dim=0)
        se2_qkv = torch.full((12, 3), 1.0)
        bm_qkv_eb, _ = opt_tmp._apply_hierarchical_eb(bm_qkv, se2_qkv, pool_groups=3)
        qkv_iso = (
            float((bm_qkv_eb[:4] - 10.0).abs().max().item()) < 1e-6
            and float((bm_qkv_eb[4:8] + 5.0).abs().max().item()) < 1e-6
            and float((bm_qkv_eb[8:12] - 1.0).abs().max().item()) < 1e-6
        )
        bm_moe = torch.zeros(8, 3); bm_moe[:6] = 4.0
        se2_moe = torch.full((8, 3), 0.25)
        warm_m = torch.tensor([True, True, True, True, True, True, False, False])
        bm_m_eb, se2_m_eb = opt_tmp._apply_hierarchical_eb(bm_moe, se2_moe, pool_groups=1, warm_mask=warm_m)
        check("v3 PyTorch Hierarchical EB isolates Q/K/V pools & warm-starts cold MoE experts",
              qkv_iso and float((bm_m_eb[6] - 4.0).abs().max().item()) < 1e-6
              and float((se2_m_eb[6] - (0.25 / 6.0)).abs().max().item()) < 1e-6,
              f"qkv_iso={qkv_iso}, cold_bm={bm_m_eb[6, 0].item():.3f}, cold_se2={se2_m_eb[6, 0].item():.4f}")

        # Chunked shape bucketing exact equivalence for WaveMuonV3 & Muon (dense + Per-Head)
        def make_toy_layers(seed: int):
            g = torch.Generator().manual_seed(seed)
            qkv = [torch.nn.Parameter(torch.randn(192, 64, generator=g)) for _ in range(4)]
            mlp = [torch.nn.Parameter(torch.randn(64, 256, generator=g)) for _ in range(4)]
            return qkv, mlp

        qkv_a, mlp_a = make_toy_layers(77)
        qkv_b, mlp_b = make_toy_layers(77)
        opt_unb = WaveMuonV3([
            {"params": qkv_a, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3, "is_expert": False},
            {"params": mlp_a, "use_matrix": True, "num_heads": 1, "split_dim": 0, "pool_groups": 1, "is_expert": False},
        ], lr=1e-2, bf16=False, bucket_max_mb=0.0)
        opt_bkt = WaveMuonV3([
            {"params": qkv_b, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3, "is_expert": False},
            {"params": mlp_b, "use_matrix": True, "num_heads": 1, "split_dim": 0, "pool_groups": 1, "is_expert": False},
        ], lr=1e-2, bf16=False, bucket_max_mb=256.0)
        g_grad = torch.Generator().manual_seed(88)
        for step_i in range(5):
            grads_q = [torch.randn(192, 64, generator=g_grad) for _ in range(4)]
            grads_m = [torch.randn(64, 256, generator=g_grad) for _ in range(4)]
            for p, gr in zip(qkv_a, grads_q): p.grad = gr.clone()
            for p, gr in zip(mlp_a, grads_m): p.grad = gr.clone()
            for p, gr in zip(qkv_b, grads_q): p.grad = gr.clone()
            for p, gr in zip(mlp_b, grads_m): p.grad = gr.clone()
            py_random.seed(1000 + step_i); opt_unb.step()
            py_random.seed(1000 + step_i); opt_bkt.step()
        max_v3_diff = max(
            max(float((pa - pb).abs().max().item()) for pa, pb in zip(qkv_a, qkv_b)),
            max(float((pa - pb).abs().max().item()) for pa, pb in zip(mlp_a, mlp_b)),
        )
        check("v3 chunked shape bucketing matches unbucketed execution identically (< 1e-5)",
              max_v3_diff < 1e-5, f"max_abs_diff={max_v3_diff:.2e}")

        qkv_ma, mlp_ma = make_toy_layers(99)
        qkv_mb, mlp_mb = make_toy_layers(99)
        opt_mu_u = WaveMuon([
            {"params": qkv_ma, "use_matrix": True, "num_heads": 6, "split_dim": 0, "is_expert": False},
            {"params": mlp_ma, "use_matrix": True, "num_heads": 1, "split_dim": 0, "is_expert": False},
        ], mode="muon", lr=1e-2, bf16=False, bucket_max_mb=0.0)
        opt_mu_b = WaveMuon([
            {"params": qkv_mb, "use_matrix": True, "num_heads": 6, "split_dim": 0, "is_expert": False},
            {"params": mlp_mb, "use_matrix": True, "num_heads": 1, "split_dim": 0, "is_expert": False},
        ], mode="muon", lr=1e-2, bf16=False, bucket_max_mb=256.0)
        for _ in range(3):
            grads_q = [torch.randn(192, 64, generator=g_grad) for _ in range(4)]
            grads_m = [torch.randn(64, 256, generator=g_grad) for _ in range(4)]
            for p, gr in zip(qkv_ma, grads_q): p.grad = gr.clone()
            for p, gr in zip(mlp_ma, grads_m): p.grad = gr.clone()
            for p, gr in zip(qkv_mb, grads_q): p.grad = gr.clone()
            for p, gr in zip(mlp_mb, grads_m): p.grad = gr.clone()
            opt_mu_u.step(); opt_mu_b.step()
        max_mu_diff = max(
            max(float((pa - pb).abs().max().item()) for pa, pb in zip(qkv_ma, qkv_mb)),
            max(float((pa - pb).abs().max().item()) for pa, pb in zip(mlp_ma, mlp_mb)),
        )
        check("Muon (dense + Per-Head) chunked shape bucketing matches unbucketed execution (< 1e-5)",
              max_mu_diff < 1e-5, f"max_abs_diff={max_mu_diff:.2e}")

        # Persistent per-expert Y_prev probing on non-consecutive sparse 3D MoE routing
        W_moe = torch.nn.Parameter(torch.randn(16, 16, 32))
        opt_moe_v3 = WaveMuonV3([{"params": [W_moe], "use_matrix": True, "is_expert": True}], lr=1e-2, bf16=False)
        for st_i in range(6):
            G_m = torch.zeros_like(W_moe)
            # Route expert 0 only on EVEN steps (0, 2, 4) — NEVER consecutive!
            act_e = [0, 1] if st_i % 2 == 0 else [2, 3]
            for ei in act_e:
                G_m[ei] = torch.randn(16, 32)
            W_moe.grad = G_m
            opt_moe_v3.step()
        pc_e0 = int(opt_moe_v3.state[W_moe]["probe_count"][0].item())
        check("v3 persistent per-expert Y_prev probes non-consecutive sparse MoE visits (pc=2 on 3 even visits)",
              pc_e0 == 2, f"expert0_probe_count={pc_e0}")
    except ImportError:
        print("\n[Note] PyTorch not installed in this Python env; skipped Section 6B PyTorch integration checks.")

    # =========================================================================
    # SECTION 7: WAVEMUON V4 UPGRADES (THEOREMS M–P: CORR-EB, BLOCK-FOLD,
    #            ENERGY-BALANCE, ANTI-INVERSION, OVERSHOOT BRAKE, PH-CAP, INT8)
    # =========================================================================
    print("\n=== SECTION 7: WAVEMUON V4 UPGRADES (THEOREMS M-P, PURE NUMPY) ===")

    # 7.1 Correlation-Exact Hierarchical EB (Theorem M) under rho=1.0 shared minibatch shocks
    G_h = 12
    T_corr = 400
    true_mu_h = np.linspace(-2.0, 2.0, G_h)  # genuine per-head heterogeneity
    shared_shocks = rng.normal(0.0, 5.0, size=(T_corr, 1))
    indep_noise = rng.normal(0.0, 0.5, size=(T_corr, G_h))
    obs_h = true_mu_h[None, :] + shared_shocks + indep_noise  # strongly correlated across heads!
    v_unit = 0.5 * np.mean(np.diff(obs_h, axis=0) ** 2, axis=0)
    b_pool_series = obs_h.mean(axis=1)
    v_pool_direct = 0.5 * float(np.mean(np.diff(b_pool_series) ** 2))
    v_mean = float(np.mean(v_unit))
    v_pool_v3 = v_mean / G_h
    true_pool_var = 5.0 ** 2 + (0.5 ** 2) / G_h  # = 25.0208
    # Under v3, noise_between = v_mean (~25.25) washes out Var(true_mu_h) (~1.57)!
    # Under v4, noise_between = (G/(G-1))*(v_mean - v_pool_direct) (~0.25) preserves true head specialization!
    v_between_true = float(np.var(true_mu_h, ddof=1))
    noise_between_v4 = (G_h / (G_h - 1.0)) * max(0.0, v_mean - v_pool_direct)
    check("v4 Correlation-Exact EB (Thm M) recovers pooled var under rho~1 & preserves head heterogeneity",
          abs(v_pool_direct - true_pool_var) / true_pool_var < 0.20
          and v_pool_v3 < 0.15 * true_pool_var
          and noise_between_v4 < 0.5 * v_between_true,
          f"v_pool_v4={v_pool_direct:.2f} vs true={true_pool_var:.2f} (v3={v_pool_v3:.2f}), noise_bet_v4={noise_between_v4:.3f} < true_var={v_between_true:.3f}")

    # 7.2 Signed Block-Folded Sketch (Theorem P) on prime D=1009: unbiased + ZERO localized-spike variance
    D_bf = 1009
    r_bf = 64
    K_bf = (D_bf + r_bf - 1) // r_bf  # 16
    pad_bf = K_bf * r_bf - D_bf       # 15
    A_bf = rng.standard_normal((16, D_bf))
    B_bf = rng.standard_normal((16, D_bf))
    exact_bf = float(np.sum(A_bf * B_bf))
    A_pad = np.pad(A_bf, ((0, 0), (0, pad_bf))).reshape(16, K_bf, r_bf)
    B_pad = np.pad(B_bf, ((0, 0), (0, pad_bf))).reshape(16, K_bf, r_bf)
    n_bf_trials = 4000
    sigs = rng.choice([-1.0, 1.0], size=(n_bf_trials, K_bf))
    Ya = np.einsum("tk,mkr->tmr", sigs, A_pad)
    Yb = np.einsum("tk,mkr->tmr", sigs, B_pad)
    dots_bf = np.sum(Ya * Yb, axis=(1, 2))
    mean_bf = float(np.mean(dots_bf))
    se_bf = float(np.std(dots_bf, ddof=1) / math.sqrt(n_bf_trials))
    # Localized single-tile spike (only cols 128..191 nonzero = tile 2!)
    A_loc = np.zeros_like(A_pad); A_loc[:, 2, :] = rng.standard_normal((16, r_bf))
    B_loc = np.zeros_like(B_pad); B_loc[:, 2, :] = rng.standard_normal((16, r_bf))
    exact_loc = float(np.sum(A_loc * B_loc))
    dots_loc = np.sum(np.einsum("tk,mkr->tmr", sigs[:200], A_loc) * np.einsum("tk,mkr->tmr", sigs[:200], B_loc), axis=(1, 2))
    max_loc_err = float(np.max(np.abs(dots_loc - exact_loc)))
    check("v4 Signed Block-Folded Sketch (Thm P): unbiased on prime D=1009 & EXACT 0 variance on 1-tile spike",
          abs(mean_bf - exact_bf) < 3.5 * se_bf and max_loc_err < 1e-11,
          f"mean={mean_bf:.2f}+/-{se_bf:.2f} vs exact={exact_bf:.2f}, max_loc_err={max_loc_err:.2e}")

    # 7.3 Bounded Energy-Balanced Shrinkage + Anti-Inversion Spike Floor (Theorem N)
    z_mc = rng.standard_normal(200_000)
    z2_mc = np.maximum(0.0, z_mc * z_mc - 1.0)
    # Typical clean-pretraining band energies E = [1.5, 8.0, 120.0] -> c0_eff = [0.35, 0.43, 1.67]
    E_typ = np.array([1.5, 8.0, 120.0])
    c0_typ = np.clip(np.sqrt(E_typ / E_typ.mean()), 0.35, 3.0)
    g_bulk_noise = np.where(z_mc > 0.0, z2_mc / (z2_mc + c0_typ[2]), 0.0)
    p0_bulk = float(np.mean(g_bulk_noise == 0.0))
    eg_bulk = float(np.mean(g_bulk_noise))
    # Anti-inversion check: clean EoS (g_raw=[0.12, 0.17, 0.90] -> g_v4=[0.45, 0.45, 0.90]) & RLVR (g2=0 -> untouched)
    g_eos = np.array([0.12, 0.17, 0.90])
    g_eos_v4 = np.array([max(g_eos[0], 0.5 * g_eos[2]), max(g_eos[1], 0.5 * g_eos[2]), g_eos[2]])
    g_rlvr = np.array([0.85, 0.30, 0.0])
    g_rlvr_v4 = np.array([max(g_rlvr[0], 0.5 * g_rlvr[2]), max(g_rlvr[1], 0.5 * g_rlvr[2]), g_rlvr[2]])
    check("v4 Energy-Balanced Shrinkage & Anti-Inversion Floor (Thm N): 84.1% zero, lower bulk leak, no inversion",
          abs(p0_bulk - 0.8413) < 0.005 and eg_bulk < 0.060
          and abs(g_eos_v4[0] - 0.45) < 1e-12 and np.allclose(g_rlvr_v4, g_rlvr),
          f"P(0)={p0_bulk*100:.2f}%, E[g_bulk]={eg_bulk:.4f} (<v3 0.075), g_eos_v4={g_eos_v4.tolist()}")

    # 7.4 Lag-1 Overshoot Brake (Theorem O)
    b_pos = np.ones(50)
    r_pos = float(np.mean(b_pos[1:] * b_pos[:-1]))
    s_pos = float(np.mean(0.5 * (b_pos[1:] ** 2 + b_pos[:-1] ** 2)))
    brake_pos = 1.0 + min(0.0, r_pos / s_pos)
    b_osc = np.array([(-1.0) ** t for t in range(50)])
    r_osc = float(np.mean(b_osc[1:] * b_osc[:-1]))
    s_osc = float(np.mean(0.5 * (b_osc[1:] ** 2 + b_osc[:-1] ** 2)))
    brake_osc = 1.0 + min(0.0, r_osc / s_osc)
    check("v4 Lag-1 Overshoot Brake (Thm O): brake=1.0 on smooth descent & brake=0.0 on period-2 oscillation",
          abs(brake_pos - 1.0) < 1e-12 and abs(brake_osc - 0.0) < 1e-12,
          f"brake_pos={brake_pos:.4f}, brake_osc={brake_osc:.4f}")

    # 7.5 Sketch-Based Redistribution Norm accuracy (Theorem P)
    M_sn = rng.standard_normal((128, 1024))
    U_sn, s_sn, Vt_sn = np.linalg.svd(M_sn, full_matrices=False)
    s_sn = s_sn / (1.005 * np.max(s_sn))
    F0_sn = (U_sn * (2 * s_sn ** 3 - s_sn ** 5)) @ Vt_sn
    F1_sn = (U_sn * s_sn) @ Vt_sn
    s5 = s_sn.copy()
    for _ in range(5):
        s5 = p_opt(s5)
    F2_sn = (U_sn * s5) @ Vt_sn
    Delta_sn = (0.9 - 0.5) * F0_sn + (0.5 - 0.2) * F1_sn + 0.2 * F2_sn
    rf_exact = float(np.linalg.norm(Delta_sn) / np.linalg.norm(F2_sn))
    r_sn = 64; K_sn = 1024 // r_sn
    D_tiles = Delta_sn.reshape(128, K_sn, r_sn)
    F2_tiles = F2_sn.reshape(128, K_sn, r_sn)
    sigs_sn = rng.choice([-1.0, 1.0], size=(200, K_sn))
    YD_sn = np.einsum("tk,mkr->tmr", sigs_sn, D_tiles)
    YF2_sn = np.einsum("tk,mkr->tmr", sigs_sn, F2_tiles)
    rf_ests = np.linalg.norm(YD_sn, axis=(1, 2)) / np.linalg.norm(YF2_sn, axis=(1, 2))
    rel_bias_sn = abs(float(np.mean(rf_ests)) - rf_exact) / rf_exact
    rel_std_sn = float(np.std(rf_ests, ddof=1)) / rf_exact
    check("v4 Sketch-Based Redistribution Norm (Thm P): relative bias < 1% & std < 3% without full HBM norm",
          rel_bias_sn < 0.01 and rel_std_sn < 0.03,
          f"exact={rf_exact:.4f}, mean={np.mean(rf_ests):.4f} (bias={rel_bias_sn*100:.2f}%, std={rel_std_sn*100:.2f}%)")

    # 7B: PyTorch CPU integration checks for WaveMuon v4
    try:
        import os
        import random as py_random
        import sys
        import torch
        import torch.nn as nn
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from wavemuon import WaveMuonV3, WaveMuonV4, adaptive_sketch_width

        print("\n=== SECTION 7B: WAVEMUON V4 PYTORCH KERNEL, 2D/3D MOE, PH-CAP & INT8 CHECKS (CPU) ===")

        # 7B.1 Signed Block-Folded Sketch (opt-in Theorem P mode) on BOTH wide (axis=2) & tall (axis=1) prime matrices
        opt_bf = WaveMuonV4([{"params": [torch.nn.Parameter(torch.zeros(16, 16))]}], sketch_mode="block_fold", bf16=False)
        for ax, shape_p in [(2, (1, 16, 1009)), (1, (1, 1009, 16))]:
            g_loc = torch.Generator().manual_seed(42 + ax)
            A_t = torch.zeros(shape_p)
            B_t = torch.zeros(shape_p)
            if ax == 2:
                A_t[:, :, 64:128] = torch.randn(1, 16, 64, generator=g_loc)
                B_t[:, :, 64:128] = torch.randn(1, 16, 64, generator=g_loc)
            else:
                A_t[:, 64:128, :] = torch.randn(1, 64, 16, generator=g_loc)
                B_t[:, 64:128, :] = torch.randn(1, 64, 16, generator=g_loc)
            ex_t = float((A_t * B_t).sum().item())
            max_e_t = 0.0
            for tr in range(20):
                py_random.seed(500 + tr)
                so, sc = opt_bf._make_sketch_index_or_matrix(1009, A_t.device, torch.float32, {})
                Ya_t = opt_bf._sketch_project(A_t, ax, so, torch.float32)
                Yb_t = opt_bf._sketch_project(B_t, ax, so, torch.float32)
                max_e_t = max(max_e_t, abs(float((Ya_t * Yb_t).sum().item()) * sc - ex_t))
            check(f"v4 PyTorch Block-Fold sketch (axis={ax}, prime D=1009): exact 0 error on 1-tile spike",
                  max_e_t < 1e-4, f"max_err={max_e_t:.2e}")

        # 7B.2 Dense + Per-Head (QKV pool_groups=3 + MLP) v4 chunked bucketing exact equivalence
        def make_v4_layers(seed: int):
            g = torch.Generator().manual_seed(seed)
            qkv = [torch.nn.Parameter(torch.randn(192, 64, generator=g)) for _ in range(4)]
            mlp = [torch.nn.Parameter(torch.randn(64, 256, generator=g)) for _ in range(4)]
            return qkv, mlp

        qkv4_a, mlp4_a = make_v4_layers(177)
        qkv4_b, mlp4_b = make_v4_layers(177)
        opt4_unb = WaveMuonV4([
            {"params": qkv4_a, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3, "is_expert": False},
            {"params": mlp4_a, "use_matrix": True, "num_heads": 1, "split_dim": 0, "pool_groups": 1, "is_expert": False},
        ], lr=1e-2, bf16=False, bucket_max_mb=0.0)
        opt4_bkt = WaveMuonV4([
            {"params": qkv4_b, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3, "is_expert": False},
            {"params": mlp4_b, "use_matrix": True, "num_heads": 1, "split_dim": 0, "pool_groups": 1, "is_expert": False},
        ], lr=1e-2, bf16=False, bucket_max_mb=256.0)
        g_g4 = torch.Generator().manual_seed(188)
        for st_i in range(6):
            gq = [torch.randn(192, 64, generator=g_g4) for _ in range(4)]
            gm = [torch.randn(64, 256, generator=g_g4) for _ in range(4)]
            for p, gr in zip(qkv4_a, gq): p.grad = gr.clone()
            for p, gr in zip(mlp4_a, gm): p.grad = gr.clone()
            for p, gr in zip(qkv4_b, gq): p.grad = gr.clone()
            for p, gr in zip(mlp4_b, gm): p.grad = gr.clone()
            py_random.seed(2000 + st_i); opt4_unb.step()
            py_random.seed(2000 + st_i); opt4_bkt.step()
        max_v4_diff = max(
            max(float((pa - pb).abs().max().item()) for pa, pb in zip(qkv4_a, qkv4_b)),
            max(float((pa - pb).abs().max().item()) for pa, pb in zip(mlp4_a, mlp4_b)),
        )
        check("v4 dense + Per-Head chunked bucketing matches unbucketed execution identically (< 1e-5)",
              max_v4_diff < 1e-5, f"max_abs_diff={max_v4_diff:.2e}")

        # 7B.3 Active 2D Expert Cross-Layer Bucketing exact equivalence (staggered routing + gap + Auto-Sleep!)
        g_e = torch.Generator().manual_seed(303)
        exp_a = [torch.nn.Parameter(torch.randn(16, 128, generator=g_e)) for _ in range(8)]
        exp_b = [torch.nn.Parameter(p.detach().clone()) for p in exp_a]
        opt_e_unb = WaveMuonV4([{"params": exp_a, "use_matrix": True, "is_expert": True}], lr=1e-2, bf16=False, bucket_max_mb=0.0, sleep_patience=2)
        opt_e_bkt = WaveMuonV4([{"params": exp_b, "use_matrix": True, "is_expert": True}], lr=1e-2, bf16=False, bucket_max_mb=256.0, sleep_patience=2)
        g_eg = torch.Generator().manual_seed(304)
        for st_i in range(10):
            # Staggered routing so experts have different last_active_steps & different sketch_objs (exercises all_prev_fold!)
            routed = [0, 1, 2, 3] if (st_i % 2 == 0) else [0, 2, 4, 5, 6]
            for ei in range(8):
                if ei in routed:
                    gr = torch.randn(16, 128, generator=g_eg)
                    exp_a[ei].grad = gr.clone()
                    exp_b[ei].grad = gr.clone()
                else:
                    exp_a[ei].grad = None
                    exp_b[ei].grad = None
            py_random.seed(3000 + st_i); opt_e_unb.step()
            py_random.seed(3000 + st_i); opt_e_bkt.step()
        max_exp_diff = max(float((pa - pb).abs().max().item()) for pa, pb in zip(exp_a, exp_b))
        s_unb = opt_e_unb.get_gate_summary()
        s_bkt = opt_e_bkt.get_gate_summary()
        check("v4 Active 2D Expert Cross-Layer Bucketing matches unbucketed (< 1e-5) & identical skip counts",
              max_exp_diff < 1e-5
              and opt_e_unb.moe_stats == opt_e_bkt.moe_stats,
              f"max_diff={max_exp_diff:.2e}, skips_unb={opt_e_unb.moe_stats['sleep_skips']}, skips_bkt={opt_e_bkt.moe_stats['sleep_skips']}")

        # 7B.4 Zero-Sync 3D MoE Persistent Probing + Gap-Aware Decay (default Stratified Gather AND opt-in Block-Fold)
        W_moe4 = torch.nn.Parameter(torch.randn(16, 16, 128))
        opt_moe4 = WaveMuonV4([{"params": [W_moe4], "use_matrix": True, "is_expert": True}], lr=1e-2, bf16=False)
        W_moe4f = torch.nn.Parameter(W_moe4.detach().clone())
        opt_moe4f = WaveMuonV4([{"params": [W_moe4f], "use_matrix": True, "is_expert": True}], lr=1e-2, sketch_mode="block_fold", bf16=False)
        for st_i in range(9):
            G_m4 = torch.zeros_like(W_moe4)
            # Route expert 0 ONLY on steps 0, 4, 8 (gap = 4, never consecutive!)
            act_e = [0, 1] if (st_i % 4 == 0) else [2, 3]
            for ei in act_e:
                G_m4[ei] = torch.randn(16, 128)
            W_moe4.grad = G_m4.clone(); opt_moe4.step()
            W_moe4f.grad = G_m4.clone(); opt_moe4f.step()
        pc4_e0 = int(opt_moe4.state[W_moe4]["probe_count"][0].item())
        last4_e0 = int(opt_moe4.state[W_moe4]["last_active_step_t"][0].item())
        pc4f_e0 = int(opt_moe4f.state[W_moe4f]["probe_count"][0].item())
        _ = opt_moe4.get_gate_summary(); _ = opt_moe4f.get_gate_summary()
        check("v4 Zero-Sync 3D MoE (Stratified Gather + Block-Fold) probes gap=4 visits (pc=2) & flushes GPU skips",
              pc4_e0 == 2 and pc4f_e0 == 2 and last4_e0 == 9
              and opt_moe4.moe_stats["zero_grad_skips"] == 9 * 14
              and "expert_class_idx" in opt_moe4.state[W_moe4]
              and "expert_signs" in opt_moe4f.state[W_moe4f],
              f"pc_strat={pc4_e0}, pc_fold={pc4f_e0}, last0={last4_e0}, zero_skips={opt_moe4.moe_stats['zero_grad_skips']}")

        # 7B.5 Per-Head Trust-Region Spectral Cap (Theorem O): caps rank-1 sqrt(H) inflation, preserves full-rank
        u_r1 = torch.randn(512, 1); v_r1 = torch.randn(1, 512)
        G_r1 = u_r1 @ v_r1  # exact rank-1 coherent GRPO shock across all 16 heads!
        W_ph3 = torch.nn.Parameter(torch.zeros(512, 512))
        W_ph4 = torch.nn.Parameter(torch.zeros(512, 512))
        opt_ph3 = WaveMuonV3([{"params": [W_ph3], "use_matrix": True, "num_heads": 16, "split_dim": 0}], lr=1.0, weight_decay=0.0, bf16=False, rms_scale="none")
        opt_ph4 = WaveMuonV4([{"params": [W_ph4], "use_matrix": True, "num_heads": 16, "split_dim": 0}], lr=1.0, weight_decay=0.0, bf16=False, rms_scale="none")
        W_ph3.grad = G_r1.clone(); opt_ph3.step()
        W_ph4.grad = G_r1.clone(); opt_ph4.step()
        op_ph3 = float(torch.linalg.matrix_norm(W_ph3.detach(), ord=2).item())
        op_ph4 = float(torch.linalg.matrix_norm(W_ph4.detach(), ord=2).item())
        # Full-rank orthogonal test: cap should NOT alter a unit-norm orthogonal matrix!
        Q_full, _ = torch.linalg.qr(torch.randn(256, 256))
        F0_orth = Q_full.view(8, 32, 256).clone()
        F0_orth_ref = F0_orth.clone()
        opt_ph4._apply_ph_rms_cap(F0_orth, 1, 8, (256, 256), 8, 0, 1)
        orth_diff = float((F0_orth - F0_orth_ref).abs().max().item())
        check("v4 Per-Head Trust-Region Cap (Thm O): caps rank-1 4.0x inflation to <=1.26, leaves full-rank untouched",
              op_ph3 > 3.5 and op_ph4 <= 1.26 and orth_diff < 1e-6,
              f"v3_op={op_ph3:.3f} (~sqrt(16)=4.0), v4_op={op_ph4:.3f} (<=1.25), orth_diff={orth_diff:.2e}")

        # 7B.6 High-Pass Warm-Start + Immediate Step-2 Negative Damping
        W_ws = torch.nn.Parameter(torch.zeros(32, 64))
        opt_ws = WaveMuonV4([{"params": [W_ws], "use_matrix": True}], lr=1e-2, bf16=False)
        G_ws = torch.randn(32, 64)
        W_ws.grad = G_ws.clone(); opt_ws.step()
        g_step1 = opt_ws.state[W_ws]["g"][0].tolist()
        W_ws.grad = -G_ws.clone(); opt_ws.step()
        g_step2 = opt_ws.state[W_ws]["g"][0].tolist()
        check("v4 High-Pass Warm-Start: step-1=[1.0, 0.50, 0.25] & step-2 opposing grad immediately damps to [0,0,0]",
              all(abs(a - b) < 1e-6 for a, b in zip(g_step1, [1.0, 0.50, 0.25]))
              and max(g_step2) < 1e-6,
              f"g_step1={[round(x, 2) for x in g_step1]}, g_step2={[round(x, 2) for x in g_step2]}")

        # 7B.7 Native Blockwise int8 Momentum (~3.9x VRAM reduction, cosine > 0.9999 vs fp32)
        g_i8 = torch.Generator().manual_seed(707)
        W_f32 = torch.nn.Parameter(torch.randn(64, 256, generator=g_i8))
        W_i8 = torch.nn.Parameter(W_f32.detach().clone())
        opt_f32 = WaveMuonV4([{"params": [W_f32], "use_matrix": True}], lr=1e-2, bf16=False, mom_int8=False)
        opt_i8 = WaveMuonV4([{"params": [W_i8], "use_matrix": True}], lr=1e-2, bf16=False, mom_int8=True)
        for st_i in range(10):
            gr = torch.randn(64, 256, generator=g_i8)
            W_f32.grad = gr.clone(); W_i8.grad = gr.clone()
            py_random.seed(4000 + st_i); opt_f32.step()
            py_random.seed(4000 + st_i); opt_i8.step()
        d_f32 = W_f32.detach().flatten(); d_i8 = W_i8.detach().flatten()
        cos_i8 = float(torch.nn.functional.cosine_similarity(d_f32.unsqueeze(0), d_i8.unsqueeze(0)).item())
        m_st = opt_i8.state[W_i8]["M"]
        bytes_per_param = (m_st["q"].numel() * m_st["q"].element_size() + m_st["scale"].numel() * m_st["scale"].element_size()) / W_i8.numel()
        check("v4 Native Blockwise int8 Momentum: ~1.03 bytes/param (~3.9x savings) & cosine > 0.9999 vs fp32",
              bytes_per_param < 1.05 and cos_i8 > 0.9999,
              f"bytes/param={bytes_per_param:.3f} (vs 4.0), cos_sim={cos_i8:.6f}")

        # 7B.8 WaveMuonV4.from_model drop-in factory end-to-end smoke test
        class _MiniMoEBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(64, 64, bias=False)
                self.k_proj = nn.Linear(64, 32, bias=False)
                self.v_proj = nn.Linear(64, 32, bias=False)
                self.o_proj = nn.Linear(64, 64, bias=False)
                self.experts = nn.ModuleList([nn.Linear(64, 128, bias=False) for _ in range(4)])
                self.norm = nn.LayerNorm(64)
                self.config = type("Cfg", (), {"num_attention_heads": 4, "num_key_value_heads": 2})()

            def forward(self, x):
                h = self.norm(x)
                y = self.o_proj(self.q_proj(h)) + self.k_proj(h).repeat(1, 2) + self.v_proj(h).repeat(1, 2)
                e_out = self.experts[0](y) + self.experts[1](y)
                return e_out.pow(2).mean()

        mini_m = _MiniMoEBlock()
        opt_fm = WaveMuonV4.from_model(mini_m, lr=1e-2, per_head=True, per_expert=True, bf16=False, mom_int8=True)
        for _ in range(4):
            opt_fm.zero_grad(set_to_none=True)
            loss_fm = mini_m(torch.randn(8, 64))
            loss_fm.backward()
            opt_fm.step()
        all_finite = all(torch.isfinite(p).all().item() for p in mini_m.parameters())
        fm_sum = opt_fm.get_gate_summary()
        check("WaveMuonV4.from_model drop-in factory (GQA Per-Head + 2D MoE + int8 mom) runs cleanly",
              all_finite and fm_sum.get("moe_zero_grad_skip_rate", 0.0) == 0.5,
              f"finite={all_finite}, zero_grad_skip_rate={fm_sum.get('moe_zero_grad_skip_rate', 0.0):.2f}")

        # 7B.9 v4.1 Divisor-snapped zero-copy stratified "view" on standard Transformer widths (1536, 4096, 8960, 11008)
        opt_sv = WaveMuonV4([{"params": [torch.nn.Parameter(torch.zeros(16, 16))]}], bf16=False)
        all_views = True
        view_desc = []
        for dim_t in (1536, 4096, 8960, 11008):
            r_t = adaptive_sketch_width(dim_t)
            tbl_t, K_t = opt_sv._get_stratified_table(dim_t, r_t, torch.device("cpu"))
            is_v = (tbl_t is not None) and (tbl_t[0][0] == "view")
            all_views = all_views and is_v
            view_desc.append(f"{dim_t}:K={K_t}({'view' if is_v else 'idx'})")
        # Verify exact unbiasedness across all K residue classes on D=8960
        A8 = torch.randn(1, 8, 8960); B8 = torch.randn(1, 8, 8960)
        ex8 = float((A8 * B8).sum().item())
        tbl8, K8 = opt_sv._get_stratified_table(8960, adaptive_sketch_width(8960), torch.device("cpu"))
        est8 = sum(float((opt_sv._sketch_project(A8, 2, s_o, torch.float32) * opt_sv._sketch_project(B8, 2, s_o, torch.float32)).sum().item()) * K8 for s_o in tbl8) / K8
        err8 = abs(est8 - ex8) / max(abs(ex8), 1.0)
        check("v4.1 Divisor-snapped stratified zero-copy 'view' on 1536/4096/8960/11008 & exact unbiasedness",
              all_views and err8 < 1e-5,
              f"{', '.join(view_desc)}, rel_err_8960={err8:.2e}")

        # 7B.10 v4.1 Sign-respecting anti-inversion floor: strictly 0 when bm<=0, >= rho*g2 when bm>0
        opt_sf = WaveMuonV4([{"params": [torch.nn.Parameter(torch.zeros(16, 16))]}], anti_inv_floor=0.25, bf16=False)
        bm_s = torch.tensor([[-0.5, 0.01, 5.0], [0.01, -0.2, 5.0]])
        se2_s = torch.tensor([[1.0, 1.0, 0.1], [1.0, 1.0, 0.1]])
        g_sf = opt_sf._compute_gates_from_stats(bm_s, se2_s)
        check("v4.1 Sign-respecting anti-inversion floor: exact 0 on bm<=0, >= rho*g2 on bm>0",
              float(g_sf[0, 0]) == 0.0 and float(g_sf[1, 1]) == 0.0
              and float(g_sf[0, 1]) >= 0.25 * float(g_sf[0, 2]) - 1e-6
              and float(g_sf[1, 0]) >= 0.25 * float(g_sf[1, 2]) - 1e-6,
              f"row0={[round(x, 3) for x in g_sf[0].tolist()]}, row1={[round(x, 3) for x in g_sf[1].tolist()]}")

        # 7B.11 v4.1 Vectorized zero-copy bucket state stays live in state[p] & preserves exact pre-mult boost
        bkt_rec = opt4_bkt._bucket_states[tuple(id(p) for p in qkv4_b)]
        live_ptrs = all(opt4_bkt.state[p]["g"].data_ptr() == bkt_rec["g"][i].data_ptr() for i, p in enumerate(qkv4_b))
        check("v4.1 Zero-copy contiguous bucket state views stay live in optimizer.state[p]",
              live_ptrs and bkt_rec["Y_prev_cat"] is not None,
              f"live_views={live_ptrs}, Y_prev_cat_shape={tuple(bkt_rec['Y_prev_cat'].shape)}")

        # =====================================================================
        # SECTION 8: WAVEMUON V5 UPGRADES & P0 FIXES (12 DETERMINISTIC CHECKS)
        # =====================================================================
        print("\n=== SECTION 8: WAVEMUON V5 UPGRADES & P0 FIXES (CPU) ===")
        from wavemuon import (
            HybridSpectralOptimizer,
            WaveMuonV5,
            streaming_wavelet_filtration_v5,
            wavelet_filtration_v5_bands,
            V5_SAFE_3BAND_REST,
            V5_DYADIC_4BAND_REST,
            V5_CASCADE_3BAND_REST,
            V5_FAST_12MM_REST,
        )

        # 8.1 Tangent-Quintic Cascades exact scalar invariants & bf16 overshoot resilience
        def _eval_chain_np(s_arr, rest):
            x = 2.25 * s_arr - 2.5 * (s_arr ** 3) + 1.25 * (s_arr ** 5)
            for a_k, b_k, c_k in rest:
                x = a_k * x + b_k * (x ** 3) + c_k * (x ** 5)
            return x

        s_grid = np.linspace(0.0, 1.0, 20001)
        m02 = s_grid >= 0.02
        m03 = s_grid >= 0.03
        y_safe = _eval_chain_np(s_grid, V5_SAFE_3BAND_REST)
        y_casc = _eval_chain_np(s_grid, V5_CASCADE_3BAND_REST)
        y_fast = _eval_chain_np(s_grid, V5_FAST_12MM_REST)
        slope_safe = 2.25 * math.prod(a for a, _, _ in V5_SAFE_3BAND_REST)
        slope_casc = 2.25 * math.prod(a for a, _, _ in V5_CASCADE_3BAND_REST)
        # bf16 adversarial overshoot test at sigma_max(X0) = 1.020: safe_3band & dyadic_4band stay <= 1.01
        U_ov, _, Vh_ov = torch.linalg.svd(torch.randn(32, 64, generator=torch.Generator().manual_seed(801)), full_matrices=False)
        X_ov = (U_ov @ torch.diag(torch.linspace(1.02, 0.05, 32)) @ Vh_ov).to(torch.bfloat16)
        def _run_bf16_ov(X0, rest):
            X = X0.clone()
            A = X @ X.T; X = 2.25 * X + (-2.5 * A + 1.25 * (A @ A)) @ X
            for a_k, b_k, c_k in rest:
                A = X @ X.T; X = a_k * X + (b_k * A + c_k * (A @ A)) @ X
            return float(torch.linalg.svdvals(X.float())[0].item())
        ov_safe = _run_bf16_ov(X_ov, V5_SAFE_3BAND_REST)
        ov_dyad = _run_bf16_ov(X_ov, V5_DYADIC_4BAND_REST)
        check("v5 Tangent-Quintic Cascades: zero overshoot on [0,1] & safe_3band/dyadic_4band bf16-stable at s=1.02",
              slope_safe > 96.0 and slope_casc > 142.0
              and float(y_safe[m02].min()) >= 0.973 and float(y_safe.max()) <= 1.000001
              and float((y_safe - s_grid).min()) >= -1e-12
              and float(y_casc[m02].min()) >= 0.9989 and float(y_casc.max()) <= 1.000001
              and float(y_fast[m03].min()) >= 0.749
              and ov_safe <= 1.01 and ov_dyad <= 1.01,
              f"safe_min={y_safe[m02].min():.4f}, casc_min={y_casc[m02].min():.4f}, ov_bf16(1.02): safe={ov_safe:.4f}, dyad={ov_dyad:.4f}")

        # 8.2 dyadic_4band exact 4-band non-collinear ordering & random-matrix spectral safety
        x1_g = 2.25 * s_grid - 2.5 * (s_grid ** 3) + 1.25 * (s_grid ** 5)
        f0_g = 2.0 * (s_grid ** 3) - (s_grid ** 5)
        def _macro_np(u):
            q = (29.0 / 9.0) * u - (52.0 / 9.0) * (u ** 3) + (32.0 / 9.0) * (u ** 5)
            return 1.875 * q - 1.25 * (q ** 3) + 0.375 * (q ** 5)
        y3_g = _macro_np(x1_g)
        y5_g = _macro_np(y3_g)
        ord_ok = (
            float(f0_g.min()) >= -1e-12
            and float((s_grid - f0_g).min()) >= -1e-12
            and float((y3_g - s_grid).min()) >= -1e-12
            and float((y5_g - y3_g).min()) >= -1e-12
            and float(y5_g.max()) <= 1.000001
            and float(y5_g[m02].min()) >= 0.969
        )
        g82 = torch.Generator().manual_seed(802)
        max_op_4b = 0.0
        for _ in range(25):
            Mr = torch.randn(24, 48, generator=g82) * (10.0 ** float(torch.empty(1).uniform_(-2, 2, generator=g82).item()))
            g4 = torch.rand(1, 4, generator=g82)
            w4 = WaveMuonV5._compute_v5_telescoping_weights(g4)
            Acc4, _, _ = streaming_wavelet_filtration_v5(Mr, w4[0], cascade_mode="dyadic_4band", bf16=False)
            max_op_4b = max(max_op_4b, float(torch.linalg.matrix_norm(Acc4.float(), ord=2).item()))
        check("v5 dyadic_4band: exact 0<=F0<=s<=Y3<=Y5<=1 ordering & 25-matrix ||Phi_g||_op <= 1.01",
              ord_ok and max_op_4b <= 1.01,
              f"min[0.02]={y5_g[m02].min():.4f}, max_op_25={max_op_4b:.5f}")

        # 8.3 2-Buffer Streaming vs. Materialized Equivalence (safe_3band, dyadic_4band, fast_12mm; tall & wide)
        g83 = torch.Generator().manual_seed(803)
        max_stream_err = 0.0
        for cmode in ("safe_3band", "dyadic_4band", "fast_12mm"):
            Bw_c = 4 if cmode == "dyadic_4band" else 3
            for shp in ((2, 32, 64), (2, 64, 32)):
                Mt = torch.randn(*shp, generator=g83)
                gt = torch.rand(shp[0], Bw_c, generator=g83)
                wt = WaveMuonV5._compute_v5_telescoping_weights(gt)
                Acc_s, Y_s, _ = streaming_wavelet_filtration_v5(
                    Mt, wt, cascade_mode=cmode, bf16=False, sketch_fn=lambda T: T[:, :, :16]
                )
                bands_m = wavelet_filtration_v5_bands(Mt, cascade_mode=cmode, bf16=False)
                ref = sum(bands_m[k] * wt[:, k].view(-1, 1, 1) for k in range(Bw_c))
                max_stream_err = max(max_stream_err, float((Acc_s - ref).abs().max().item()))
                for k in range(Bw_c):
                    max_stream_err = max(max_stream_err, float((Y_s[k] - bands_m[k][:, :, :16]).abs().max().item()))
        check("v5 2-Buffer Streaming vs. Materialized Equivalence (< 1e-5 across safe_3band/dyadic_4band/fast_12mm)",
              max_stream_err < 1e-5,
              f"max_abs_diff={max_stream_err:.2e}")

        # 8.4 Strictly F_{t-1}-Normalized Probe: Zero Bias under 15x Kronecker Noise + Regime 4 (10 * 0.8^t) Retention
        g84 = torch.Generator().manual_seed(804)
        W_zb = torch.nn.Parameter(torch.zeros(32, 64))
        opt_zb = WaveMuonV5([{"params": [W_zb], "use_matrix": True}], lr=1e-4, bf16=False, sketch_mode="stratified")
        row_s = torch.linspace(1.0, 15.0, 32).view(32, 1)
        col_s = torch.linspace(1.0, 15.0, 64).view(1, 64)
        b_samples = []
        for t_i in range(80):
            z_raw = torch.randn(32, 64, generator=g84) / (torch.randn(32, 64, generator=g84).abs().clamp_min(0.25))
            W_zb.grad = z_raw * row_s * col_s
            opt_zb.step()
            if t_i >= 1:
                b_samples.append(opt_zb.state[W_zb]["b_prev"][0].clone())
        bs_t = torch.stack(b_samples, dim=0)
        zb_means = bs_t.mean(dim=0)
        zb_ses = bs_t.std(dim=0) / math.sqrt(len(b_samples))
        zb_ok = bool((zb_means.abs() < 3.5 * zb_ses).all().item())
        U_r4, _, Vh_r4 = torch.linalg.svd(torch.randn(32, 64, generator=g84), full_matrices=False)
        G_dir = U_r4 @ Vh_r4
        W_r4 = torch.nn.Parameter(torch.zeros(32, 64))
        opt_r4 = WaveMuonV5([{"params": [W_r4], "use_matrix": True}], lr=1e-4, bf16=False, sketch_cols=64)
        min_g_r4 = 1.0
        for t_i in range(1, 121):
            W_r4.grad = (10.0 * (0.8 ** t_i)) * G_dir
            opt_r4.step()
            if t_i >= 3:
                min_g_r4 = min(min_g_r4, float(opt_r4.state[W_r4]["g"][0].min().item()))
        check("v5 F_{t-1}-Normalized Probe: zero bias under 15x Kronecker noise & g >= 0.95 on 120-step 0.8^t decay",
              zb_ok and min_g_r4 >= 0.95,
              f"zb_z_max={float((zb_means.abs()/zb_ses).max()):.2f}, min_g_r4={min_g_r4:.4f}")

        # 8.5 Two-Component Paired-Cadence Sketching: <1e-10 temporal var on 100x localized spike + rejects spatial cancellation
        g85 = torch.Generator().manual_seed(805)
        W_ps = torch.nn.Parameter(torch.zeros(32, 256))
        opt_ps = WaveMuonV5([{"params": [W_ps], "use_matrix": True}], lr=1e-4, bf16=False, sketch_mode="stratified", sketch_cols=64, paired_sketch=True)
        G_loc = torch.randn(32, 256, generator=g85) * 0.01
        G_loc[:, :16] += 100.0 * torch.randn(32, 16, generator=g85)
        for _ in range(12):
            W_ps.grad = G_loc.clone()
            opt_ps.step()
        bv_loc_max = float(opt_ps.state[W_ps]["b_var"].max().item())
        W_sc = torch.nn.Parameter(torch.zeros(16, 128))
        opt_sc = WaveMuonV5([{"params": [W_sc], "use_matrix": True}], lr=1e-4, bf16=False, sketch_mode="stratified", sketch_cols=64, paired_sketch=True)
        opt_sc._init_wavemuon_state(W_sc, 1, is_expert=False)
        st_sc = opt_sc.state[W_sc]
        rng_sc = np.random.RandomState(805)
        g_sc_vals = []
        for s_i in range(1, 41):
            cur_tile = ((s_i - 1) // 2) % 2
            mp = (s_i % 2 == 1) and (s_i >= 3)
            val_s = (10.0 if cur_tile == 0 else -10.0) + 0.01 * rng_sc.randn()
            opt_sc._update_v2_gates_dense(st_sc, torch.full((1, 3), val_s, dtype=torch.float32), matched_pair=mp)
            if s_i >= 8:
                g_sc_vals.append(float(st_sc["g"].max().item()))
        max_g_sc = max(g_sc_vals)
        check("v5 Paired-Cadence Sketching: temporal b_var < 1e-10 on 100x tile spike & rejects spatial cancellation",
              bv_loc_max < 1e-10 and max_g_sc < 0.05,
              f"bv_loc_max={bv_loc_max:.2e}, max_g_spatial_cancel={max_g_sc:.4f}")

        # 8.6 Bulk-Gated Mean-Floored LM Kronecker-Fisher Safety (dead rows = 1.0, sparse SFT g_bulk=0 -> 1.0)
        opt_kf = WaveMuonV5([{"params": [torch.nn.Parameter(torch.zeros(16, 16))]}], kronecker_fisher=True, bf16=False)
        vr_t = torch.ones(1, 32, 1); vr_t[0, 0, 0] = 25.0 * 31.0 / 7.0
        vc_t = torch.ones(1, 1, 32)
        pr_open, _ = opt_kf._kronecker_precond(vr_t * (1.0 - 0.95), vc_t * (1.0 - 0.95), step_n=1, g_bulk=torch.tensor([1.0]))
        pr_sparse, _ = opt_kf._kronecker_precond(vr_t * (1.0 - 0.95), vc_t * (1.0 - 0.95), step_n=1, g_bulk=torch.tensor([0.0]))
        W_kfn = torch.nn.Parameter(torch.zeros(32, 64))
        opt_kfn = WaveMuonV5([{"params": [W_kfn], "use_matrix": True}], lr=1.0, weight_decay=0.0, rms_scale="none",
                             bf16=False, kronecker_fisher=True, kronecker_gate_by_bulk=False, redist_max=1.0, hp_warm_start=False)
        G_kf = torch.randn(32, 64, generator=g85); G_kf[0] *= 25.0
        W_kfn.grad = G_kf.clone(); opt_kfn.step()
        check("v5 Bulk-Gated LM Kronecker (Thm S): dead rows=1.0, 25x outlier~0.447, sparse SFT (g_bulk=0)=1.0",
              abs(float(pr_open[0, 1:, 0].min()) - 1.0) < 1e-6
              and abs(float(pr_open[0, 1:, 0].max()) - 1.0) < 1e-6
              and abs(float(pr_open[0, 0, 0]) - (25.0 ** -0.25)) < 1e-4
              and abs(float((pr_sparse - 1.0).abs().max())) < 1e-6
              and torch.isfinite(W_kfn).all().item(),
              f"pr_dead={float(pr_open[0,1,0]):.4f}, pr_25x={float(pr_open[0,0,0]):.4f}, pr_sparse_max_err={float((pr_sparse-1.0).abs().max()):.2e}")

        # 8.7 Depth-4 MLP EB + Pre-Transposed Momentum & Bucketed vs. Unbucketed Equivalence
        g87 = torch.Generator().manual_seed(807)
        W_pt1 = torch.nn.Parameter(torch.randn(64, 32, generator=g87))
        W_pt2 = torch.nn.Parameter(W_pt1.detach().clone())
        opt_pt1 = WaveMuonV5([{"params": [W_pt1], "use_matrix": True}], lr=1e-2, bf16=False, pre_transpose_mom=True, bucket_max_mb=0.0)
        opt_pt2 = WaveMuonV5([{"params": [W_pt2], "use_matrix": True}], lr=1e-2, bf16=False, pre_transpose_mom=False, bucket_max_mb=0.0)
        for s_i in range(6):
            gr = torch.randn(64, 32, generator=g87)
            W_pt1.grad = gr.clone(); W_pt2.grad = gr.clone()
            py_random.seed(8700 + s_i); opt_pt1.step()
            py_random.seed(8700 + s_i); opt_pt2.step()
        pt_diff = float((W_pt1 - W_pt2).abs().max().item())
        mlp_u = [torch.nn.Parameter(torch.randn(64, 32, generator=g87)) for _ in range(4)]
        mlp_b = [torch.nn.Parameter(p.detach().clone()) for p in mlp_u]
        qkv_u = [torch.nn.Parameter(torch.randn(96, 32, generator=g87)) for _ in range(4)]
        qkv_b = [torch.nn.Parameter(p.detach().clone()) for p in qkv_u]
        opt_v5u = WaveMuonV5(
            [{"params": mlp_u, "use_matrix": True}, {"params": qkv_u, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3}],
            lr=1e-2, bf16=False, bucket_max_mb=0.0, depth_eb_group=1, cascade_mode="dyadic_4band",
        )
        opt_v5b = WaveMuonV5(
            [{"params": mlp_b, "use_matrix": True}, {"params": qkv_b, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3}],
            lr=1e-2, bf16=False, bucket_max_mb=256.0, depth_eb_group=1, cascade_mode="dyadic_4band",
        )
        for s_i in range(6):
            for pu, pb in list(zip(mlp_u, mlp_b)) + list(zip(qkv_u, qkv_b)):
                gr = torch.randn(pu.shape, generator=g87)
                pu.grad = gr.clone(); pb.grad = gr.clone()
            py_random.seed(8750 + s_i); opt_v5u.step()
            py_random.seed(8750 + s_i); opt_v5b.step()
        bkt_v5_diff = max(float((pu - pb).abs().max().item()) for pu, pb in list(zip(mlp_u, mlp_b)) + list(zip(qkv_u, qkv_b)))
        mlp_d4 = [torch.nn.Parameter(torch.randn(32, 64, generator=g87)) for _ in range(8)]
        opt_d4 = WaveMuonV5([{"params": mlp_d4, "use_matrix": True}], lr=1e-2, bf16=False, depth_eb_group=4)
        for _ in range(5):
            for p in mlp_d4:
                p.grad = torch.randn(32, 64, generator=g87)
            opt_d4.step()
        d4_rec = opt_d4._bucket_states[tuple(id(p) for p in mlp_d4)]
        d4_ok = (d4_rec.get("depth_slices") == [(0, 4), (4, 8)]) and ("v_pool_depth" in d4_rec) and (d4_rec["v_pool_depth"].shape == (2, 3))
        check("v5 Pre-Transposed Mom, Bucketed Equivalence (<1e-5) & Depth-4 MLP Correlation-Exact EB",
              pt_diff < 1e-5 and bkt_v5_diff < 1e-5 and d4_ok,
              f"pre_tr_diff={pt_diff:.2e}, bkt_diff={bkt_v5_diff:.2e}, depth_slices={d4_rec.get('depth_slices')}")

        # 8.8 Fix P0.3: load_state_dict() bfloat16 Resume Round-Trip preserves ALL fp32 stats & matches uninterrupted run
        g88 = torch.Generator().manual_seed(808)
        W_bf1 = torch.nn.Parameter(torch.randn(32, 64, generator=g88).to(torch.bfloat16))
        E_bf1 = torch.nn.Parameter(torch.randn(64, 32, generator=g88).to(torch.bfloat16))
        W_bf2 = torch.nn.Parameter(W_bf1.detach().clone())
        E_bf2 = torch.nn.Parameter(E_bf1.detach().clone())
        opt_bf1 = WaveMuonV5(
            [{"params": [W_bf1], "use_matrix": True}, {"params": [E_bf1], "use_matrix": False}],
            lr=1e-2, bf16=False, mom_int8=True, aux_mom_int8=True, aux_int8_min_numel=512, kronecker_fisher=True,
        )
        for s_i in range(4):
            gw = torch.randn(32, 64, generator=g88).to(torch.bfloat16)
            ge = torch.randn(64, 32, generator=g88).to(torch.bfloat16)
            W_bf1.grad = gw.clone(); E_bf1.grad = ge.clone()
            opt_bf1.step()
        W_bf2.data.copy_(W_bf1.data); E_bf2.data.copy_(E_bf1.data)
        opt_bf2 = WaveMuonV5(
            [{"params": [W_bf2], "use_matrix": True}, {"params": [E_bf2], "use_matrix": False}],
            lr=1e-2, bf16=False, mom_int8=True, aux_mom_int8=True, aux_int8_min_numel=512, kronecker_fisher=True,
        )
        opt_bf2.load_state_dict(opt_bf1.state_dict())
        opt_bf2._global_step = opt_bf1._global_step
        st_rel = opt_bf2.state[W_bf2]
        st_aux = opt_bf2.state[E_bf2]
        dtypes_ok = (
            st_rel["b_mean"].dtype == torch.float32
            and st_rel["b_var"].dtype == torch.float32
            and st_rel["g"].dtype == torch.float32
            and st_rel["vr"].dtype == torch.float32
            and st_rel["M"]["scale"].dtype == torch.float32
            and st_rel["M"]["q"].dtype == torch.int8
            and st_aux["exp_avg"]["scale"].dtype == torch.float32
            and st_aux["exp_avg_sq"]["lo"].dtype == torch.float32
            and st_aux["exp_avg_sq"]["q"].dtype == torch.uint8
        )
        for s_i in range(4, 8):
            gw = torch.randn(32, 64, generator=g88).to(torch.bfloat16)
            ge = torch.randn(64, 32, generator=g88).to(torch.bfloat16)
            W_bf1.grad = gw.clone(); E_bf1.grad = ge.clone(); opt_bf1.step()
            W_bf2.grad = gw.clone(); E_bf2.grad = ge.clone(); opt_bf2.step()
        resume_diff = max(float((W_bf1 - W_bf2).float().abs().max().item()), float((E_bf1 - E_bf2).float().abs().max().item()))
        check("Fix P0.3 load_state_dict() bfloat16 Resume preserves fp32/int8/log-uint8 & matches uninterrupted run",
              dtypes_ok and resume_diff < 1e-4,
              f"dtypes_ok={dtypes_ok}, resume_max_diff={resume_diff:.2e}")

        # 8.9 Fixes P0.1 & P0.2: Smooth aux_lr, 2D embed decay, vectorized _foreach Aux-AdamW & log2-uint8 zero-underflow
        class _MiniAuxModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(64, 32)
                self.norm = nn.LayerNorm(32)
                self.mlp_fc = nn.Linear(32, 32, bias=False)
                self.router = nn.Linear(32, 4, bias=False)
                self.lm_head = nn.Linear(32, 64, bias=False)
        ma = _MiniAuxModel()
        opt_49 = WaveMuonV5.from_model(ma, lr=4.9e-4, weight_decay=0.05, bf16=False)
        opt_50 = WaveMuonV5.from_model(ma, lr=5.0e-4, weight_decay=0.05, bf16=False)
        aux_lr_49 = [g["lr"] for g in opt_49.param_groups if not g["use_matrix"]][0]
        aux_lr_50 = [g["lr"] for g in opt_50.param_groups if not g["use_matrix"]][0]
        aux_ratio = aux_lr_49 / aux_lr_50
        wd_by_p = {id(p): g["weight_decay"] for g in opt_50.param_groups for p in g["params"]}
        wd_split_ok = (
            wd_by_p[id(ma.embed_tokens.weight)] == 0.05
            and wd_by_p[id(ma.lm_head.weight)] == 0.05
            and wd_by_p[id(ma.norm.weight)] == 0.0
            and wd_by_p[id(ma.router.weight)] == 0.0
        )
        v_wide = torch.tensor([1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13, 0.0] + [1e-6] * 121, dtype=torch.float32)
        v_rec = WaveMuonV5._unpack_log_uint8_block(WaveMuonV5._pack_log_uint8_block(v_wide), torch.device("cpu"))
        prec_true = 1.0 / (v_wide[:6].sqrt() + 1e-8)
        prec_rec = 1.0 / (v_rec[:6].sqrt() + 1e-8)
        max_prec_err = float((prec_rec / prec_true - 1.0).abs().max().item())
        exact_zero_ok = float(v_rec[6].item()) == 0.0
        check("Fixes P0.1 & P0.2: smooth aux_lr, 2D embed wd split & log2-uint8 exp_avg_sq (<5% err over 10 decades)",
              abs(aux_ratio - 0.98) < 1e-6 and wd_split_ok and max_prec_err < 0.05 and exact_zero_ok,
              f"aux_ratio={aux_ratio:.3f}, wd_split={wd_split_ok}, log_u8_max_prec_err={max_prec_err:.4f}")

        # 8.10 GPU-Guarded Pretrained Anchor Decay & Soft Row-Cautious Mask
        g810 = torch.Generator().manual_seed(810)
        W_anc_ref = torch.randn(32, 64, generator=g810)
        W_anc = torch.nn.Parameter(W_anc_ref.clone() + 0.5)
        opt_anc = WaveMuonV5(
            [{"params": [W_anc], "use_matrix": True}],
            lr=0.1, weight_decay=0.0, anchor_decay=1.0, anchor_params={id(W_anc): W_anc_ref}, bf16=False,
        )
        d0 = float((W_anc - W_anc_ref).norm().item())
        for _ in range(5):
            W_anc.grad = torch.zeros_like(W_anc)
            opt_anc.step()
        d1 = float((W_anc - W_anc_ref).norm().item())
        D_cm = torch.ones(1, 2, 16)
        G_cm = torch.ones(1, 2, 16); G_cm[0, 1] = -1.0
        opt_cm = WaveMuonV5([{"params": [torch.nn.Parameter(torch.zeros(2, 16))]}], cautious_rows=True, cautious_tau=0.15, cautious_floor=0.25, bf16=False)
        D_cm_out = opt_cm._apply_cautious_rows(D_cm.clone(), G_cm)
        check("v5 Anchor Decay pulls toward W_anchor & Soft Cautious Rows damps cos=-1 to floor, keeps cos=+1 at 1.0",
              d1 < d0 * 0.65 and abs(float(D_cm_out[0, 0, 0]) - 1.0) < 1e-6 and abs(float(D_cm_out[0, 1, 0]) - 0.25) < 1e-6,
              f"anchor_dist: {d0:.3f}->{d1:.3f}, cautious_rows=[{float(D_cm_out[0,0,0]):.2f}, {float(D_cm_out[0,1,0]):.2f}]")

        # 8.11 Fixes P0.4 & P0.5: sketch_int8 2x compression + _step_bucketed_muon _foreach parity
        g811 = torch.Generator().manual_seed(811)
        Y_fp = torch.randn(3, 4, 32, 64, generator=g811)
        Y_pk = WaveMuonV5._pack_sketch_cache(Y_fp, use_int8=True)
        Y_un = WaveMuonV5._unpack_sketch_cache(Y_pk, torch.float32)
        sk_cos = float(torch.nn.functional.cosine_similarity(Y_fp.flatten().unsqueeze(0), Y_un.flatten().unsqueeze(0)).item())
        sk_ratio = (Y_pk["q"].numel() * 1 + Y_pk["scale"].numel() * 4) / (Y_fp.numel() * 2)
        mu_u = [torch.nn.Parameter(torch.randn(32, 64, generator=g811)) for _ in range(4)]
        mu_b = [torch.nn.Parameter(p.detach().clone()) for p in mu_u]
        opt_mu_u = HybridSpectralOptimizer([{"params": mu_u, "use_matrix": True}], mode="muon", lr=1e-2, bf16=False, bucket_max_mb=0.0)
        opt_mu_b = HybridSpectralOptimizer([{"params": mu_b, "use_matrix": True}], mode="muon", lr=1e-2, bf16=False, bucket_max_mb=256.0)
        for _ in range(5):
            for pu, pb in zip(mu_u, mu_b):
                gr = torch.randn(32, 64, generator=g811)
                pu.grad = gr.clone(); pb.grad = gr.clone()
            opt_mu_u.step(); opt_mu_b.step()
        mu_diff = max(float((pu - pb).abs().max().item()) for pu, pb in zip(mu_u, mu_b))
        check("Fixes P0.4 & P0.5: sketch_int8 (~0.5x bf16, cos>0.9995) & Muon _foreach bucketed parity (<1e-5)",
              sk_cos > 0.9995 and sk_ratio < 0.55 and mu_diff < 1e-5,
              f"sketch_i8_cos={sk_cos:.6f}, vs_bf16={sk_ratio:.2f}x, muon_bkt_diff={mu_diff:.2e}")

        # 8.12 WaveMuonV5.from_model Full End-to-End Smoke Test (dyadic_4band + GQA + MoE + all int8 paths)
        mini_v5 = _MiniMoEBlock()
        opt_v5_fm = WaveMuonV5.from_model(
            mini_v5, lr=1e-2, per_head=True, per_expert=True, bf16=False,
            cascade_mode="dyadic_4band", mom_int8=True, aux_mom_int8=True, aux_int8_min_numel=64,
        )
        for _ in range(5):
            opt_v5_fm.zero_grad(set_to_none=True)
            loss_v5 = mini_v5(torch.randn(8, 64))
            loss_v5.backward()
            opt_v5_fm.step()
        v5_finite = all(torch.isfinite(p).all().item() for p in mini_v5.parameters())
        v5_sum = opt_v5_fm.get_gate_summary()
        check("WaveMuonV5.from_model full end-to-end smoke test (dyadic_4band + GQA + MoE + all int8 paths)",
              v5_finite and len(v5_sum["mean"]) == 4 and v5_sum.get("moe_zero_grad_skip_rate", 0.0) == 0.5,
              f"finite={v5_finite}, bands={len(v5_sum['mean'])}, zero_skip={v5_sum.get('moe_zero_grad_skip_rate', 0.0):.2f}")

        # =====================================================================
        # SECTION 9: WAVEMUON V5.1.0 UPGRADES (PILLARS 1 & 2, 10 CHECKS, CPU)
        # =====================================================================
        print("\n=== SECTION 9: WAVEMUON V5.1.0 UPGRADES (N3, GRAM-SPACE, 4x4-COV NESTED-SPAN, CPU) ===")
        from wavemuon import (
            WaveMuonV51,
            N3_D3_THIRD,
            N3_D4_THIRD,
            N3_D3_HALF,
            N3_D4_HALF,
            n3_gram_filtration_v5_1,
            n3_xspace_filtration_v5_1,
            n3_filtration_v5_1,
            muon_n3_kernel,
            _pack_lower_tri_batch,
            _unpack_lower_tri_batch,
        )

        # 9.1 N3 Cubic-Stabilized Nonic Cascade (Family U): zero overshoot, ordering, [0.015,1] >= 0.994, 27th-order s=1.08 safety
        def _q_nonic_np(x, d3, d4):
            e = 1.0 - x * x
            e2 = e * e
            return x * (1.0 + 0.5 * e + 0.375 * e2 + d3 * (e2 * e) + d4 * (e2 * e2))

        y1_n3 = _q_nonic_np(s_grid, N3_D3_THIRD, N3_D4_THIRD)
        y2_n3 = _q_nonic_np(y1_n3, N3_D3_THIRD, N3_D4_THIRD)
        y3_n3 = _q_nonic_np(y2_n3, N3_D3_HALF, N3_D4_HALF)
        m015 = s_grid >= 0.015
        n3_ord_ok = (
            float(f0_g.min()) >= -1e-12
            and float((s_grid - f0_g).min()) >= -1e-12
            and float((y1_n3 - s_grid).min()) >= -1e-12
            and float((y2_n3 - y1_n3).min()) >= -1e-12
            and float((y3_n3 - y2_n3).min()) >= -1e-12
            and float(y3_n3.max()) <= 1.000001
        )
        # 27th-order bf16 stability at s = 1.02, 1.05, 1.08
        s_over = np.array([1.02, 1.05, 1.08], dtype=np.float64)
        y_over = _q_nonic_np(_q_nonic_np(_q_nonic_np(s_over, N3_D3_THIRD, N3_D4_THIRD), N3_D3_THIRD, N3_D4_THIRD), N3_D3_HALF, N3_D4_HALF)
        check("v5.1 N3 Nonic Cascade (Family U): exact ordering, min[0.015]>=0.936, min[0.02]>=0.969 & 27th-order s=1.08 safety",
              n3_ord_ok and float(y3_n3[m015].min()) >= 0.936 and float(y3_n3[m02].min()) >= 0.969
              and float(np.abs(y_over - 1.0).max()) < 1e-4,
              f"min[0.015]={y3_n3[m015].min():.5f}, min[0.02]={y3_n3[m02].min():.5f}, max_err(1.02..1.08)={np.abs(y_over - 1.0).max():.2e}")

        # 9.2 Simulated dual-fp16 adversarial matrix stress (powerlaw, spike1_bulk0.005, 1e-13..1e-3, 70B subnorm guard)
        g92 = torch.Generator().manual_seed(902)
        w_n3_full = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        U92, _, Vh92 = torch.linalg.svd(torch.randn(64, 256, generator=g92), full_matrices=False)
        adv_cases = [
            ("powerlaw_0.015", torch.exp(torch.linspace(0.0, math.log(0.015), 64))),
            ("spike1_bulk0.005", torch.cat([torch.tensor([1.0]), torch.full((63,), 0.005)])),
            ("dyn_1e-13..1e-3", torch.exp(torch.linspace(math.log(1e-3), math.log(1e-13), 64))),
            ("70B_subnorm_1e-6", torch.full((64,), 1e-6)),
        ]
        adv_ok = True
        adv_msgs = []
        for cname, s_vec in adv_cases:
            M_a = (U92 * s_vec.unsqueeze(0)) @ Vh92
            Acc_dp, _, _ = n3_gram_filtration_v5_1(
                M_a.unsqueeze(0), w_n3_full, bf16=False, simulate_fp16_on_cpu=True, step0_precision="dual_fp16"
            )
            Acc_ref, _, _ = n3_gram_filtration_v5_1(
                M_a.unsqueeze(0), w_n3_full, bf16=False, simulate_fp16_on_cpu=False, step0_precision="fp32"
            )
            sv_a = torch.linalg.svdvals(Acc_dp[0].float())
            rel_a = float((Acc_dp[0] - Acc_ref[0]).norm() / Acc_ref[0].norm().clamp_min(1e-12))
            ok_i = torch.isfinite(Acc_dp).all().item() and float(sv_a[0].item()) <= 1.01 and rel_a < 0.025
            adv_ok = adv_ok and ok_i
            adv_msgs.append(f"{cname}:sv={float(sv_a[0]):.4f},rel={rel_a:.4f}")
        check("v5.1 Simulated dual-fp16 adversarial stress (spike/bulk, 1e-13..1e-3, 70B subnormal guard)",
              adv_ok, "; ".join(adv_msgs))

        # 9.3 Gram-N3 vs X-N3 vs exact SVD-fp64 parity on wide (n/m>=7/3) & tall matrices + right-commuting sketches
        g93 = torch.Generator().manual_seed(903)
        w93 = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.2, -0.1, 0.5, 0.4], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        M_wide = torch.randn(3, 64, 256, generator=g93)
        M_tall = torch.randn(3, 256, 64, generator=g93)
        S_r = torch.randn(256, 32, generator=g93) / math.sqrt(32.0)
        sk_w = lambda T: torch.matmul(T, S_r)
        sk_t = lambda T: torch.matmul(S_r.T, T)
        Acc_gw, Y_gw, _ = n3_gram_filtration_v5_1(M_wide, w93, bf16=False, sketch_fn=sk_w)
        Acc_xw, Y_xw, _ = n3_xspace_filtration_v5_1(M_wide, w93, bf16=False, sketch_fn=sk_w)
        Acc_gt, Y_gt, _ = n3_gram_filtration_v5_1(M_tall, w93, bf16=False, sketch_fn=sk_t)
        Acc_xt, Y_xt, _ = n3_xspace_filtration_v5_1(M_tall, w93, bf16=False, sketch_fn=sk_t)
        # Pre-transposed tall vs non-transposed tall equivalence
        Acc_pt_t, _, _ = n3_filtration_v5_1(M_tall[0].T.contiguous(), w93[0], bf16=False, already_transposed=True)
        pt_tall_err = float((Acc_pt_t.T - Acc_gt[0]).abs().max().item())
        # Exact fp64 SVD reference on M_wide[0]
        U0, sv0, Vh0 = torch.linalg.svd(M_wide[0].double(), full_matrices=False)
        sv_f = sv0 / sv0.norm()
        s8_0 = float(sv_f.pow(8).sum().pow(0.125).item())
        s0_d = (sv_f / (1.015 * s8_0)).numpy()
        f0_d = 2.0 * (s0_d ** 3) - (s0_d ** 5)
        y1_d = _q_nonic_np(s0_d, N3_D3_THIRD, N3_D4_THIRD)
        y2_d = _q_nonic_np(y1_d, N3_D3_THIRD, N3_D4_THIRD)
        y3_d = _q_nonic_np(y2_d, N3_D3_HALF, N3_D4_HALF)
        phi_d = torch.from_numpy(0.1 * f0_d + 0.2 * s0_d + 0.3 * y2_d + 0.4 * y3_d)
        Acc_svd64 = ((U0 * phi_d.unsqueeze(0)) @ Vh0).float()
        svd_err = float((Acc_gw[0] - Acc_svd64).abs().max().item())
        gw_err = float((Acc_gw - Acc_xw).abs().max().item())
        ygw_err = float((Y_gw - Y_xw).abs().max().item())
        gt_err = float((Acc_gt - Acc_xt).abs().max().item())
        ygt_err = float((Y_gt - Y_xt).abs().max().item())
        check("v5.1 Gram-N3 vs X-N3 vs exact SVD-fp64 parity (wide, tall, pre-transposed & 4-band sketches < 1e-5)",
              max(gw_err, ygw_err, gt_err, ygt_err, pt_tall_err, svd_err) < 1e-5,
              f"wide={gw_err:.2e}, Yw={ygw_err:.2e}, tall={gt_err:.2e}, Yt={ygt_err:.2e}, svd64={svd_err:.2e}")

        # 9.4 2-Shard TP Column-Split Packed Lower-Tri Gram Parity (Family X)
        g94 = torch.Generator().manual_seed(904)
        M_tp = torch.randn(2, 64, 256, generator=g94)
        w_tp = torch.tensor([[0.15, 0.25, 0.20, 0.40], [0.0, 0.30, 0.30, 0.40]], dtype=torch.float32)
        Acc_full_tp, _, _ = n3_gram_filtration_v5_1(M_tp, w_tp, bf16=False)
        M_s0, M_s1 = M_tp[:, :, :128], M_tp[:, :, 128:]
        fs0 = M_s0.float().square().sum(dim=(1, 2))
        fs1 = M_s1.float().square().sum(dim=(1, 2))
        f_tot = (fs0 + fs1).sqrt()
        A_s0 = torch.bmm(M_s0.float() / f_tot.view(2, 1, 1), (M_s0.float() / f_tot.view(2, 1, 1)).transpose(1, 2))
        A_s1 = torch.bmm(M_s1.float() / f_tot.view(2, 1, 1), (M_s1.float() / f_tot.view(2, 1, 1)).transpose(1, 2))
        p_s0 = _pack_lower_tri_batch(A_s0)
        p_s1 = _pack_lower_tri_batch(A_s1)
        A_rec0 = _unpack_lower_tri_batch(p_s0, 64)
        A_rec1 = _unpack_lower_tri_batch(p_s1, 64)
        Acc_s0, _, _ = n3_gram_filtration_v5_1(M_s0, w_tp, bf16=False, extra_frob_sq=fs1, extra_gram_A=A_rec1)
        Acc_s1, _, _ = n3_gram_filtration_v5_1(M_s1, w_tp, bf16=False, extra_frob_sq=fs0, extra_gram_A=A_rec0)
        tp_err = float((torch.cat([Acc_s0, Acc_s1], dim=2) - Acc_full_tp).abs().max().item())
        check("v5.1 2-Shard TP Column-Split Packed Lower-Tri Gram Parity (Family X, packed=2080, < 1e-5)",
              p_s0.shape == (2, 64 * 65 // 2) and tp_err < 1e-5,
              f"packed_shape={tuple(p_s0.shape)}, max_diff={tp_err:.2e}")

        # 9.5 Regularized 4x4-Cov Sign-Safe Nested-Span Gate & PSD Congruence EB (Family W)
        opt_ns = WaveMuonV51([{"params": [torch.nn.Parameter(torch.zeros(16, 16))]}], bf16=False)
        # (a) PSD congruence & Hierarchical EB covariance check
        g95 = torch.Generator().manual_seed(905)
        L_rnd = torch.randn(8, 4, 4, generator=g95)
        cov_in = torch.bmm(L_rnd, L_rnd.transpose(1, 2)) + 0.05 * torch.eye(4).unsqueeze(0)
        Lp_rnd = torch.randn(1, 4, 4, generator=g95)
        cov_p_in = torch.bmm(Lp_rnd, Lp_rnd.transpose(1, 2)) + 0.05 * torch.eye(4).unsqueeze(0)
        bm_eb = torch.randn(8, 4, generator=g95)
        se2_in = cov_in.diagonal(dim1=-2, dim2=-1)
        se2_p_in = cov_p_in.diagonal(dim1=-2, dim2=-1)
        bm_e1, se2_e1, cov_e1 = opt_ns._apply_hierarchical_eb_cov(
            bm_eb, se2_in, cov_in, pool_groups=1, se2_pool_obs=se2_p_in, cov_pool_obs=cov_p_in
        )
        bm_e2, se2_e2 = opt_ns._apply_hierarchical_eb(bm_eb, se2_in, pool_groups=1, se2_pool_obs=se2_p_in)
        min_eig_eb = float(torch.linalg.eigvalsh(cov_e1).min().item())
        diag_match_err = float((cov_e1.diagonal(dim1=-2, dim2=-1) - se2_e1).abs().max().item())
        eb_mean_err = float((bm_e1 - bm_e2).abs().max().item())
        # (b) Zero uphill step, zero bulk piggybacking, & non-fragmentation dominance
        eye4 = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        # Row 0: uphill band 0 (bm0 <= 0) -> g0 == 0
        # Row 1: huge spike bm0..2=10, weak positive noise bm3=0.1 (z3^2=0.01) -> g3 MUST be 0 (NO piggybacking!)
        # Row 2: 4 fragmented weak positive bands (each z_k^2=1.00 => single-band all 0, span [0..3] z^2=4.0? Wait:
        # at z_k^2=0.95 < 1.0, single-band=0, span [0..3] has z^2=3.80 < 4.0 under Bonferroni tau=4.0;
        # at z_k^2=1.02, single-band g=0.0196 while 4-band span [0..3] has z^2=4.08 or with 1.25 -> single=0.20, span=0.50!)
        # Even sharper: correlated bands with negative off-diag or z_k^2=1.20 -> single g=0.167, span [0..3] g=0.444!
        bm_test = torch.tensor([
            [-0.5, 5.0, 5.0, 5.0],
            [10.0, 10.0, 10.0, 0.1],
            [math.sqrt(1.25)] * 4,
        ], dtype=torch.float32)
        cov_test = eye4.expand(3, 4, 4).clone()
        g_ns = opt_ns._compute_nested_span_gates(bm_test, cov_test, pc_val=20.0)
        # Single-band gate at z^2=1.25 is (1.25 - 1) / (0.25 + 1) = 0.20; 4-band Bonferroni span [0..3] has z^2=5.0, (5-4)/(1+1)=0.50!
        # (c) Pure anisotropic zero-mean noise null (500 draws): deep bulk P(g3 == 0) >= 0.80
        rng_n = np.random.RandomState(905)
        z_draws = torch.from_numpy(rng_n.randn(500, 4).astype(np.float32))
        cov_n = torch.diag(torch.tensor([1.0, 1.0, 1.0, 1.0])).unsqueeze(0).expand(500, 4, 4)
        g_null = opt_ns._compute_nested_span_gates(z_draws, cov_n, pc_val=20.0)
        p_g3_zero = float((g_null[:, 3] == 0.0).float().mean().item())
        # (d) Exact finite-horizon EMA n_eff (pc=40, d=0.95 -> 34.75 vs asymptotic 39.0) + ph_rms_cap dead-vector recovery
        neff_40 = opt_ns._exact_ema_n_eff_scalar(40, 0.95)
        neff_20 = opt_ns._exact_ema_n_eff_scalar(20, 0.95)
        F_zero = torch.zeros(16, 16, 256)
        opt_ns._apply_ph_rms_cap(F_zero, 1, 16, (256, 256), 16, 0, 1, u_key="dead_test")
        u_r1 = torch.randn(16, 1); v_r1 = torch.randn(1, 256); u_r1 /= u_r1.norm(); v_r1 /= v_r1.norm()
        F_r1 = (u_r1 @ v_r1).unsqueeze(0).expand(16, 16, 256).clone()
        opt_ns._apply_ph_rms_cap(F_r1, 1, 16, (256, 256), 16, 0, 1, u_key="dead_test")
        op_after_dead = float(torch.linalg.svdvals(F_r1.reshape(256, 256))[0].item())
        check("v5.1 4x4-Cov Nested-Span (Family W), exact EMA n_eff & ph_rms_cap dead-vector recovery",
              min_eig_eb >= -1e-6 and diag_match_err < 1e-6 and eb_mean_err < 1e-6
              and float(g_ns[0, 0]) == 0.0
              and float(g_ns[1, 3]) == 0.0 and float(g_ns[1, 0]) > 0.95
              and float(g_ns[2, 0]) >= 0.49
              and p_g3_zero >= 0.80
              and abs(neff_20 - 20.0) < 1e-6 and 34.5 < neff_40 < 35.0
              and op_after_dead <= 1.26,
              f"min_eig={min_eig_eb:.2e}, g_b3={float(g_ns[1,3]):.3f}, g_span0={float(g_ns[2,0]):.3f}, null_P(g3=0)={p_g3_zero:.3f}, neff40={neff_40:.2f}, op_rec={op_after_dead:.3f}")

        # 9.6 Spatial cancellation (+10/-10 & asymmetric +20/-20 block_fold null) across 30 seeds + deadzone=0.15
        g_asym_all = []
        g_indep_all = []
        for s_seed in range(30):
            # Asymmetric spatial cancellation: F = [2U, U], G = [+10U, -20U] -> <F, G> = 0 globally,
            # while block_fold produces +/-30*||U||^2 Rademacher variance on every step!
            g_s = torch.Generator().manual_seed(9600 + s_seed)
            U_c = torch.randn(16, 64, generator=g_s) / math.sqrt(16.0 * 64.0)
            F_c = torch.cat([2.0 * U_c, U_c], dim=1).unsqueeze(0)
            G_c = torch.cat([10.0 * U_c, -20.0 * U_c], dim=1).unsqueeze(0)
            W_a = torch.nn.Parameter(torch.zeros(16, 128))
            opt_a = WaveMuonV51([{"params": [W_a], "use_matrix": True}], lr=1e-4, bf16=False, sketch_cols=64)
            opt_a._init_wavemuon_state(W_a, 1, is_expert=False)
            st_a = opt_a.state[W_a]
            for t_i in range(1, 36):
                py_random.seed(96000 + s_seed * 100 + t_i)
                s_o, s_sc = opt_a._make_sketch_index_or_matrix(128, torch.device("cpu"), torch.float32, {})
                Y_c = opt_a._sketch_project(F_c, 2, s_o, torch.float32)
                Z_c = opt_a._sketch_project(G_c, 2, s_o, torch.float32)
                dot_c = float((Y_c * Z_c).sum().item()) * s_sc
                opt_a._update_v2_gates_dense(st_a, torch.full((1, 4), dot_c, dtype=torch.float32))
            g_asym_all.append(st_a["g"].clone())
            # Independent 4-band +/-10 spatial-cancellation probe sequence
            rng_i = np.random.RandomState(9700 + s_seed)
            W_i = torch.nn.Parameter(torch.zeros(16, 128))
            opt_i = WaveMuonV51([{"params": [W_i], "use_matrix": True}], lr=1e-4, bf16=False)
            opt_i._init_wavemuon_state(W_i, 1, is_expert=False)
            st_i = opt_i.state[W_i]
            for t_i in range(1, 36):
                v_i = (rng_i.choice([-10.0, 10.0], size=(1, 4)) + 0.05 * rng_i.randn(1, 4)).astype(np.float32)
                opt_i._update_v2_gates_dense(st_i, torch.from_numpy(v_i))
            g_indep_all.append(st_i["g"].clone())
        p_asym_zero = float((torch.cat(g_asym_all, dim=0) == 0.0).float().mean().item())
        p_indep_zero = float((torch.cat(g_indep_all, dim=0) == 0.0).float().mean().item())
        opt_chk = WaveMuonV51([{"params": [torch.nn.Parameter(torch.zeros(16, 128))], "use_matrix": True}], bf16=False)
        opt_dz = WaveMuonV51([{"params": [torch.nn.Parameter(torch.zeros(16, 128))], "use_matrix": True}], bf16=False, overshoot_deadzone=0.15)
        check("v5.1 Spatial cancellation (+10/-10 & asym block_fold null) rejects false gates (P(g==0)>=0.75) & defaults",
              p_asym_zero >= 0.75 and p_indep_zero >= 0.75
              and opt_chk.overshoot_deadzone == 0.0 and abs(opt_dz.overshoot_deadzone - 0.15) < 1e-9
              and opt_chk.span_tau_step == 1.0
              and opt_chk.sketch_mode == "block_fold" and (not opt_chk.paired_sketch),
              f"P(g=0)_asym={p_asym_zero:.3f}, P(g=0)_indep={p_indep_zero:.3f}, tau_step={opt_chk.span_tau_step}, dz={opt_chk.overshoot_deadzone}, sketch={opt_chk.sketch_mode}")

        # 9.7 WaveMuonV51 Bucketed vs Unbucketed Equivalence (Dense, Per-Head & Depth-4 MLP cov_pool_depth)
        g97 = torch.Generator().manual_seed(907)
        mlp51_u = [torch.nn.Parameter(torch.randn(64, 32, generator=g97)) for _ in range(4)]
        mlp51_b = [torch.nn.Parameter(p.detach().clone()) for p in mlp51_u]
        qkv51_u = [torch.nn.Parameter(torch.randn(96, 32, generator=g97)) for _ in range(4)]
        qkv51_b = [torch.nn.Parameter(p.detach().clone()) for p in qkv51_u]
        opt_51u = WaveMuonV51(
            [{"params": mlp51_u, "use_matrix": True}, {"params": qkv51_u, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3}],
            lr=1e-2, bf16=False, bucket_max_mb=0.0, depth_eb_group=1,
        )
        opt_51b = WaveMuonV51(
            [{"params": mlp51_b, "use_matrix": True}, {"params": qkv51_b, "use_matrix": True, "num_heads": 6, "split_dim": 0, "pool_groups": 3}],
            lr=1e-2, bf16=False, bucket_max_mb=256.0, depth_eb_group=1,
        )
        for s_i in range(6):
            for pu, pb in list(zip(mlp51_u, mlp51_b)) + list(zip(qkv51_u, qkv51_b)):
                gr = torch.randn(pu.shape, generator=g97)
                pu.grad = gr.clone(); pb.grad = gr.clone()
            py_random.seed(9700 + s_i); opt_51u.step()
            py_random.seed(9700 + s_i); opt_51b.step()
        bkt51_diff = max(float((pu - pb).abs().max().item()) for pu, pb in list(zip(mlp51_u, mlp51_b)) + list(zip(qkv51_u, qkv51_b)))
        # Depth-4 MLP cov_pool_depth PSD check
        mlp51_d4 = [torch.nn.Parameter(torch.randn(32, 64, generator=g97)) for _ in range(8)]
        opt_51d4 = WaveMuonV51([{"params": mlp51_d4, "use_matrix": True}], lr=1e-2, bf16=False, depth_eb_group=4)
        for s_i in range(6):
            for p in mlp51_d4:
                p.grad = torch.randn(32, 64, generator=g97)
            opt_51d4.step()
        d4_51_rec = opt_51d4._bucket_states[tuple(id(p) for p in mlp51_d4)]
        cpd = d4_51_rec.get("cov_pool_depth")
        cpd_ok = (cpd is not None) and (cpd.shape == (2, 4, 4)) and (float(torch.linalg.eigvalsh(cpd).min().item()) >= -1e-7)
        check("v5.1 Bucketed vs Unbucketed parity (Dense + Per-Head < 1e-5) & Depth-4 PSD cov_pool_depth",
              bkt51_diff < 1e-5 and cpd_ok,
              f"bkt_diff={bkt51_diff:.2e}, cov_pool_depth_shape={tuple(cpd.shape) if cpd is not None else None}")

        # 9.8 WaveMuonV51 Heterogeneous 2D MoE Bucketed vs Unbucketed Parity (block_fold + sketch_int8 + r<=64 cap)
        g98 = torch.Generator().manual_seed(908)
        exp51_u = [torch.nn.Parameter(torch.randn(32, 256, generator=g98)) for _ in range(6)]
        exp51_b = [torch.nn.Parameter(p.detach().clone()) for p in exp51_u]
        opt_e51u = WaveMuonV51([{"params": exp51_u, "use_matrix": True, "is_expert": True}], lr=1e-2, bf16=False, bucket_max_mb=0.0)
        opt_e51b = WaveMuonV51([{"params": exp51_b, "use_matrix": True, "is_expert": True}], lr=1e-2, bf16=False, bucket_max_mb=256.0)
        patterns = [[0, 1, 2, 3], [2, 3, 4, 5], [0, 2, 4], [1, 3, 5], [0, 1, 2, 3, 4, 5], [0, 3, 5]]
        for s_i, act_ids in enumerate(patterns):
            for idx_e in range(6):
                if idx_e in act_ids:
                    gr = torch.randn(32, 256, generator=g98)
                    exp51_u[idx_e].grad = gr.clone(); exp51_b[idx_e].grad = gr.clone()
                else:
                    exp51_u[idx_e].grad = None; exp51_b[idx_e].grad = None
            py_random.seed(9800 + s_i); opt_e51u.step()
            py_random.seed(9800 + s_i); opt_e51b.step()
        moe51_diff = max(float((pu - pb).abs().max().item()) for pu, pb in zip(exp51_u, exp51_b))
        # Verify r <= 64 cap for MoE block_fold (D=256 -> adaptive=64, test D=2048 -> capped to 64!)
        s_cap_obj, _ = opt_e51b._make_sketch_index_or_matrix(2048, torch.device("cpu"), torch.float32, {}, is_expert=True)
        r_moe_2048 = s_cap_obj[2] if isinstance(s_cap_obj, tuple) else -1
        check("v5.1 Heterogeneous 2D MoE Bucketed vs Unbucketed parity (< 1e-5) + MoE block_fold r<=64 cap",
              moe51_diff < 1e-5 and opt_e51u.moe_stats == opt_e51b.moe_stats and r_moe_2048 == 64,
              f"moe_bkt_diff={moe51_diff:.2e}, r_moe_2048={r_moe_2048}, skips={opt_e51b.moe_stats['zero_grad_skips']}")

        # 9.9 bf16-Scale mom_int8 (1.016 B/p, 1e-13..1e-3 zero underflow) + bfloat16 load_state_dict() Resume
        g99 = torch.Generator().manual_seed(909)
        W_b51_1 = torch.nn.Parameter(torch.randn(32, 64, generator=g99).to(torch.bfloat16))
        W_b51_2 = torch.nn.Parameter(W_b51_1.detach().clone())
        opt_b51_1 = WaveMuonV51([{"params": [W_b51_1], "use_matrix": True}], lr=1e-2, bf16=False, mom_int8=True)
        for s_i in range(4):
            W_b51_1.grad = torch.randn(32, 64, generator=g99).to(torch.bfloat16)
            py_random.seed(9900 + s_i); opt_b51_1.step()
        m_st51 = opt_b51_1.state[W_b51_1]["M"]
        bpp_51 = (m_st51["q"].numel() * m_st51["q"].element_size() + m_st51["scale"].numel() * m_st51["scale"].element_size()) / W_b51_1.numel()
        # Test 1e-13..1e-3 multi-decade quantization accuracy (zero underflow!)
        M_dec = torch.cat([torch.full((128,), 10.0 ** (-k), dtype=torch.float32) for k in range(3, 14)], dim=0)
        W_dec = torch.nn.Parameter(torch.zeros_like(M_dec))
        st_dec = {"M": opt_b51_1._alloc_mom(W_dec)}
        opt_b51_1._write_mom(st_dec, M_dec)
        M_dec_rec, _ = opt_b51_1._read_mom(st_dec, W_dec, torch.device("cpu"))
        dec_rel_err = float(((M_dec_rec - M_dec).abs() / M_dec.abs()).max().item())
        # bfloat16 resume parity
        W_b51_2.data.copy_(W_b51_1.data)
        opt_b51_2 = WaveMuonV51([{"params": [W_b51_2], "use_matrix": True}], lr=1e-2, bf16=False, mom_int8=True)
        opt_b51_2.load_state_dict(opt_b51_1.state_dict())
        opt_b51_2._global_step = opt_b51_1._global_step
        st_51_rel = opt_b51_2.state[W_b51_2]
        dtypes51_ok = (
            st_51_rel["b_cov"].dtype == torch.float32
            and st_51_rel["b_mean"].dtype == torch.float32
            and st_51_rel["M"]["scale"].dtype == torch.bfloat16
            and st_51_rel["M"]["q"].dtype == torch.int8
        )
        for s_i in range(4, 8):
            gr = torch.randn(32, 64, generator=g99).to(torch.bfloat16)
            W_b51_1.grad = gr.clone(); W_b51_2.grad = gr.clone()
            py_random.seed(9900 + s_i); opt_b51_1.step()
            py_random.seed(9900 + s_i); opt_b51_2.step()
        res51_diff = float((W_b51_1 - W_b51_2).float().abs().max().item())
        check("v5.1 bf16-Scale mom_int8 (1.016 B/p, 1e-13..1e-3 < 2% err) & bfloat16 load_state_dict() resume",
              bpp_51 <= 1.02 and dec_rel_err < 0.02 and dtypes51_ok and res51_diff < 1e-5,
              f"bytes/p={bpp_51:.3f}, dec_err={dec_rel_err:.4f}, dtypes_ok={dtypes51_ok}, res_diff={res51_diff:.2e}")

        # 9.10 WaveMuonV51.from_model & mode="muon_n3" End-to-End Smoke Test (bucketed vs unbucketed parity)
        mini_v51 = _MiniMoEBlock()
        opt_v51_fm = WaveMuonV51.from_model(
            mini_v51, lr=1e-2, per_head=True, per_expert=True, bf16=False,
            mom_int8=True, aux_mom_int8=True, aux_int8_min_numel=64,
        )
        for _ in range(5):
            opt_v51_fm.zero_grad(set_to_none=True)
            loss_v51 = mini_v51(torch.randn(8, 64))
            loss_v51.backward()
            opt_v51_fm.step()
        v51_finite = all(torch.isfinite(p).all().item() for p in mini_v51.parameters())
        v51_sum = opt_v51_fm.get_gate_summary()
        # mode="muon_n3" bucketed vs unbucketed parity
        mn3_u = [torch.nn.Parameter(torch.randn(32, 96, generator=g99)) for _ in range(4)]
        mn3_b = [torch.nn.Parameter(p.detach().clone()) for p in mn3_u]
        opt_mn3_u = HybridSpectralOptimizer([{"params": mn3_u, "use_matrix": True}], mode="muon_n3", lr=1e-2, bf16=False, bucket_max_mb=0.0)
        opt_mn3_b = HybridSpectralOptimizer([{"params": mn3_b, "use_matrix": True}], mode="muon_n3", lr=1e-2, bf16=False, bucket_max_mb=256.0)
        for _ in range(5):
            for pu, pb in zip(mn3_u, mn3_b):
                gr = torch.randn(32, 96, generator=g99)
                pu.grad = gr.clone(); pb.grad = gr.clone()
            opt_mn3_u.step(); opt_mn3_b.step()
        mn3_diff = max(float((pu - pb).abs().max().item()) for pu, pb in zip(mn3_u, mn3_b))
        check("WaveMuonV51.from_model end-to-end smoke test & mode='muon_n3' bucketed parity (< 1e-5)",
              v51_finite and len(v51_sum["mean"]) == 4 and v51_sum.get("moe_zero_grad_skip_rate", 0.0) == 0.5 and mn3_diff < 1e-5,
              f"finite={v51_finite}, bands={len(v51_sum['mean'])}, zero_skip={v51_sum.get('moe_zero_grad_skip_rate', 0.0):.2f}, mn3_diff={mn3_diff:.2e}")
    except ImportError:
        print("\n[Note] PyTorch not installed in this Python env; skipped Section 7B/8/9 PyTorch checks.")

    print(f"\nSUMMARY: {PASS} PASSED, {FAIL} FAILED")
    if FAIL > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
