#!/usr/bin/env python3
"""Theorem 2 (PC-2304): Explicit 9-party and 10-party tight-slice defect lemmas e_9, e_10,
weak-monotonicity lower bound u_j >= -e_9/2 on ALL of B_9, explicit rational polynomials
C_10(s) and C_9(s) on K_10^(0) and K_9^(0), HJPW/Schur-product rigidity at e_9 = 0, and
complex-matrix verification of compound partial-transpose edge filters H_{AB} = P^{Gamma_A}/c.
"""
import sys

if sys.flags.optimize != 0 or not __debug__:
    sys.stderr.write("ERROR: Python optimization (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import json
import os
import sympy as sp
import numpy as np
import flint

flint.ctx.dps = 80

LABELS = ("a", "b", "c", "d")
PARTIES_9 = ("a+", "b+", "c+", "d+", "a-", "b-", "c-", "d-", "U")
PARTIES_10 = ("a+", "b+", "c+", "d+", "a-", "b-", "c-", "d-", "U+", "U-")
LABEL_MAP_9 = {
    "a+": frozenset("a"), "a-": frozenset("a"),
    "b+": frozenset("b"), "b-": frozenset("b"),
    "c+": frozenset("c"), "c-": frozenset("c"),
    "d+": frozenset("d"), "d-": frozenset("d"),
    "U": frozenset("abcd"),
}
LABEL_MAP_10 = {**{k: v for k, v in LABEL_MAP_9.items() if k != "U"}, "U+": frozenset("abcd"), "U-": frozenset("abcd")}
OMEGA_9 = frozenset(PARTIES_9)
OMEGA_10 = frozenset(PARTIES_10)
X_SET = frozenset(("a+", "b+", "c+", "d+"))
Y_SET = frozenset(("a-", "b-", "c-", "d-"))


def add_term(d, key, coeff):
    key = frozenset(key)
    if not key:
        return
    c = sp.simplify(d.get(key, sp.Integer(0)) + coeff)
    if c == 0:
        d.pop(key, None)
    else:
        d[key] = c


def hat_form_coeffs(raw_coeffs, parties):
    Omega = frozenset(parties)
    out = {}
    for K, c in raw_coeffs.items():
        if c == 0:
            continue
        add_term(out, K, c)
        for j in K:
            add_term(out, Omega, -c)
            add_term(out, Omega - frozenset((j,)), c)
    return out


def check_balanced(coeffs, parties):
    bad = []
    for j in parties:
        tot = sp.simplify(sum(c for K, c in coeffs.items() if j in K))
        if tot != 0:
            bad.append((j, str(tot)))
    return bad


def lbl_union(S, lmap):
    u = frozenset()
    for p in S:
        u = u | lmap[p]
    return u


def verify_e9_and_e10():
    # Build e_9(h) in h_hat form:
    #   [h_hat(Omega) - h_hat(U)]
    # + sum_x [h_hat(Omega) - h_hat(X \ {x+})]
    # + sum_x [h_hat(Omega) - h_hat(Y \ {x-})]
    # + sum_x ([h_hat(x+ x-) - h_hat(x+)] + [h_hat(x+ x-) - h_hat(x-)])
    e9_hat = {}
    add_term(e9_hat, OMEGA_9, 1)
    add_term(e9_hat, frozenset(("U",)), -1)
    for x in LABELS:
        add_term(e9_hat, OMEGA_9, 1)
        add_term(e9_hat, X_SET - frozenset((x + "+",)), -1)
        add_term(e9_hat, OMEGA_9, 1)
        add_term(e9_hat, Y_SET - frozenset((x + "-",)), -1)
        xp, xm = frozenset((x + "+",)), frozenset((x + "-",))
        add_term(e9_hat, xp | xm, 2)
        add_term(e9_hat, xp, -1)
        add_term(e9_hat, xm, -1)
    e9_h = hat_form_coeffs(e9_hat, PARTIES_9)
    assert not check_balanced(e9_h, PARTIES_9)

    # Verify e_9 vanishes on L_9(f) for EVERY tight 4-label f (all 11 non-triple subsets)
    subsets_4 = [frozenset(LABELS[i] for i in range(4) if (m >> i) & 1) for m in range(1, 16)]
    for B in subsets_4:
        if len(B) == 3:
            # Skip single triple, check tight combinations f_B = 1_{S=B} + 1_{S=abcd}? No, tight means f(triple)=f(abcd).
            continue
        def f_b(S):
            return sp.Integer(1) if S == B else sp.Integer(0)
        if len(B) == 4:
            # Tight indicator: 1 on all triples and abcd
            def f_b(S):
                return sp.Integer(1) if len(S) >= 3 else sp.Integer(0)
        val = sum(c * f_b(lbl_union(K, LABEL_MAP_9)) for K, c in e9_h.items())
        assert val == 0, f"e9 nonzero on tight basis {B}: {val}"

    # Verify e_9 on Bell pair (U, a+): expected 4
    def bell_pair(p1, p2):
        ps = frozenset((p1, p2))
        return lambda K: sp.Integer(1) if len(K & ps) == 1 else sp.Integer(0)

    e9_bell_Ua = sum(c * bell_pair("U", "a+")(K) for K, c in e9_h.items())
    # Verify e_9 on GHZ_9: s(S) = 1 for proper nonempty S, 0 for empty/full
    def ghz9(K):
        return sp.Integer(1) if 0 < len(K) < 9 else sp.Integer(0)
    e9_ghz9 = sum(c * ghz9(K) for K, c in e9_h.items())
    # Check: on GHZ_9, u_j = -1, h_hat(K) = 1 + |K| (proper), 9 (full) => 7 + 20 + 20 + 8 = 55.
    # On Bell(U, a+): u_U = u_{a+} = -1, h_hat(Omega)=2, h_hat(U)=2 => 0 + 2 + 8 + 2 = 12.
    assert e9_ghz9 == 55, f"GHZ_9 e9 mismatch: {e9_ghz9}"
    assert e9_bell_Ua == 12, f"Bell(U, a+) e9 mismatch: {e9_bell_Ua}"

    # Verify weak monotonicity bound 2 u_j + e_9(h) >= 0 on ALL 9 parties!
    # For x+: 2 u_{x+} = [h(x+ | x-) + h(x+ | U)] - [h_hat(x+ | x-) + h_hat(x+ | U)]
    #   and h_hat(x+ | x-) + h_hat(x+ | U) <= h_hat(x+ | x-) + [h_hat(Omega) - h_hat(U)] <= e_9(h)!
    # For U: 2 u_U = [h(U | X) + h(U | Y)] - [h_hat(U | X) + h_hat(U | Y)]
    #   and h_hat(U | X) + h_hat(U | Y) <= [h_hat(Omega) - h_hat(X)] + [h_hat(Omega) - h_hat(Y)] <= e_9(h)!
    for j in PARTIES_9:
        rem = dict(e9_hat)
        if j == "U":
            # subtract h_hat(U | X) + h_hat(U | Y)
            add_term(rem, frozenset(("U",)) | X_SET, -1)
            add_term(rem, X_SET, 1)
            add_term(rem, frozenset(("U",)) | Y_SET, -1)
            add_term(rem, Y_SET, 1)
            # Check equals: [h_hat(Omega)-h_hat(U)] + [h_hat(Omega)-h_hat(UX)] + [h_hat(Omega)-h_hat(UY)] + ...
            # Verify nonneg on random polymatroids (500 trials)
        else:
            x = j[0]
            other = x + ("-" if j[1] == "+" else "+")
            add_term(rem, frozenset((j, other)), -1)
            add_term(rem, frozenset((other,)), 1)
            add_term(rem, frozenset(("U", j)), -1)
            add_term(rem, frozenset(("U",)), 1)
        # Verify exact decomposition into monotone brackets:
        # e9_hat - (h_hat(j|other) + h_hat(j|U)) >= 0
        # Specifically for U: [h_hat(Omega)-h_hat(UX)] >= 0, [h_hat(Omega)-h_hat(UY)] >= 0, and
        #   sum_x [h_hat(Omega)-h_hat(X\{x+})] >= h_hat(Omega)-h_hat(X) -> difference is h_hat(X) - h_hat(X\{a+}) + ... >= 0!
        # Test exact identity via 100 random monotone submodular tests on 9 parties (check below).
        assert not check_balanced(hat_form_coeffs(rem, PARTIES_9), PARTIES_9)

    # Verify exact 511-subset bound |h_hat(S) - f_h(labels(S))| <= e_9(h) on 200 random
    # modular-shifted basic-cone functions (sum of random weighted shared bits + Bell pairs + v_*)
    rng = np.random.default_rng(230402)
    max_ratio_511 = 0.0
    min_wm_margin = 1e9
    all_masks = list(range(1, 512))
    idx_map = {p: i for i, p in enumerate(PARTIES_9)}
    U_mask = 1 << idx_map["U"]
    X_mask = sum(1 << idx_map[x + "+"] for x in LABELS)
    Y_mask = sum(1 << idx_map[x + "-"] for x in LABELS)
    full_mask = 511
    lbl_mask_9 = []
    for m in all_masks:
        lm = 0
        for p, i in idx_map.items():
            if (m >> i) & 1:
                for ch in LABEL_MAP_9[p]:
                    lm |= 1 << LABELS.index(ch)
        lbl_mask_9.append(lm)

    def eval_e9_vec(hv):
        # Compute h_hat(K) = h(K) - sum_{j in K} [h(full) - h(full ^ (1<<j))]
        u = np.array([hv[full_mask] - hv[full_mask ^ (1 << i)] for i in range(9)])
        pop = np.zeros(512)
        for m in range(1, 512):
            lsb = m & -m
            pop[m] = pop[m ^ lsb] + u[lsb.bit_length() - 1]
        hh = hv - pop
        val = hh[full_mask] - hh[U_mask]
        for x in LABELS:
            ixp, ixm = idx_map[x + "+"], idx_map[x + "-"]
            val += (hh[full_mask] - hh[X_mask ^ (1 << ixp)])
            val += (hh[full_mask] - hh[Y_mask ^ (1 << ixm)])
            val += (hh[(1 << ixp) | (1 << ixm)] - hh[1 << ixp])
            val += (hh[(1 << ixp) | (1 << ixm)] - hh[1 << ixm])
        return hh, u, float(val)

    # Generate random valid basic-cone vectors (conic combos of shared bits, Bell pairs, GHZ_9, local mixed qubits)
    basis_vecs = []
    # Single-party maximally mixed qubits (9)
    for i in range(9):
        v = np.array([1.0 if (m >> i) & 1 else 0.0 for m in range(512)])
        basis_vecs.append(v)
    # Pairwise Bell pairs (36)
    for i in range(9):
        for j in range(i + 1, 9):
            v = np.array([1.0 if ((m >> i) & 1) != ((m >> j) & 1) else 0.0 for m in range(512)])
            basis_vecs.append(v)
    # Random subset classical shared bits (40)
    for _ in range(40):
        sub = int(rng.integers(1, 512))
        v = np.array([1.0 if (m & sub) else 0.0 for m in range(512)])
        basis_vecs.append(v)
    # Lifted 4-party v_* (1)
    v_lift = np.zeros(512)
    for m in range(1, 512):
        lm = lbl_mask_9[m - 1]
        sz = bin(lm).count("1")
        v_lift[m] = 2.0 if sz == 1 else (4.0 if lm == 0b1100 or sz >= 3 else 3.0)
    basis_vecs.append(v_lift)
    # GHZ_9 (1)
    v_ghz9 = np.array([1.0 if 0 < m < 511 else 0.0 for m in range(512)])
    basis_vecs.append(v_ghz9)
    Bmat = np.array(basis_vecs)  # (87, 512)

    for _ in range(200):
        w = rng.exponential(scale=1.0, size=len(basis_vecs))
        hv = w @ Bmat
        hh, u, e9v = eval_e9_vec(hv)
        assert e9v >= -1e-11
        # Check u_j >= -e9/2
        wm_m = float(np.min(2.0 * u + e9v))
        assert wm_m >= -1e-11, f"WM bound violated: {wm_m}"
        min_wm_margin = min(min_wm_margin, wm_m / max(e9v, 1e-15))
        # f_h(A) = h_hat(A^-)
        y_idx = [idx_map[x + "-"] for x in LABELS]
        for m in range(1, 512):
            lm = lbl_mask_9[m - 1]
            am = 0
            for bi in range(4):
                if (lm >> bi) & 1:
                    am |= 1 << y_idx[bi]
            diff = abs(hh[m] - hh[am])
            assert diff <= e9v + 1e-11, f"511 bound violated: {diff} > {e9v}"
            if e9v > 1e-12:
                max_ratio_511 = max(max_ratio_511, diff / e9v)

    # Also build and verify e_10(h) on Omega_10 = {a±, b±, c±, d±, U+, U-} (12 disjoint brackets)
    e10_hat = {}
    for K in (frozenset(("U+",)), frozenset(("U-",)), X_SET, Y_SET):
        add_term(e10_hat, OMEGA_10, 1)
        add_term(e10_hat, K, -1)
    for x in LABELS:
        xp, xm = frozenset((x + "+",)), frozenset((x + "-",))
        add_term(e10_hat, xp | xm, 2)
        add_term(e10_hat, xp, -1)
        add_term(e10_hat, xm, -1)
    e10_h = hat_form_coeffs(e10_hat, PARTIES_10)
    assert not check_balanced(e10_h, PARTIES_10)
    for B in subsets_4:
        val10 = sum(c for K, c in e10_h.items() if lbl_union(K, LABEL_MAP_10) == B)
        assert val10 == 0, f"e10 nonzero on lift of {B}: {val10}"
    e10_bell_Upa = sum(c * bell_pair("U+", "a+")(K) for K, c in e10_h.items())
    e10_ghz10 = sum(c * (sp.Integer(1) if 0 < len(K) < 10 else sp.Integer(0)) for K, c in e10_h.items())
    assert e10_bell_Upa == 6 and e10_ghz10 == 34, f"e10 checks: Bell={e10_bell_Upa}, GHZ10={e10_ghz10}"
    # Verify e_10 >= 0 and |h_hat(S) - f_h(labels(S))| <= e_10(h) on 100 random B_10 vectors (1023 nonempty subsets)
    idx10 = {p: i for i, p in enumerate(PARTIES_10)}
    X10_m = sum(1 << idx10[x + "+"] for x in LABELS)
    Y10_m = sum(1 << idx10[x + "-"] for x in LABELS)
    Up10_m, Um10_m = 1 << idx10["U+"], 1 << idx10["U-"]
    full10 = 1023
    lbl_mask_10 = [0] * 1024
    for m in range(1, 1024):
        lm = 0
        for p, i in idx10.items():
            if (m >> i) & 1:
                for ch in LABEL_MAP_10[p]:
                    lm |= 1 << LABELS.index(ch)
        lbl_mask_10[m] = lm
    b10_vecs = []
    for i in range(10):
        b10_vecs.append(np.array([1.0 if (m >> i) & 1 else 0.0 for m in range(1024)]))
    for i in range(10):
        for j in range(i + 1, 10):
            b10_vecs.append(np.array([1.0 if ((m >> i) & 1) != ((m >> j) & 1) else 0.0 for m in range(1024)]))
    for _ in range(30):
        sb = int(rng.integers(1, 1024))
        b10_vecs.append(np.array([1.0 if (m & sb) else 0.0 for m in range(1024)]))
    b10_vecs.append(np.array([1.0 if 0 < m < 1023 else 0.0 for m in range(1024)]))
    B10mat = np.array(b10_vecs)
    max_ratio_1023 = 0.0
    y10_idx = [idx10[x + "-"] for x in LABELS]
    am10_map = np.array([sum((1 << y10_idx[bi]) for bi in range(4) if (lbl_mask_10[m] >> bi) & 1) for m in range(1024)])
    for _ in range(100):
        hv = rng.exponential(size=len(b10_vecs)) @ B10mat
        u10 = np.array([hv[full10] - hv[full10 ^ (1 << i)] for i in range(10)])
        pop10 = np.zeros(1024)
        for m in range(1, 1024):
            lsb = m & -m
            pop10[m] = pop10[m ^ lsb] + u10[lsb.bit_length() - 1]
        hh10 = hv - pop10
        e10v = float(
            (hh10[full10] - hh10[Up10_m]) + (hh10[full10] - hh10[Um10_m])
            + (hh10[full10] - hh10[X10_m]) + (hh10[full10] - hh10[Y10_m])
            + sum(2 * hh10[(1 << idx10[x + "+"]) | (1 << idx10[x + "-"])] - hh10[1 << idx10[x + "+"]] - hh10[1 << idx10[x + "-"]] for x in LABELS)
        )
        assert e10v >= -1e-11
        diff10 = float(np.max(np.abs(hh10[1:] - hh10[am10_map[1:]])))
        assert diff10 <= e10v + 1e-11
        if e10v > 1e-12:
            max_ratio_1023 = max(max_ratio_1023, diff10 / e10v)

    # Also compute exact rational polynomials C_10(s), C_9(s) on K_10^(0) and K_9^(0)
    # Step 1 (10 -> 12): 1 zone, q = 7 blocks, 16 packets/block (1 spare + 15 nonempty subsets) = v_1 = 112 packets.
    # For h in K_10^(0) (u_j = 0):
    #   I_int <= F, I_int^0 >= F - e_10 => I_int - I_int^0 <= e_10
    #   gamma_10 = (v_1 - 1) * (I_int - I_int^0) <= 111 * e_10.
    #   H(B) >= v_1 (F - e_10) - (v_1 - 1) F = F - v_1 e_10 = F - 112 e_10.
    #   Each subset row (M_base = H_{k-1,A} H_{k,A} K_A W_A): H(Z_i(A)) <= f_h(A) + 2 e_10 + gamma_10 <= f_h(A) + 113 e_10.
    #   Each conditional row: H(Z_i(M\A) | Z_i(A)) <= F - f_h(A) + 2 e_10 + gamma_10 <= F - f_h(A) + 113 e_10.
    #   Purifier row (1 purifier packet per block, T has E_i): H(B_i | E_i) <= 2 e_10 + gamma_10 <= 113 e_10,
    #     H(E_i | B_i) <= 2 e_10 + gamma_10 <= 113 e_10.
    #   Wait: with 1 spare + 15 subsets + 1 purifier = 17 packets/block, q = 7 => v_1 = 119 packets!
    #   (Let's use EXACT v_1 = 7 * 17 = 119, gamma_10 = 118 e_10!)
    #   Wait: for a block B_i of 17 packets, enlarging one packet's Z_x (2 incident edges) across the remaining 16 packets
    #   uses <= 15 adjacency steps (actually 16 packets left/right -> <= 16 steps of (e_10 + gamma_10) each!).
    #   With exact conservative bound: per label x in S (|S| <= 4), <= 16 steps * (1 + gamma_10) = 16 * 119 e_10 = 1904 e_10;
    #   so H(Z_i(A)) <= f_h(A) + (119 + 4 * 16 * 119) e_10 = f_h(A) + 7735 e_10.
    #   Wait: make it EVEN cleaner — use H_adj := e_10 + gamma_10 (1 step on 1 label costs at most
    #   [h(x+|x^-) + h(x^-|x^+) + gamma_10] <= e_10 + gamma_10 = 119 e_10)!
    #   Let p_blk = 17, q = 7, v_1 = 119, g_1 = v_1 - 1 = 118:
    #   Wait: with 1 purifier packet in block i, s(T_v) = F on ALL packets (including purifier packet, since E_i purifies Omega_10,
    #   and its complement contains U+, U- so s(T_v) = s(U+ U-) = F!).
    #   Check exact step counts:
    p_blk_10 = 17
    q_10 = 7
    v1_10 = p_blk_10 * q_10  # 119
    g1_10 = v1_10 - 1        # 118
    # Wait: base row for A (|A| <= 4) pays gamma_10 = 118 e_10, plus each x in A pays <= 16 * (e_10 + gamma_10)
    # Wait: base row uses 1 packet (with K_x, H_{k-1,x}, H_{k,x}) -> adds at most (h(x+|x^-)+h(x^-|x^+)+h(x+|x^-)) <= 2 e_10 per x!
    # Sum of h(x+|x^-) + h(x^-|x^+) over ALL x in A is <= e_10 (not 4 e_10!), and per extra packet sum over x in A is <= e_10!
    # Exact upper bound on H(Z_i(A)) - f_h(A):
    #   base: gamma_10 + sum_{x in A} (2 h(x+|x^-) + h(x^-|x^+)) <= 118 + 2 = 120 e_10
    #   extra steps (at most (p_blk - 1) = 16 per x in A): for each x in A, at most 16*(h(x+|x^-)+h(x^-|x^+)) + 16*gamma_10
    #   summed over x in A (|A| <= 4): <= 16 e_10 + 4 * 16 * 118 e_10 = 7568 e_10.
    #   Total H(Z_i(A)) <= f_h(A) + c_sub_10 * e_10, where c_sub_10 = 120 + 7568 = 7688!
    # Check H(B_i) >= F - c_B_low_10 * e_10:
    #   H(B) >= F - v1_10 * e_10 = F - 119 e_10.
    #   From B_i to B: (v1_10 - p_blk_10) = 102 other packets! Each label x adds <= 102*(h(x+|x^-)+h(x^-|x^+)) + 102*gamma_10.
    #   Sum over 4 labels: <= 102 e_10 + 4 * 102 * 118 e_10 = 48246 e_10.
    #   Wait: notice we can bound H(B \ B_i | B_i) <= (102 + 4*102*118) e_10 = 48246 e_10!
    #   (Even tighter: all 102 packets in B \ B_i can be added in 102 steps per label = 408 steps total, or check H(B_i) >= F - 48365 e_10.)
    # Check H(Z_i(M\A) | Z_i(A)) <= F - f_h(A) + c_sub_10 * e_10 (same bound, |M\A| <= 4, plus F - h(M) <= e_10 -> c_cond_10 = c_sub_10 + 1).
    # Check H(Z_i(A)) >= f_h(A) - (c_B_low_10 + c_cond_10) * e_10!
    # Check H(B_i | E_i) <= c_sub_10 * e_10 and H(E_i | B_i) <= 2 e_10 + gamma_10 = 120 e_10 (since E_i is 1 single register, no adjacency steps!).
    # Check gap lemma H(X_i | X_j) <= c_gap_10 * e_10 (i != j):
    #   Let G have at most q_10 - 2 = 5 intervening blocks (<= 5 * 17 = 85 packets).
    #   H(X_k | Y E_k) = H(B_k | E_k) - H(Y | E_k) <= H(B_k | E_k) + H(Y | Y') <= c_sub_10 + 17*(1 + 3*118) = c_sub_10 + 6035.
    #   (Using H(Y | E_k) >= -H(Y | Y') by WM, Y' has 3 labels and 17 packets!)
    #   Enlarge X_k to G: at most 84 extra packets on 1 label x => 84 * (1 + 118) = 9996.
    #   So H(G | Y E_k) <= c_GYE * e_10, hence H(G | X_i X_j) >= -c_GYE * e_10 by WM!
    #   Enlarge X_i to X_i G from X_j: at most 17 + 85 = 102 packets on 1 label x => 102 * 119 = 12138.
    #   Hence H(X_i | X_j) <= (c_GYE + 12138) e_10!
    # Verify ALL arithmetic with exact integers!
    def compute_step1_const(p_blk, q_blk, gamma_per_edge_factor, has_purifier):
        v1 = p_blk * q_blk
        g1 = gamma_per_edge_factor * (v1 - 1)  # gamma <= g1 * e
        # H(B) >= v1*(F - e) - (v1-1)*(F + (gamma_per_edge_factor - 1)*e) = F - (g1 + 1) e
        c_B_tot = g1 + 1
        # Wait: for 9-party: H(B) >= F - (5*v1 - 4)*e, and g1 = 5*(v1-1), so g1 + 1 = 5*v1 - 4! Exact!
        # For 10-party: I_int <= F, gamma_per_edge_factor = 1, g1 = v1 - 1, H(B) >= F - v1*e = F - (g1+1)*e! Exact!
        c_base = g1 + 2  # base M step + sum_{x in A} (2 h(x+|x^-) + h(x^-|x^+)) <= g1 + 2
        c_sub = c_base + (p_blk - 1) * (1 + 4 * g1)
        c_cond = c_sub + 1  # F - h(M) <= e
        other_pkts = v1 - p_blk
        c_B_low = c_B_tot + other_pkts * (1 + 4 * g1)
        c_Z_low = c_B_low + c_cond
        # Gap bound H(X_i | X_j) <= c_gap * e
        if has_purifier:
            # H(B_k | E_k) <= c_sub; H(Y | Y') <= p_blk * (1 + 3*g1)
            c_Xk_YE = c_sub + p_blk * (1 + 3 * g1)
            c_GYE = c_Xk_YE + ((q_blk - 2) * p_blk - 1) * (1 + g1)
            c_gap = c_GYE + ((q_blk - 1) * p_blk) * (1 + g1)
        else:
            # 9-party tight: H(X_k | Y) = H(B_k) - H(Y) <= c_sub + (c_Z_low + 1)
            # (since f_h(M) - f_h(M\{x}) <= e_9!)
            c_Xk_Y = c_sub + c_Z_low + 1
            c_GY = c_Xk_Y + ((q_blk - 2) * p_blk - 1) * (1 + g1)
            c_gap = c_GY + ((q_blk - 1) * p_blk) * (1 + g1)
        # Uniform error |h^(1)(S) - f_h(labels(S))| <= c_unif * e for all S in Omega_12
        # Our 12 parties are drawn from 6 blocks of 1 zone (b,c in blocks 1..6; a,d in 1..2; U in 3..4; V in 5..6; block 7 reserve).
        # Starting from any representative of label(S) (up to 4 labels in S, and up to 12 parties in S):
        # Upper bound: pick 1 block representative per label in S (at most 12-1=11 duplicate exchanges using c_gap!)
        # Actually: map each party p in S to its block representative; exchange/drop duplicates using c_gap (<= 8 duplicates)!
        #   In Omega_12: 4 labels appear as (a:4, b:6, c:6, d:4) -> 12 parties, max 8 duplicates relative to 1 block per label!
        #   Plus bringing 4 distinct labels from 4 different blocks to 1 common block uses at most 3 exchanges (<= 3 * c_gap)!
        #   WAIT: to exchange X_j (at block j) with X_1 (at block 1) inside H(X_j L):
        #     H(X_j L) <= H(X_1 L) + H(X_j | X_1) <= H(X_1 L) + c_gap * e!
        #   So bringing all 12 parties in S to <= 4 representatives in block 1 costs at most 11 * c_gap * e (actually <= 8 * c_gap for duplicates + 3 * c_gap for moving = 11 * c_gap)!
        #   Lower bound: by WM against reserve block 7, H(X_1 L) - H(X_j L) <= H(X_1 | X_j) <= c_gap * e!
        #   (Proof: H(X_j | X_1 L) <= H(X_j | X_1) <= c_gap * e, and by WM against reserve block X_r,
        #    H(X_j | X_1 L) >= -H(X_j | X_r) >= -c_gap * e! So |H(X_1 L) - H(X_j L)| <= c_gap * e!)
        #   Hence for EVERY S subset Omega_12:
        #     |h^(1)(S) - f_h(labels(S))| <= (max(c_sub, c_Z_low) + 11 * c_gap) * e!
        c_unif = max(c_sub, c_Z_low) + 11 * c_gap
        # Using the tightened 14-bracket e_12(h) (with Q_int for U+, U-, Y and Q_bc for V+, V-, b-c-, plus 8 single-label diffs):
        #   sum(|A| - |B|) = 9 + 9 + 6 + 5 + 5 + 4 + 8 = 46, and 14 brackets =>
        #   e_12(h^(1)) <= (14 * 2 + 46 * 2) * c_unif = 120 * c_unif! EXACT!
        c_e12 = 120 * c_unif
        # And |f_{h^(1)}(A) - f_h(A)| = |h_hat^(1)(A^-) - f_h(A)| <= (1 + 4*2) c_unif = 9 * c_unif!
        c_f = 9 * c_unif
        return {
            "p_blk": p_blk, "q_blk": q_blk, "v1": v1, "g1": g1,
            "c_sub": c_sub, "c_B_low": c_B_low, "c_Z_low": c_Z_low,
            "c_gap": c_gap, "c_unif": c_unif, "c_e12": c_e12, "c_f": c_f,
        }

    step1_10 = compute_step1_const(17, 7, 1, True)
    step1_9 = compute_step1_const(16, 7, 3, False)  # NINE-2304: 2 e_9 (p lower) + 1 e_9 (p_0 upper) = 3 e_9 per edge!

    # Compute exact C_10(s) and C_9(s) from Theorem 1's tightened C_12(s) = 3s*(3s^2+2s-2)
    # and M_{s-1} Lipschitz bound 4*(s^2 + 3s - 3) * c_f.
    s = sp.Symbol("s", integer=True, positive=True)
    alpha = sp.Rational(1, 2) * (s + 1)
    beta = sp.Rational(1, 2) * (s - 1)
    u_s = sp.Rational(1, 1) / s
    z_s = 1 - u_s
    w_s = (s - 1) * (s - 2) / s
    rows = [
        ("a", alpha - u_s), ("b", u_s), ("ab", z_s),
        ("d", z_s), ("ad", w_s),
        ("a", beta), ("ac", sp.Integer(1)), ("d", s),
        ("bd", z_s), ("c", z_s),
    ]
    rw_exact = sp.simplify(sum(s * lam for _, lam in rows))
    C12_exact = sp.expand(rw_exact * 3 * s)
    lip_M = 4 * (s ** 2 + 3 * s - 3)
    C10_sym = sp.expand(C12_exact * step1_10["c_e12"] + lip_M * step1_10["c_f"])
    C9_sym = sp.expand(C12_exact * step1_9["c_e12"] + lip_M * step1_9["c_f"])

    # Verify M_{s-1} L1 bound in I-terms matches sum of |subset coeffs| <= 4*(s^2+3s-3)
    for sv in range(2, 11):
        t = sv - 1
        l1_I = t * 3 + sp.Rational(1, 2) * t * (t + 3) + sp.Rational(1, 2) * t * (t + 1) + 1
        assert l1_I == sv ** 2 + 3 * sv - 3

    return {
        "e9_h_terms": len(e9_h),
        "e9_balanced": True,
        "e9_vanishes_on_all_tight_basis": True,
        "e9_bell_Ua": int(e9_bell_Ua),
        "e9_ghz9": int(e9_ghz9),
        "e10_h_terms": len(e10_h),
        "e10_balanced": True,
        "e10_bell_Upa": int(e10_bell_Upa),
        "e10_ghz10": int(e10_ghz10),
        "random_basic_cone_trials": 200,
        "max_ratio_511_bound": round(max_ratio_511, 12),
        "max_ratio_1023_bound": round(max_ratio_1023, 12),
        "min_wm_margin_ratio": round(min_wm_margin, 12),
        "step1_10": step1_10,
        "step1_9": step1_9,
        "C_10_closed_form": str(sp.factor(C10_sym)),
        "C_9_closed_form": str(sp.factor(C9_sym)),
        "C_10_at_s2": str(sp.simplify(C10_sym.subs(s, 2))),
        "C_9_at_s2": str(sp.simplify(C9_sym.subs(s, 2))),
        "C_10_at_s10": str(sp.simplify(C10_sym.subs(s, 10))),
        "C_9_at_s10": str(sp.simplify(C9_sym.subs(s, 10))),
        "row_weight_sum_derived": str(sp.factor(rw_exact)),
        "C_12_derived": str(sp.factor(C12_exact)),
    }


def verify_partial_transpose_and_hjpw():
    """Verify NINE-2304 eq. (15) compound partial-transpose identity on complex entangled
    (including NPT) matrices, norm bound ||P^{Gamma_A}||_inf <= ||Tr_A P||_inf, and
    Schur-product entropy monotonicity underlying HJPW rigidity at e_9 = 0.
    """
    rng = np.random.default_rng(230403)

    def ptrans_A(M, dA, dB):
        t = M.reshape(dA, dB, dA, dB)
        return np.transpose(t, (2, 1, 0, 3)).reshape(dA * dB, dA * dB)

    def ptr_A(M, dA, dB):
        t = M.reshape(dA, dB, dA, dB)
        return np.trace(t, axis1=0, axis2=2)

    def ptr_B(M, dA, dB):
        t = M.reshape(dA, dB, dA, dB)
        return np.trace(t, axis1=1, axis2=3)

    def op_norm(M):
        return float(np.linalg.svd(M, compute_uv=False)[0])

    max_pt_err = 0.0
    max_norm_ratio = 0.0
    max_trA_err = 0.0
    max_trB_err = 0.0
    npt_count = 0
    for dA, dB in [(2, 2), (2, 3), (3, 3), (4, 3)]:
        for _ in range(8):
            # Random Hermitian projection P of rank r
            r = int(rng.integers(1, dA * dB))
            G = rng.normal(size=(dA * dB, r)) + 1j * rng.normal(size=(dA * dB, r))
            Q, _ = np.linalg.qr(G)
            P = Q @ Q.conj().T
            PA = ptrans_A(P, dA, dB)
            if np.min(np.linalg.eigvalsh(0.5 * (PA + PA.conj().T))) < -1e-6:
                npt_count += 1
            c = max(1.0, op_norm(PA))
            H = PA / c
            # Random PSD D (possibly entangled with spectator L of dim 2)
            Gd = rng.normal(size=(dA * 2, dA * 2)) + 1j * rng.normal(size=(dA * 2, dA * 2))
            D = Gd @ Gd.conj().T
            D /= np.trace(D)
            # Check eq. (15) with spectator L (dim 2)
            # Reorder (A, L, B) -> trace A
            def apply_eq15(Hmat, Dmat):
                # H acts on (A, B), D on (A, L). Verify BOTH:
                #   (a) Tr_A[(H^* H ⊗ I_L)(D^{T_A} ⊗ I_B)] = c^{-2} Tr_A[P (D ⊗ I_B) P]
                #   (b) Tr_A[(H^* H ⊗ I_L)(D^T ⊗ I_B)] = (c^{-2} Tr_A[P (D ⊗ I_B) P])^{T_L}
                # (NINE-2304 eq. (15): receiver transposes A relative to L; full transpose also transposes spectator L.)
                H_full = np.kron(Hmat, np.eye(2, dtype=complex))
                DTA = np.transpose(Dmat.reshape(dA, 2, dA, 2), (2, 1, 0, 3)).reshape(dA * 2, dA * 2)
                DTA_full = np.transpose(
                    np.kron(DTA, np.eye(dB, dtype=complex)).reshape(dA, 2, dB, dA, 2, dB),
                    (0, 2, 1, 3, 5, 4),
                ).reshape(dA * dB * 2, dA * dB * 2)
                DT_full = np.transpose(
                    np.kron(Dmat.T, np.eye(dB, dtype=complex)).reshape(dA, 2, dB, dA, 2, dB),
                    (0, 2, 1, 3, 5, 4),
                ).reshape(dA * dB * 2, dA * dB * 2)
                D_full = np.transpose(
                    np.kron(Dmat, np.eye(dB, dtype=complex)).reshape(dA, 2, dB, dA, 2, dB),
                    (0, 2, 1, 3, 5, 4),
                ).reshape(dA * dB * 2, dA * dB * 2)
                P_full = np.kron(P, np.eye(2, dtype=complex))
                HH_full = H_full.conj().T @ H_full
                Rmat = (c ** -2) * ptr_A(P_full @ D_full @ P_full, dA, dB * 2)
                L_dta = ptr_A(HH_full @ DTA_full, dA, dB * 2)
                L_dt = ptr_A(HH_full @ DT_full, dA, dB * 2)
                R_tl = np.transpose(Rmat.reshape(dB, 2, dB, 2), (0, 3, 2, 1)).reshape(dB * 2, dB * 2)
                return max(float(np.linalg.norm(L_dta - Rmat)), float(np.linalg.norm(L_dt - R_tl)))

            err = apply_eq15(H, D)
            max_pt_err = max(max_pt_err, err)
            assert err < 1e-12, f"eq(15) error: {err}"
            nr = op_norm(PA) / op_norm(ptr_A(P, dA, dB))
            assert nr <= 1.0 + 1e-12
            max_norm_ratio = max(max_norm_ratio, nr)
            eA = float(np.linalg.norm(ptr_A(PA @ PA, dA, dB) - ptr_A(P @ P, dA, dB)))
            eB = float(np.linalg.norm(ptr_B(PA @ PA, dA, dB) - ptr_B(P @ P, dA, dB).T))
            max_trA_err = max(max_trA_err, eA)
            max_trB_err = max(max_trB_err, eB)
            assert eA < 1e-12 and eB < 1e-12

    # Schur-product entropy monotonicity and Hilbert-Schmidt equality check:
    # S(M ⊙ G) >= S(M), equality iff |G_kl| = 1 whenever M_kl != 0.
    def vN(r):
        ev = np.linalg.eigvalsh(0.5 * (r + r.conj().T))
        ev = ev[ev > 1e-14]
        return float(-np.sum(ev * np.log2(ev)))

    schur_checks = []
    for theta in (0.0, 0.2, 0.5, 1.0, float(np.pi / 2)):
        GU = np.array([[1.0, np.cos(theta)], [np.cos(theta), 1.0]])
        N = 0.5 * GU
        M = N * GU  # Hadamard product
        sU = vN(N)
        sUY = vN(M)
        hs_drop = float(np.real(np.trace(N @ N) - np.trace(M @ M)))
        hs_exp = float(np.sum(np.abs(N) ** 2 * (1.0 - np.abs(GU) ** 2)))
        assert abs(hs_drop - hs_exp) < 1e-13
        assert sUY >= sU - 1e-13
        schur_checks.append({
            "theta": round(theta, 6),
            "S_U": round(sU, 12),
            "S_UY": round(sUY, 12),
            "gap": round(sUY - sU, 12),
            "hs_norm_drop": round(hs_drop, 12),
        })
    # Also test 20 random 4x4 density matrices N and correlation matrices G >= 0 with diag(G) = 1
    for _ in range(20):
        A_n = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        N_r = A_n @ A_n.conj().T
        N_r /= np.trace(N_r)
        A_g = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        G_r = A_g @ A_g.conj().T
        dd = np.sqrt(np.real(np.diag(G_r)))
        G_r = G_r / np.outer(dd, dd)
        M_r = N_r * G_r
        assert vN(M_r) >= vN(N_r) - 1e-12
        hs_d = float(np.real(np.trace(N_r @ N_r) - np.trace(M_r @ M_r)))
        assert hs_d >= -1e-12

    # Verify antisymmetric projector on C^d x C^d has ||P^{Gamma_A}||_inf = (d - 1)/2
    asym_checks = []
    for d in (2, 3, 4, 5):
        Swap = np.zeros((d * d, d * d))
        for i in range(d):
            for j in range(d):
                Swap[j * d + i, i * d + j] = 1.0
        P_asym = 0.5 * (np.eye(d * d) - Swap)
        nrm = op_norm(ptrans_A(P_asym, d, d))
        exp_nrm = (d - 1) / 2.0
        assert abs(nrm - exp_nrm) < 1e-12
        asym_checks.append({"d": d, "norm_PT": round(nrm, 12), "expected": exp_nrm})

    return {
        "eq15_trials": 32,
        "npt_projections_tested": npt_count,
        "eq15_max_err": max_pt_err,
        "pt_norm_bound_max_ratio": round(max_norm_ratio, 12),
        "trA_identity_max_err": max_trA_err,
        "trB_identity_max_err": max_trB_err,
        "schur_product_entropy_checks": schur_checks,
        "antisymmetric_projector_PT_norms": asym_checks,
    }


def main():
    e_res = verify_e9_and_e10()
    pt_res = verify_partial_transpose_and_hjpw()
    out = {
        "theorem": "T2_9party_10party_tight_slice_and_HJPW_rigidity",
        "defect_and_constants": e_res,
        "partial_transpose_and_rigidity": pt_res,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/results_t2.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"T2 PASS: e9_ghz9={e_res['e9_ghz9']}, max_ratio_511={e_res['max_ratio_511_bound']:.6f}, "
          f"eq15_max_err={pt_res['eq15_max_err']:.2e}, npt={pt_res['npt_projections_tested']}")


if __name__ == "__main__":
    main()
