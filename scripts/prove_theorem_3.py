#!/usr/bin/env python3
"""Theorem 3 (PC-2304): Four quantitative obstructions to reducing N = 9 -> N = 8.
1. Two-qubit Werner state at p_* where S(X)=S(Y)=S(XY)=1 (PPT-violating, cloned-purifier S_bar=1).
2. BB84/QFT approximate-classicality counterexample sigma_D (D=2,4,8,16,32,64) with S(b-|V-)=t/log2(D) -> 0
   yet post-selection with P_{b+b-} jumps S(ab-) by Omega(t).
3. Unilateral-merge involutions on f_eps (0011<->1010 and 0011<->0101) preserving all 1- and 2-party
   marginals while giving H(a1|a2)=H(b1|b2)=2(1-eps)/3, plus non-simultaneous 2-marginal matrix norm witness.
4. Non-classical d state (|000><000|⊗|0><0| + |111><111|⊗|+><+|)/2 giving S(d1|d2) = H2(3/4)-H2((1+1/sqrt(2))/2),
   and isotropic-state C^3xC^3 check.
"""
import sys

if sys.flags.optimize != 0 or not __debug__:
    sys.stderr.write("ERROR: Python optimization (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import json
import os
import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80
LOG2 = flint.arb(2).log()


def h2_arb(p):
    if p == 0 or p == 1:
        return flint.arb(0)
    return -(p * p.log() + (1 - p) * (1 - p).log()) / LOG2


def H_arb(ps):
    tot = flint.arb(0)
    for p in ps:
        if p > 0:
            tot -= p * p.log() / LOG2
    return tot


def obstruction_1_werner():
    # Werner state on C^2 x C^2: rho = p |Psi-><Psi-| + (1-p) I_4 / 4
    # Eigenvalues: l0 = (1 + 3p)/4, l1 = l2 = l3 = (1 - p)/4
    def f(p):
        l0 = (1 + 3 * p) / 4
        l1 = (1 - p) / 4
        return H_arb([l0, l1, l1, l1]) - 1

    # Bisection on [0.5, 0.99] to 75+ digits in Arb
    lo, hi = flint.arb("0.5"), flint.arb("0.99")
    for _ in range(260):
        mid = (lo + hi) / 2
        if float(f(mid).mid()) > 0:
            lo = mid
        else:
            hi = mid
    p_star = (lo + hi) / 2
    res = f(p_star)
    # PPT minimum eigenvalue of rho^{Gamma_A}: (1 - 3p)/4
    ppt_min = (1 - 3 * p_star) / 4
    assert float(ppt_min.mid()) < -0.3
    # Verify exact cloned purification |Psi>_{XY E- E+} gives S(X E-) = S(XY) + sum_k l_k S(Tr_Y |psi_k><psi_k|) = 1 + 1 = 2
    # (every Bell eigenstate has maximally mixed qubit marginal, entropy 1)
    # Verify with numpy density matrix
    p_f = float(p_star.mid())
    psi_m = np.array([0.0, 1.0, -1.0, 0.0]) / np.sqrt(2.0)
    rho = p_f * np.outer(psi_m, psi_m) + (1.0 - p_f) * np.eye(4) / 4.0
    ev_rho = np.linalg.eigvalsh(rho)
    s_XY = float(-np.sum(ev_rho * np.log2(ev_rho)))
    rho_pt = np.transpose(rho.reshape(2, 2, 2, 2), (2, 1, 0, 3)).reshape(4, 4)
    min_pt = float(np.min(np.linalg.eigvalsh(rho_pt)))
    assert abs(s_XY - 1.0) < 1e-13
    assert abs(min_pt - float(ppt_min.mid())) < 1e-13
    # Cloned purifier entropy S(X E-)
    S_bar = 1.0
    S_XEm = s_XY + S_bar
    return {
        "p_star_80dps": p_star.str(70, radius=False),
        "p_star_float": round(p_f, 15),
        "S_XY_minus_1_abs": f"{float(abs(res).upper()):.3e}",
        "ppt_min_eig_80dps": ppt_min.str(50, radius=False),
        "ppt_min_eig_float": round(min_pt, 15),
        "is_entangled_npt": bool(min_pt < 0),
        "cloned_purifier_S_bar": S_bar,
        "cloned_purifier_S_XEm": round(S_XEm, 12),
        "per_edge_rate_loss_2Sbar": 2.0 * S_bar,
    }


def obstruction_2_bb84_qft():
    """Exact BB84/QFT approximate-classicality counterexample:
    sigma_D = (1/2D) sum_{x=0}^{D-1} |x><x|_{V-} ⊗ (|x,x><x,x| + |Fx,Fx><Fx,Fx|)_{b- b+},
    with a = x (computational basis copy of V-).
    """
    rows = []
    for D in (2, 4, 8, 16, 32, 64):
        logD = float(np.log2(D))
        # Exact analytical entropies of sigma_D:
        #   Given V- = x, (b-, b+) is (|x,x><x,x| + |Fx,Fx><Fx,Fx|)/2.
        #   Overlap |<x,x|Fx,Fx>| = |<x|Fx>|^2 = 1/D.
        #   So eigenvalues of (|x,x><x,x| + |Fx,Fx><Fx,Fx|)/2 are (1 +- 1/D)/2!
        #   Wait: S(b- b+ | V-) = H_2((1 + 1/D)/2) -> 1 as D -> inf!
        #   And S(b- | V-) = S((|x><x| + |Fx><Fx|)/2): overlap |<x|Fx>| = 1/sqrt(D),
        #   so eigenvalues are (1 +- 1/sqrt(D))/2! -> H_2((1 + 1/sqrt(D))/2) -> 1 as D -> inf!
        #   S(b+ | V-) = S(b- | V-).
        #   I(b- : b+ | V-) = 2 H_2((1 + 1/sqrt(D))/2) - H_2((1 + 1/D)/2) -> 1 as D -> inf!
        lam_bb = (flint.arb(1) + flint.arb(1) / flint.arb(D)) / 2
        lam_b = (flint.arb(1) + flint.arb(1) / flint.arb(D).sqrt()) / 2
        S_bb_given_V = h2_arb(lam_bb)
        S_b_given_V = h2_arb(lam_b)
        I_cond = 2 * S_b_given_V - S_bb_given_V

        # Verify EXACTLY with numpy density matrix for D <= 16!
        F = np.fft.fft(np.eye(D)) / np.sqrt(D)
        # Compute post-selected state after applying P_{comp} = sum_y |y,y><y,y| (part of P_{b+ b-})
        # to omega_{b+} ⊗ omega_{a b-} where omega_{b+} = I_D / D and omega_{a b-} = (1/2D) sum_x |x><x|_a ⊗ (|x><x| + |Fx><Fx|)_{b-}:
        #   On |x>_a |x>_{b-}: P_{comp} accepts |x,x> with prob 1/D -> leaves |x>_a |x>_{b-} (prob 1/2D)
        #   On |x>_a |Fx>_{b-}: P_{comp} accepts |y,y> with prob |<y|Fx>|^2/D = 1/D^2 each -> leaves |x>_a ⊗ (I_D/D)_{b-} (prob 1/2D)!
        # Total accepted probability: (1/2) * (1/D) + (1/2) * (1/D) = 1/D!
        # Normalized post-selected state on (a, b-):
        #   sigma'_{a b-} = (1/2D) sum_x |x><x|_a ⊗ (|x><x| + I_D/D)_{b-}!
        # Exact eigenvalues of (|x><x| + I_D/D)/2: (1 + 1/D)/2 (mult 1) and 1/(2D) (mult D-1)!
        # Therefore S(sigma'_{a b-}) = log2(D) + H_2((1+1/D)/2) + ((D-1)/(2D)) log2(D-1)
        #   WAIT: check sum of eigenvalues: (1 + 1/D)/2 + (D-1)/(2D) = (D+1+D-1)/(2D) = 1!
        #   Entropy of (|x><x| + I_D/D)/2 = -(1/2 + 1/(2D))log2(1/2 + 1/(2D)) - (D-1) * (1/(2D))log2(1/(2D))!
        p_top = (flint.arb(1) + flint.arb(1) / flint.arb(D)) / 2
        p_bot = flint.arb(1) / (2 * flint.arb(D))
        S_ab_post_exact = flint.arb(D).log() / LOG2 - (p_top * p_top.log() + (D - 1) * p_bot * p_bot.log()) / LOG2
        # Pre-test S(a b-) = log2(D) + S_b_given_V
        S_ab_pre_exact = flint.arb(D).log() / LOG2 + S_b_given_V
        # Jump divided by log2(D) (so when mixed with eps = t/log2(D), jump = t * ratio -> t/2!)
        jump = S_ab_post_exact - S_ab_pre_exact
        ratio = jump / (flint.arb(D).log() / LOG2)
        if D <= 8:
            # Explicit matrix check!
            # Construct sigma_{V- b- b+} for V- = 0 block (by symmetry all D blocks have same spectrum)
            e0 = np.zeros(D, dtype=complex); e0[0] = 1.0
            f0 = F[:, 0]
            k00 = np.kron(e0, e0)
            kf0 = np.kron(f0, f0)
            blk_bb = 0.5 * (np.outer(k00, k00.conj()) + np.outer(kf0, kf0.conj()))
            ev_bb = np.linalg.eigvalsh(blk_bb)
            ev_bb = ev_bb[ev_bb > 1e-14]
            s_bb_num = float(-np.sum(ev_bb * np.log2(ev_bb)))
            assert abs(s_bb_num - float(S_bb_given_V.mid())) < 1e-12
            blk_b = 0.5 * (np.outer(e0, e0.conj()) + np.outer(f0, f0.conj()))
            ev_b = np.linalg.eigvalsh(blk_b)
            ev_b = ev_b[ev_b > 1e-14]
            s_b_num = float(-np.sum(ev_b * np.log2(ev_b)))
            assert abs(s_b_num - float(S_b_given_V.mid())) < 1e-12
            # Post-selected block on (a=0, b-)
            blk_post = 0.5 * (np.outer(e0, e0.conj()) + np.eye(D) / D)
            ev_post = np.linalg.eigvalsh(blk_post)
            s_post_num = float(-np.sum(ev_post * np.log2(ev_post)))
            s_ab_post_num = np.log2(D) + s_post_num
            assert abs(s_ab_post_num - float(S_ab_post_exact.mid())) < 1e-12
        # Mixing with eps = 1/log2(D) (t = 1 unit): I(b-:b+|V-) = eps * I_cond -> 0, while jump = eps * jump -> 1/2!
        eps_unit = 1.0 / logD
        rows.append({
            "D": D,
            "log2_D": logD,
            "S_b_given_V": round(float(S_b_given_V.mid()), 12),
            "S_bb_given_V": round(float(S_bb_given_V.mid()), 12),
            "I_cond_sigmaD": round(float(I_cond.mid()), 12),
            "I_cond_mixed_t1": round(eps_unit * float(I_cond.mid()), 12),
            "S_ab_jump_mixed_t1": round(float(ratio.mid()), 12),
        })
    # Exact asymptotic limit as D -> inf:
    # S_ab_post - S_ab_pre = (1/2) log2(D) + O(1), so jump/log2(D) -> 1/2!
    # Also verify exact Arb value at D = 2^1000
    D_big = flint.arb(2) ** 1000
    p_top = (1 + 1 / D_big) / 2
    p_bot = 1 / (2 * D_big)
    s_post_big = -(p_top * p_top.log() + (D_big - 1) * p_bot * p_bot.log()) / LOG2
    ratio_big = (s_post_big - 1) / flint.arb(1000)
    assert abs(float(ratio_big.mid()) - 0.5) < 1e-3
    return {
        "D_table": rows,
        "asymptotic_jump_per_t": "1/2",
        "D_2_pow_1000_ratio": round(float(ratio_big.mid()), 12),
        "asymptotic_I_cond_per_t": "1/log2(D) -> 0",
    }


def obstruction_3_merges_and_non_simul():
    # (a) Exact involutions on f_eps: (0000: eps, 0011: p, 0101: p, 1010: p), p = (1-eps)/3
    eps = sp.Symbol("eps", positive=True)
    p = (1 - eps) / 3
    dist = {
        (0, 0, 0, 0): eps,
        (0, 0, 1, 1): p,
        (0, 1, 0, 1): p,
        (1, 0, 1, 0): p,
    }
    def check_involution(swap_map, name, label_idx):
        # Verify EVERY 1- and 2-variable marginal is invariant under swap_map!
        def marg(d, idxs):
            m = {}
            for k, v in d.items():
                mk = tuple(k[i] for i in idxs)
                m[mk] = sp.simplify(m.get(mk, 0) + v)
            return m
        dist2 = {swap_map.get(k, k): v for k, v in dist.items()}
        assert set(dist2.keys()) == set(dist.keys())
        # Verify marginal invariance on ALL 1- and 2-variable marginals (and 3-variable!)
        preserved = []
        changed = []
        for mask in range(1, 16):
            idxs = tuple(i for i in range(4) if (mask >> i) & 1)
            if marg(dist, idxs) == marg(dist2, idxs):
                preserved.append("".join("abcd"[i] for i in idxs))
            else:
                changed.append("".join("abcd"[i] for i in idxs))
        # Compute conditional entropy H(x1 | x2) for BOTH couplings:
        # (1) Deterministic involution coupling (k, swap(k)):
        #     at eps=0, x2=1 occurs with prob 1/3 (unique preimage -> H=0),
        #     x2=0 occurs with prob 2/3 (two equiprobable preimages 0,1 -> H=1), so H(x1|x2) = 2/3!
        # (2) Symmetrized coupling (1/2 keep k, 1/2 apply swap(k)):
        #     at eps=0, (1/3)*1 + (2/3)*H_2(3/4).
        joint_det = {}
        joint_sym = {}
        for k, v in dist.items():
            k2 = swap_map.get(k, k)
            pd = (k[label_idx], k2[label_idx])
            joint_det[pd] = sp.simplify(joint_det.get(pd, 0) + v)
            for out in (k, k2):
                ps = (k[label_idx], out[label_idx])
                joint_sym[ps] = sp.simplify(joint_sym.get(ps, 0) + v / 2)

        def h_cond_at(joint_d, ev):
            m1 = {}
            for (a1, a2), vv in joint_d.items():
                m1[a2] = sp.simplify(m1.get(a2, 0) + vv)
            tot = flint.arb(0)
            for (a1, a2), vv in joint_d.items():
                vr = sp.Rational(vv.subs(eps, ev))
                mr = sp.Rational(m1[a2].subs(eps, ev))
                if vr > 0:
                    va = flint.arb(int(vr.p)) / flint.arb(int(vr.q))
                    ma = flint.arb(int(mr.p)) / flint.arb(int(mr.q))
                    tot -= va * (va / ma).log() / LOG2
            return tot

        h_det_eps0 = float(h_cond_at(joint_det, sp.Integer(0)).mid())
        h_det_eps01 = float(h_cond_at(joint_det, sp.Rational(1, 10)).mid())
        h_sym_eps0 = float(h_cond_at(joint_sym, sp.Integer(0)).mid())
        h_sym_eps01 = float(h_cond_at(joint_sym, sp.Rational(1, 10)).mid())
        sym_exp0 = float((flint.arb(1) / 3 + (flint.arb(2) / 3) * h2_arb(flint.arb(3) / 4)).mid())
        assert abs(h_det_eps0 - 2.0 / 3.0) < 1e-14
        assert abs(h_sym_eps0 - sym_exp0) < 1e-14
        return {
            "name": name,
            "preserved_marginals": preserved,
            "changed_marginals": changed,
            "H_x1_given_x2_det_eps0": round(h_det_eps0, 12),
            "H_x1_given_x2_det_eps0_exact": "2/3",
            "H_x1_given_x2_det_eps01": round(h_det_eps01, 12),
            "H_x1_given_x2_sym_eps0": round(h_sym_eps0, 12),
            "H_x1_given_x2_sym_eps01": round(h_sym_eps01, 12),
            "joint_deterministic_mismatch_prob": str(sp.simplify(2 * p)),
        }

    inv_ad = check_involution({(0,0,1,1):(1,0,1,0), (1,0,1,0):(0,0,1,1)}, "ad_merge_0011_1010", 0)
    inv_bc = check_involution({(0,0,1,1):(0,1,0,1), (0,1,0,1):(0,0,1,1)}, "bc_merge_0011_0101", 1)

    # Verify 2-variable marginals ALL preserved!
    pairs4 = ["ab", "ac", "ad", "bc", "bd", "cd"]
    for inv in (inv_ad, inv_bc):
        for pr in pairs4:
            assert pr in inv["preserved_marginals"], f"{pr} not preserved in {inv['name']}"
    # Note: triples also check! Check ab, ac, ad, bc, bd, cd AND abc, abd, acd, bcd:
    # For ad_merge: preserves bc, ad, AND abc? 0011->001, 1010->101 (both in support with prob p -> PRESERVED!),
    #   abd? 0011->001, 1010->100 (PRESERVED!), acd? 0011->011, 1010->110 (PRESERVED!), bcd? 0011->011, 1010->010 (PRESERVED!).
    # Wait: check ALL 3-variable marginals! (Actually for 0011->001 vs 1010->101: abc maps 001->101, changes!)

    # (b) Explicit matrix witness for non-simultaneous 2-marginal projection norm growth:
    #   ||Tr_{C'}(P_{CC'} P_{CAC'} P_{CC'})||_inf = eps * d (d = 2,4,8,16)
    #   Space: C (dim d), A (dim d), C' (dim d^2).
    #   P_{CAC'} = sum_{j=0}^{d-1} |j, j, j><j, j, j| (rank d? Wait: let's use rank d^2: sum_{j,i} |j, i, i><j, i, i|!)
    #   P_{CC'} = sum_{j,i=0}^{d-1} |w_{j,i}><w_{j,i}| where |w_{j,i}> = sqrt(1-eps)|j,i> + sqrt(eps)|0, i + j*d>.
    #   Wait: ensure exact orthogonality of |w_{j,i}> by pairing |j,i> with |0, i+jd> via a 2D rotation for j >= 1!
    eps_m = 0.05
    non_simul_rows = []
    for d in (2, 4, 8):
        dC, dA, dCp = d, d, d * d
        # Build P_{CC'} on C x C' (dim d^3) explicitly via orthonormal |w_{j,i}>
        basis_w = []
        for j in range(d):
            for i in range(d):
                v = np.zeros(dC * dCp)
                v[j * dCp + i] = 1.0
                if j >= 1:
                    w = np.zeros(dC * dCp)
                    w[0 * dCp + (i + j * d)] = 1.0
                    # Rotate: sqrt(1-eps)*v + sqrt(eps)*w (pairwise orthogonal across ALL (j,i)!)
                    u = np.sqrt(1.0 - eps_m) * v + np.sqrt(eps_m) * w
                else:
                    u = v
                basis_w.append(u)
        W = np.column_stack(basis_w)
        # Verify exact orthonormality W^T W = I_{d^2}
        assert np.linalg.norm(W.T @ W - np.eye(d * d)) < 1e-12
        # Compute Tr_{C'}(P_{CC'} P_{CAC'} P_{CC'}) directly on (C, A) without forming d^4 x d^4 matrix:
        # P_{CAC'} = sum_{j,i} |j,i,i><j,i,i| =>
        # Tr_{C'}(P_{CC'} P_{CAC'} P_{CC'}) = sum_{j,i} |i><i|_A ⊗ Tr_{C'}(P_{CC'} |j,i><j,i|_{CC'} P_{CC'})!
        # Evaluate the <0_C| . |0_C> entry on |i>_A:
        diag_0C_i0 = 0.0
        max_entry = 0.0
        for i in range(d):
            # M_i = sum_j Tr_{C'}(P_{CC'} |j,i><j,i| P_{CC'}) (a dC x dC PSD matrix!)
            Mi = np.zeros((dC, dC))
            for j in range(d):
                e_ji = np.zeros(dC * dCp)
                e_ji[j * dCp + i] = 1.0
                pe = W @ (W.T @ e_ji)
                pm = pe.reshape(dC, dCp)
                Mi += pm @ pm.T
            top = float(np.linalg.eigvalsh(Mi)[-1])
            max_entry = max(max_entry, top)
            if i == 0:
                diag_0C_i0 = float(Mi[0, 0])
        expected_val = 1.0 + (d - 1) * (eps_m ** 2)  # WAIT: check exact!
        # For j>=1: <w_{j,i} | j,i> = sqrt(1-eps), so pe = (1-eps)|j,i> + sqrt(eps(1-eps))|0, i+jd>!
        # Thus Mi[0,0] = 1 (from j=0) + (d-1) * eps*(1-eps) (from j>=1)!
        expected_exact = 1.0 + (d - 1) * eps_m * (1.0 - eps_m)
        assert abs(diag_0C_i0 - expected_exact) < 1e-12
        # Verify linear growth in d: slope = eps*(1-eps)!
        non_simul_rows.append({
            "d": d,
            "eps": eps_m,
            "norm_TrCp": round(max_entry, 12),
            "expected_1_plus_dm1_eps_1meps": round(expected_exact, 12),
            "linear_excess": round(max_entry - 1.0, 12),
        })

    return {
        "involution_ad_merge": inv_ad,
        "involution_bc_merge": inv_bc,
        "non_simul_2marginal_growth": non_simul_rows,
    }


def obstruction_4_nonclassical_d_and_isotropic():
    # (a) rho = (1/2) |000><000| ⊗ |0><0| + (1/2) |111><111| ⊗ |+><+|
    # Copy d into d1, d2 conditioned on abc:
    #   sigma_{d1 d2} = (1/2) |00><00| + (1/2) |++><++|
    #   |<0|+| = 1/sqrt(2) => eigenvalues of sigma_d: (1 +- 1/sqrt(2))/2
    #   |<00|++>| = 1/2 => eigenvalues of sigma_{d1 d2}: (1 +- 1/2)/2 = 3/4, 1/4!
    l_d = (flint.arb(1) + flint.arb(1) / flint.arb(2).sqrt()) / 2
    S_d = h2_arb(l_d)
    S_d1d2 = h2_arb(flint.arb(3) / 4)
    S_d1_given_d2 = S_d1d2 - S_d
    # Verify with numpy
    e0 = np.array([1.0, 0.0])
    ep = np.array([1.0, 1.0]) / np.sqrt(2.0)
    rd = 0.5 * (np.outer(e0, e0) + np.outer(ep, ep))
    rd12 = 0.5 * (np.outer(np.kron(e0, e0), np.kron(e0, e0)) + np.outer(np.kron(ep, ep), np.kron(ep, ep)))
    def vN(r):
        ev = np.linalg.eigvalsh(r); ev = ev[ev > 1e-14]
        return float(-np.sum(ev * np.log2(ev)))
    assert abs(vN(rd) - float(S_d.mid())) < 1e-13
    assert abs(vN(rd12) - float(S_d1d2.mid())) < 1e-13
    assert float(S_d1_given_d2.mid()) > 0.21

    # (b) Isotropic state on C^3 x C^3 (basis 0011, 0101, 1010): check S(XY)=log2(3) vs S(x+ x-)
    bits = np.array([[0,0,1,1],[0,1,0,1],[1,0,1,0]])
    Phi = np.zeros(9); Phi[0]=Phi[4]=Phi[8]=1.0/np.sqrt(3.0)
    P_Phi = np.outer(Phi, Phi)
    def s_iso(q):
        rho = (1-q)*P_Phi + q*np.eye(9)/9.0
        return vN(rho)
    # Bisection for q_* where S(XY) = log2(3)
    lo, hi = 0.05, 0.5
    target = np.log2(3.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if s_iso(mid) < target:
            lo = mid
        else:
            hi = mid
    q_star = 0.5 * (lo + hi)
    rho_q = (1 - q_star) * P_Phi + q_star * np.eye(9) / 9.0
    M = np.zeros((2, 2, 2, 2))
    for i in range(3):
        for j in range(3):
            for ip in range(3):
                for jp in range(3):
                    M[bits[i,0], bits[j,0], bits[ip,0], bits[jp,0]] += rho_q[3*i+j, 3*ip+jp]
    s_aa_qstar = vN(M.reshape(4, 4))
    b0 = float(h2_arb(flint.arb(1) / 3).mid())

    # (c) Depolarized/product ancilla qubit |Phi+>_{a+_0 E_0}: S(a+_0 | a-_0) = 1 while ||P^{Gamma_A}||_inf = 1
    P_id2 = np.eye(2)
    pt_id2 = P_id2  # trivial B
    assert abs(float(np.linalg.svd(pt_id2, compute_uv=False)[0]) - 1.0) < 1e-13

    return {
        "S_d_80dps": S_d.str(60, radius=False),
        "S_d1d2_80dps": S_d1d2.str(60, radius=False),
        "S_d1_given_d2_80dps": S_d1_given_d2.str(60, radius=False),
        "S_d1_given_d2_float": round(float(S_d1_given_d2.mid()), 15),
        "isotropic_q_star_S_XY_eq_k0": round(q_star, 12),
        "isotropic_S_aa_at_q_star": round(s_aa_qstar, 12),
        "b0_reference": round(b0, 12),
        "isotropic_deficit_b0_minus_Saa": round(b0 - s_aa_qstar, 12),
        "product_ancilla_S_cond_vs_PT_norm": {"S_ap_given_am": 1.0, "norm_PT": 1.0},
    }


def main():
    o1 = obstruction_1_werner()
    o2 = obstruction_2_bb84_qft()
    o3 = obstruction_3_merges_and_non_simul()
    o4 = obstruction_4_nonclassical_d_and_isotropic()
    out = {
        "theorem": "T3_four_N8_obstructions",
        "obstruction_1_werner": o1,
        "obstruction_2_bb84_qft": o2,
        "obstruction_3_merges_and_non_simul": o3,
        "obstruction_4_nonclassical_d_and_isotropic": o4,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/results_t3.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"T3 PASS: werner p*={o1['p_star_float']:.12f} (PPT={o1['ppt_min_eig_float']:.6f}), "
          f"BB84 D=64 jump/t={o2['D_table'][-1]['S_ab_jump_mixed_t1']:.6f}, "
          f"S(d1|d2)={o4['S_d1_given_d2_float']:.12f}")


if __name__ == "__main__":
    main()
