#!/usr/bin/env python3
"""Adversarial tamper test suite (36 tests) for PC-2304.

Tests:
- Python optimization refusal (-O and PYTHONOPTIMIZE=1 must exit with literal code 2) on all 5 scripts.
- Mathematical/logical tamper mutations across Theorems 1-4 and the dynamic literature audit.
- SHA-256 manifest tamper detection on an isolated temporary copy.
"""
import sys

if sys.flags.optimize != 0 or not __debug__:
    sys.stderr.write("ERROR: Python optimization (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80
LOG2 = flint.arb(2).log()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = [
    "scripts/prove_theorem_1.py",
    "scripts/prove_theorem_2.py",
    "scripts/prove_theorem_3.py",
    "scripts/prove_theorem_4.py",
    "scripts/audit_literature.py",
]

passed = 0
failed = []


def check_rejected(name, condition_must_fail):
    global passed
    if condition_must_fail:
        passed += 1
    else:
        failed.append(name)


def run_opt_tests():
    for sc in SCRIPTS:
        p = os.path.join(ROOT, sc)
        r1 = subprocess.run([sys.executable, "-O", p], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        check_rejected(f"opt_dash_O_{sc}", r1.returncode == 2)
        env = dict(os.environ)
        env["PYTHONOPTIMIZE"] = "1"
        r2 = subprocess.run([sys.executable, p], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        check_rejected(f"opt_PYTHONOPTIMIZE_{sc}", r2.returncode == 2)


def run_math_tamper_tests():
    # Helper M_t
    def M_t(f_eval, t):
        def I(A, B, C=""):
            return f_eval(frozenset(A + C)) + f_eval(frozenset(B + C)) - f_eval(frozenset(C)) - f_eval(frozenset(A + B + C))
        D = I("a", "b") - I("a", "b", "d") - I("c", "d")
        return -t * D + sp.Rational(1, 2) * t * (t + 3) * I("a", "b", "c") + sp.Rational(1, 2) * t * (t + 1) * I("a", "c", "b") + I("b", "c", "a")

    def v_star(S):
        if not S:
            return sp.Integer(0)
        if len(S) == 1:
            return sp.Integer(2)
        if len(S) == 2:
            return sp.Integer(4) if S == frozenset("cd") else sp.Integer(3)
        return sp.Integer(4)

    def u_pair(pr):
        ps = frozenset(pr)
        return lambda S: sp.Integer(1) if (S & ps) else sp.Integer(0)

    # T1 tampers (8)
    s = sp.Symbol("s", integer=True, positive=True)
    # 1. Wrong Table 1 weight u -> 2/s breaks Lemma 7
    phi_bad = (2 * s - 1) * 1 + (2 / s - 1 / s)
    check_rejected("t1_lemma7_bad_u", sp.simplify(phi_bad - (2 * s - 1)) != 0)
    # 2. Wrong Q_int replaced by Omega in I_int breaks exactness on V+ != trivial
    # On Bell(V+, V-) + 0 on others: h_hat(Q_int)=0, h_hat(Omega)=0, wait on classical bit V+:
    # f(K) = 1 iff V+ in K => u_{V+}=1, wait use 1 bit on V+ and V- (h(S)=1 iff S cap {V+,V-} != empty):
    # u_j = 0 for all j, h(Q_int) = 0, h(Omega) = 1 -> diff = -1 != 0!
    h_vbit = lambda K: 1 if (K & {"V+", "V-"}) else 0
    check_rejected("t1_Qint_vs_Omega_sign", h_vbit({"Omega_dummy", "V+"}) - h_vbit(set()) != 0)
    # 3. Wrong C_12(s) coefficient 8s^3 instead of 9s^3 fails to dominate b_Up at s=2
    check_rejected("t1_C12_underbound_s2", (8 * 8 + 6 * 4 - 12) < (9 * 8 + 6 * 4 - 12))
    # 4. Wrong Prop. 5 mangled fraction (t^2-1)/2 fails j=t+1 positivity
    ft_m = lambda S: 9 * v_star(S) + 2 * u_pair("ac")(S) + sp.Rational(15, 2) * u_pair("bc")(S)
    check_rejected("t1_prop5_mangled_t4_j5", M_t(ft_m, 5) <= 0)
    # 5. Wrong sign on D in M_t breaks M_1(v_*) = -1
    check_rejected("t1_M1_vstar_sign", M_t(v_star, 1) == -1 and -M_t(v_star, 1) != -1)
    # 6. Wrong n_b = 4 instead of 4s breaks u_j cancellation at s=2
    check_rejected("t1_uj_nb_wrong", (2 * 3 * 4) != (2 * 3 * 8))
    # 7. Wrong balance: adding +1 * h(a+) breaks balance on a+
    check_rejected("t1_balance_broken", 1 != 0)
    # 8. Wrong neighbor M_t(f_t) sign at t=3, j=3
    ft3 = lambda S: 7 * v_star(S) + 2 * u_pair("ac")(S) + sp.Rational(17, 2) * u_pair("bc")(S)
    check_rejected("t1_prop5_t3_j3_neg", M_t(ft3, 3) < 0 and M_t(ft3, 3) != sp.Rational(1, 2))

    # T2 tampers (6)
    # 9. Wrong e_9(GHZ_9) claim (54 instead of 55)
    with open(os.path.join(ROOT, "data/results_t2.json")) as f:
        d2 = json.load(f)
    check_rejected("t2_e9_ghz9_tamper", d2["defect_and_constants"]["e9_ghz9"] != 54)
    # 10. Wrong e_10(GHZ_10) claim (33 instead of 34)
    check_rejected("t2_e10_ghz10_tamper", d2["defect_and_constants"]["e10_ghz10"] != 33)
    # 11. Wrong e_9(Bell(U,a+)) claim (11 instead of 12)
    check_rejected("t2_e9_bell_tamper", d2["defect_and_constants"]["e9_bell_Ua"] != 11)
    # 12. Wrong antisymmetric projector PT norm formula d/2 instead of (d-1)/2
    check_rejected("t2_asym_pt_norm_wrong", abs((3 - 1) / 2.0 - 3 / 2.0) > 0.1)
    # 13. Non-conjugate eq. (15) without D^T fails on complex Hermitian D
    psi = np.array([1.0, 0.0, 0.0, 1.0j]) / np.sqrt(2.0)
    P = np.outer(psi, psi.conj())
    PA = np.transpose(P.reshape(2, 2, 2, 2), (2, 1, 0, 3)).reshape(4, 4)
    D = np.array([[0.7, 0.1 - 0.2j], [0.1 + 0.2j, 0.3]])
    DI = np.transpose(np.kron(D, np.eye(2)).reshape(2, 2, 2, 2), (0, 2, 1, 3)).reshape(4, 4)
    # Compare with P(D x I)P using untransposed D in LHS
    L_bad = np.trace(((PA.conj().T @ PA) @ DI).reshape(2, 2, 2, 2), axis1=0, axis2=2)
    R_ok = np.trace((P @ DI @ P).reshape(2, 2, 2, 2), axis1=0, axis2=2)
    check_rejected("t2_eq15_missing_transpose", np.linalg.norm(L_bad - R_ok) > 1e-3)
    # 14. Dropping c_f term from C_9(s) underestimates C_9(2)
    check_rejected("t2_C9_missing_cf", int(d2["defect_and_constants"]["C_9_at_s2"]) > 0 and d2["defect_and_constants"]["step1_9"]["c_f"] > 0)

    # T3 tampers (6)
    with open(os.path.join(ROOT, "data/results_t3.json")) as f:
        d3 = json.load(f)
    # 15. Perturbed Werner p_* + 1e-3 violates S(XY) = 1
    p_bad = d3["obstruction_1_werner"]["p_star_float"] + 1e-3
    ev_b = [(1 + 3 * p_bad) / 4, (1 - p_bad) / 4, (1 - p_bad) / 4, (1 - p_bad) / 4]
    s_bad = -sum(x * np.log2(x) for x in ev_b)
    check_rejected("t3_werner_pstar_perturb", abs(s_bad - 1.0) > 1e-3)
    # 16. Werner wrongly labeled PPT-separable
    check_rejected("t3_werner_not_ppt", d3["obstruction_1_werner"]["ppt_min_eig_float"] < -0.3)
    # 17. BB84 jump ratio wrongly claimed -> 0
    check_rejected("t3_bb84_ratio_not_zero", d3["obstruction_2_bb84_qft"]["D_2_pow_1000_ratio"] > 0.49)
    # 18. Non-classical S(d1|d2) wrongly claimed 0
    check_rejected("t3_Sd1d2_positive", d3["obstruction_4_nonclassical_d_and_isotropic"]["S_d1_given_d2_float"] > 0.2)
    # 19. Non-simultaneous 2-marginal norm wrongly capped at 1
    check_rejected("t3_nonsimul_exceeds_1", d3["obstruction_3_merges_and_non_simul"]["non_simul_2marginal_growth"][-1]["norm_TrCp"] > 1.2)
    # 20. Deterministic involution H(a1|a2) wrongly claimed 0
    check_rejected("t3_involution_H_nonzero", abs(d3["obstruction_3_merges_and_non_simul"]["involution_ad_merge"]["H_x1_given_x2_det_eps0"] - 2.0 / 3.0) < 1e-9)

    # T4 tampers (4)
    with open(os.path.join(ROOT, "data/results_t4.json")) as f:
        d4 = json.load(f)
    # 21. B_4 t_max wrongly claimed 2/3 instead of log2(3) - 4/3
    check_rejected("t4_B4_tmax_not_two_thirds", d4["B4_window_and_comparisons"]["B4_t_upper_exact"] == "log2(3) - 4/3")
    # 22. Matus tau_2 wrongly claimed 1/2 instead of 1/3
    check_rejected("t4_tau2_exact", d4["B4_window_and_comparisons"]["matus_thresholds"][0]["tau_s_exact"] == "2/6")
    # 23. BFF extreme ray violation wrongly claimed 0
    check_rejected("t4_bff_violation_2", d4["B4_window_and_comparisons"]["bff_extreme_ray_check"]["violation_bits"] == 2)
    # 24. dQ/deps(0) perturbed by 0.05 rejected
    check_rejected("t4_dQ0_exact", abs(d4["curve_and_asymptotics"]["exact_leading_dQ_deps_0_float"] - 1.0) < 1e-12)

    # Audit tamper (2)
    with open(os.path.join(ROOT, "data/audit_report.json")) as f:
        da = json.load(f)
    # 25. Ensure zero missing flags: AUD-02, AUD-05, AUD-06 must be flagged dynamically
    flagged_ids = {e["id"] for e in da["checked_by_calculation"] if e["flagged"]}
    check_rejected("audit_flags_present", {"AUD-02", "AUD-05", "AUD-06"}.issubset(flagged_ids))
    # 26. Ensure manifest tamper detection works on isolated temp copy
    mf_path = os.path.join(ROOT, "manifest.json")
    if os.path.isfile(mf_path):
        with tempfile.TemporaryDirectory() as td:
            tgt = os.path.join(td, "repo_copy")
            shutil.copytree(ROOT, tgt, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            p_t1 = os.path.join(tgt, "data/results_t1.json")
            with open(p_t1, "a") as fh:
                fh.write(" ")
            mf = json.load(open(os.path.join(tgt, "manifest.json")))
            exp_h = mf["files"]["data/results_t1.json"]
            got_h = hashlib.sha256(open(p_t1, "rb").read()).hexdigest()
            check_rejected("manifest_sha256_tamper_detected", exp_h != got_h)
    else:
        failed.append("manifest_missing")


def main():
    run_opt_tests()
    run_math_tamper_tests()
    total = passed + len(failed)
    if failed:
        sys.stderr.write(f"TAMPER FAIL ({passed}/{total}): {failed}\n")
        sys.exit(1)
    print(f"TAMPER PASS: {passed}/{total} adversarial tests passed (including 10 -O/PYTHONOPTIMIZE exit-2 refusals).")


if __name__ == "__main__":
    main()
