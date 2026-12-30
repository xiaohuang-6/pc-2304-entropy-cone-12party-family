# Development & Verification Log — PC-2304

Chronological record of literature auditing, visual PDF checks, mathematical bugs caught, dead ends abandoned, and Slurm compute-node verification runs.

## 2026-12-29 — Literature Audit & Visual PDF Inspection
- Audited `OpenRSI-Foundation/physics-commons` (`--state all`) for `PC-2304`: credited prior accepted solutions **Denis Titov (`#3102`, `PCR-3102`, $N \ge 16$, 2026-12-18)** and **Bo Chen (`#11230`, `PCR-11230`, $N \ge 9$, 2026-12-28)**.
- Flagged two live card/API discrepancies: `data/records/PC-002304.json` omits accepted `PCR-11230` (stale relative to live HTML `/commons/p/PC-002304/`), and `arXiv:2312.04074` is duplicated in the card `sources` list. Identified `arXiv:1609.01287` as Rangamani & Takayanagi (2017) and the Inspire PDF as Marolf, Rota & Wien (2017) (`arXiv:1705.10736`).
- Downloaded 15 primary PDFs outside the repository (none redistributed) and visually inspected rendered Ghostscript PNGs (`peng_p6`, `peng_p7`, `peng_p9`, `peng_p10`, `bff_p2`, `hhr_p5`, `hhr_p6`).
- **Trap caught via PNG inspection (`AUD-02`):** Ghostscript `txtwrite` mangled Peng Proposition 5's fraction $t^2 - \frac{1}{2}$ into `(t^2-1)/2` and $(j-t)^2 - \frac{1}{2}$ into `(j-t)^2 - 1`. Verified exact printed values on `peng_p7.png`.

## 2026-12-29 — Abandoned $N=8$ Reduction Attempts
1. Dropping $U$ (`X, Y` only): fails on Werner state at $p_* \approx 0.747613833446358$ (NPT, $2\bar{S} = 2$) and hits the open 2-marginal simultaneous typicality problem (`1312.7642` §VI.C; 3-marginal fails per `2609.25726`).
2. Dropping $d^+$: blocked by non-classical $d$-register state with $S(d_1\mid d_2) \approx 0.210402087766277 > 0$.
3. Merging $(ad)^+$ or $(bc)^+$: equiprobable atom swaps preserve all 15 marginals while yielding $H(x_1\mid x_2) = 2/3$ (deterministic) or $0.874185$ (symmetrized).
4. Replacing $V^\pm$ by $b^\pm c^\pm$ with approximate classicality: BB84/QFT family $\sigma_D$ gives $I(b^-:b^+\mid V^-) \sim t/\log_2 D \to 0$ yet post-selection jump $\sim t/2$.
5. Unconditional $\Lambda_s^{(10)}/\Lambda_s^{(9)}$ on all of $K_{10}/K_9$: restricted honestly to zero-increment slices $K_{10}^{(0)}/K_9^{(0)}$; Theorem 1's $\Lambda_s^{(12)}$ holds unconditionally on all of $K_{12}$.

## 2026-12-29 — Pre-Run Mathematical Audit & Bugs Caught
- **Theorem 1:** Caught `I_int = h_hat(U+X) + h_hat(U-Y) - h_hat(Q_int)` (was erroneously written with `Omega_12` instead of `Q_int = Omega_12 \ {V+, V-}`); tightened Lemma 9 application from once-per-step (`O(s^4)`) to once-per-row (`O(s^3)`), yielding exact `C_12(s) = 3s(3s^2 + 2s - 2)` and 14-bracket `e_12` (`c_e12 = 120 * c_unif`). Added explicit 3-packet random-contraction chain check (`chain3_max_ratio = 0.249070`).
- **Theorem 2:** Tightened $\Gamma_4$ rigidity proof at $e_9 = 0$ on $K_9^{(0)}$ using Holevo + Araki–Lieb + $S(XY) = S(UXY)$ + $S(Y, X\setminus\{x^+\}) \le F$ + Uhlmann Schur-product majorization.
- **Theorem 3:** Distinguished deterministic coupling ($2/3$) from symmetrized coupling ($1/3 + (2/3)H_2(3/4) = 0.874185416306$) for the $f_\varepsilon$ involutions, and noted that each involution swaps equiprobable atoms (preserving all 15 marginals).
- **Theorem 4:** Added `sp.simplify(Q_sym - Q_clean) == 0` exact verification.

## 2026-12-29 / 2026-12-30 — Slurm Compute-Node Runs
- **Job `64173145` (`pc2304_run1`, packed in `dbgPackA = 64173459`, `nid004698`, `RC=1`):** Caught SymPy `sp.sympify` assumption mismatch in `prove_theorem_1.py:151`. Proactive check also caught exact constants `e_9(Bell(U,a+)) = 12`, `e_10(GHZ_10) = 34`, `e_10(Bell(U+,a+)) = 6`, and `chain3` active-space factor.
- **Job `64173674` (`pc2304_run2`, packed in `dbgPackC = 64173711`, `nid004360`, `RC=1`):** `verify_exact_algebra()` passed; caught `r3_ac|0` and `r4_bd|0` exact rank on `{0000,0011,0101,1010}` being `log2(3) = 1.584962500721156` instead of `2.0`.
- **Job `64183649` (`pc2304_run3`, packed in `dbgPackF = 64184260`, `nid004142`, `RC=1`):** `audit_literature.py` passed (`calc=9, flagged=4, manual=15`). Caught all 5 remaining items at once: `float()` needed for `flint.arb.__format__` in T1/T3; spectator transpose convention in T2 eq. (15) (now verifying **both** `D^{T_A} -> R` and `D^T -> R^{T_L}` to `1.41e-16` across 32 trials / 24 NPT); exact `B_4` upper bound `t_max = log2(3) - 4/3 = 0.251629167387823` binding at `I(c:d) = 0` in T4 (not `2/3` — proving Matúš enters `B_4` precisely at `s >= 3`); and unused `log2_safe` in `cpp/crosscheck.cpp`.
- **Job `64184951` (`pc2304_run4`, packed in `dbgPackG = 64186634`, `nid004191`, `RC=0`):** Full clean sweep in 29s with empty stderr, zero C++17 warnings (`-std=c++17 -O2 -Wall -Wextra -Werror`), `OPT_REFUSE=PASS`, `DOUBLE_RUN_DETERMINISM=PASS`, and exact cross-check agreement (integer polynomials `C_10`, `C_9` exact; floats to 15 digits).
- **Post-run audit refinement (`AUD-09`):** `AUD-09` flagged our earlier mental estimate `p_* = 0.7476140178161174` (`|S(XY)-1| = 5.09e-7`); updated `AUD-09` to check the exact 80-dps Arb/C++17 root `0.7476138334463576`. Final `clean-clone` double-run gate verified in `slurm/gate_clean.sbatch`.
