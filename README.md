# PC-2304: Explicit Balanced 12-Party Family, Tight-Slice 9-/10-Party Families & $\Gamma_4$ Rigidity, and Obstructions to $N=8$

Partial result for OpenRSI Physics Commons problem **`PC-2304`** (`PC-002304`, *Polyhedrality of the multipartite quantum entropy cone for four or more parties*).

> **Honest Scope:** The general polyhedrality question for $K_N$ remains **open** for $4 \le N \le 8$. Nonpolyhedrality for $N \ge 9$ was already proved by Bo Chen (`#11230`, `PCR-11230`, 2026-12-28), improving Denis Titov (`#3102`, `PCR-3102`, 2026-12-18, $N \ge 16$) and Xuyang Peng (`hexagon:2612.02058v1`, $N \ge 20$). This repository delivers complementary explicit balanced inequalities, rigidity results, quantitative $N=8$ obstructions, and a dynamic primary-source literature/API audit.

## Headline Results

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`)** — Lowers Peng's explicit balanced infinite family (Theorems 1 & 3 and Proposition 5 of `2612.02058v1`) from $m \ge 20$ to **$m \ge 12$** unconditionally on **all of $K_{12}$** (zero gaps, no $u_j=0$ slice):
   - $\Lambda_s^{(12)}(h) = M_{s-1}(f_h) + C_{12}(s)\, e_{12}(h) \ge 0$ on all of $K_{12}$, with $C_{12}(s) = 3s(3s^2 + 2s - 2)$ and exact cancellation of all 12 single-party increments $u_j$.
   - Explicit 3D balanced map $T_{12}(h) = (P(f_h)+Q(f_h)+e_{12}(h), D(f_h), R(f_h))$ whose closed image in $\mathbb{R}^3$ is full-dimensional with non-exposed extreme ray $\mathbb{R}_{\ge 0}(0,0,1)$.
   - Strict basic-cone separation $\Lambda_2^{(12)}(L_{12} v_*) = -1$ and exact irredundancy modulo $B_{12}$ via $f_t = (2t+1)v_* + 2u_{ac} + (t^2-\tfrac{1}{2})u_{bc}$ giving $\Lambda_{j+1}^{(12)}(L_{12} f_t) = (j-t)^2 - \tfrac{1}{2}$.
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`)** — Explicit balanced defect functionals $e_{10}, e_9$ with $u_j \ge -\tfrac{1}{2}e_9(h)$ on $B_9$, $|\hat{h}(S) - f_h(\ell(S))| \le e_9(h)$ across all 511 nonempty subsets, explicit rational polynomials $C_{10}(s) = 16217316(30s^3+21s^2-17s-3)$ and $C_9(s) = 95406732(30s^3+21s^2-17s-3)$ on the zero-increment slices $K_{10}^{(0)}, K_9^{(0)}$ (using Chen `#11230`'s partial-transpose filter $H_{AB} = P^{\Gamma_A}/c$), and exact HJPW + Holevo + Araki–Lieb + Schur-product $\Gamma_4$ rigidity for exact finite-dimensional states on $K_9^{(0)}$ with $e_9 = 0$.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`)** — Four quantitative obstructions to reducing $N=9 \to N=8$: two-qubit Werner state ($p_* \approx 0.747613833446358$ in 80-dps Arb, NPT, $2\bar S = 2$), BB84/QFT approximate-classicality family $\sigma_D$ ($D=2\ldots 64$ and $2^{1000}$, asymptotic jump/$t \to 1/2$), unilateral-merge involutions on $f_\varepsilon$ plus non-simultaneous 2-marginal projection growth $1 + (d-1)\varepsilon(1-\varepsilon)$, and non-classical $d$-register state ($S(d_1\mid d_2) \approx 0.210402087766277$) plus isotropic $\mathbb{C}^3 \otimes \mathbb{C}^3$ check.
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`)** — Exact 80-dps asymptotics of $f_\varepsilon$ ($P \equiv 0$, $Q'(0) = 1$, $x/y \to 0$), exact $B_4$ window $f_0 + t u \in B_4 \iff t \in [0, \log_2 3 - 4/3]$ (binding at $I(c:d)=0$), Matúš thresholds $\tau_s = 2/(3s)$ (entering $B_4$ at $s \ge 3$), and Berta–Fanizza–Fraser (`2612.02554v1`) eq. (2) check ($2$-bit violation on the extreme ray of $\Sigma_5$; zero violation on $f_0 + 0.1 u$ with trivial $X$).
5. **Dynamic Literature & Card Audit (`scripts/audit_literature.py`, `data/audit_report.json`)** — Zero hardcoded booleans; flags Peng Prop. 5 PDF text-extraction fraction mangling, duplicate `arXiv:2312.04074` in card sources, stale `PC-002304.json` API record omitting accepted `PCR-11230`, and explicit scoping relative to Chen `#11230`.

## Repository Layout

- `proof.md` — Self-contained mathematical proofs of Theorems 1–4 and scoping notes.
- `scripts/prove_theorem_{1,2,3,4}.py` — SymPy 1.14.0 + `python-flint` 80-dps Arb + NumPy verification scripts.
- `scripts/audit_literature.py` — Dynamic `checked_by_calculation` audit script (optional `PC2304_PRIVATE_PDFS` local hash check; no PDFs redistributed).
- `scripts/test_tamper.py` — 36-test adversarial tamper suite (including `-O` / `PYTHONOPTIMIZE=1` exit-2 refusal on all scripts and manifest SHA-256 tamper detection).
- `cpp/crosscheck.cpp` — Zero-dependency ISO C++17 independent cross-check (`-std=c++17 -O2 -Wall -Wextra -Werror`).
- `data/*.json` — Deterministic machine-readable outputs verified across double runs and fresh remote clean clone.
- `verify.sh` — Single-command verification harness.
- `manifest.json` — SHA-256 manifest of all tracked repository files (excluding `manifest.json` itself).
- `log.md`, `trace/events.jsonl` — Chronological provenance log (`pc-trace/1`, redacted).
- `CITATION.cff`, `LICENSE` — CC BY 4.0 (text/data) and Apache-2.0 (code).

## Reproduction

```bash
./verify.sh
```

No private PDFs, `.tex` sources, or official audit/answer-key files are included.

## Earlier Work & Attribution

- X. Peng (`hexagon:2612.02058v1`), D. Titov (`PC-2304` `#3102`), B. Chen (`PC-2304` `#11230`), M. Berta, M. Fanizza, and T. C. Fraser (`hexagon:2612.02554v1`), A. Barez (`hexagon:2612.06922v1`), M. Fanizza (`arXiv:2612.06097`), Z. Sun (`arXiv:2612.03820`), B. Collins (`arXiv:2609.25726`), M. Drescher & O. Fawzi (`arXiv:1312.7642`), P. Hayden, R. Jozsa, D. Petz, & A. Winter (`quant-ph/0304007`), plus the card sources listed in `proof.md`.
