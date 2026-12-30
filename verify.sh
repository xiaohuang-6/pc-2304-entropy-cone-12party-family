#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== [1/6] Checking Python optimization refusal (-O and PYTHONOPTIMIZE=1 -> exit 2) ==="
for sc in scripts/prove_theorem_1.py scripts/prove_theorem_2.py scripts/prove_theorem_3.py scripts/prove_theorem_4.py scripts/audit_literature.py scripts/test_tamper.py; do
  set +e
  python3 -O "$sc" >/dev/null 2>&1; rc1=$?
  PYTHONOPTIMIZE=1 python3 "$sc" >/dev/null 2>&1; rc2=$?
  set -e
  if [ "$rc1" -ne 2 ] || [ "$rc2" -ne 2 ]; then
    echo "FAIL: $sc did not exit 2 under -O ($rc1) / PYTHONOPTIMIZE=1 ($rc2)" >&2
    exit 1
  fi
done
echo "PASS: All 6 scripts refuse -O and PYTHONOPTIMIZE=1 with literal exit 2."

echo "=== [2/6] Running Theorems 1-4 and dynamic literature audit ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/audit_literature.py

echo "=== [3/6] Compiling and running zero-warning ISO C++17 cross-check ==="
CPP_BIN="$(mktemp /tmp/pc2304_crosscheck.XXXXXX)"
trap 'rm -f "$CPP_BIN"' EXIT
CXX="${CXX:-g++}"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o "$CPP_BIN"
"$CPP_BIN"

python3 -B - <<'PY'
import json
t1 = json.load(open("data/results_t1.json"))
t2 = json.load(open("data/results_t2.json"))
t3 = json.load(open("data/results_t3.json"))
t4 = json.load(open("data/results_t4.json"))
cc = json.load(open("data/cpp_crosscheck.json"))

checks = [
    ("T1_C12_s2", float(t1["algebra"]["s_table_2_to_20"][0]["C_12_exact"]), float(cc["T1"]["C_12_s2"])),
    ("T1_C12_s10", float(t1["algebra"]["s_table_2_to_20"][8]["C_12_exact"]), float(cc["T1"]["C_12_s10"])),
    ("T1_M1_vstar", float(t1["algebra"]["M1_v_star_separation"]), float(cc["T1"]["M1_vstar"])),
    ("T2_e9_ghz9", float(t2["defect_and_constants"]["e9_ghz9"]), float(cc["T2"]["e9_ghz9"])),
    ("T2_e10_ghz10", float(t2["defect_and_constants"]["e10_ghz10"]), float(cc["T2"]["e10_ghz10"])),
    ("T3_p_star", float(t3["obstruction_1_werner"]["p_star_float"]), float(cc["T3"]["werner_p_star"])),
    ("T3_ppt_min", float(t3["obstruction_1_werner"]["ppt_min_eig_float"]), float(cc["T3"]["werner_ppt_min"])),
    ("T3_bb84_D64", float(t3["obstruction_2_bb84_qft"]["D_table"][-1]["S_ab_jump_mixed_t1"]), float(cc["T3"]["bb84_D64_ratio"])),
    ("T3_Sd1d2", float(t3["obstruction_4_nonclassical_d_and_isotropic"]["S_d1_given_d2_float"]), float(cc["T3"]["S_d1_given_d2"])),
    ("T3_nonsimul_d8", float(t3["obstruction_3_merges_and_non_simul"]["non_simul_2marginal_growth"][-1]["norm_TrCp"]), float(cc["T3"]["non_simul_d8_norm"])),
    ("T3_sym_inv0", float(t3["obstruction_3_merges_and_non_simul"]["involution_ad_merge"]["H_x1_given_x2_sym_eps0"]), float(cc["T3"]["sym_inv_eps0"])),
    ("T4_dQ0", float(t4["curve_and_asymptotics"]["exact_leading_dQ_deps_0_float"]), float(cc["T4"]["dQ_deps_0_exact"])),
    ("T4_bff_excess", float(t4["B4_window_and_comparisons"]["bff_extreme_ray_check"]["violation_bits"]), float(cc["T4"]["bff_excess_bits"])),
]
# Exact string check for huge integer polynomials C_10, C_9
assert t2["defect_and_constants"]["C_10_at_s2"] == cc["T2"]["C_10_s2"], "C_10(2) mismatch"
assert t2["defect_and_constants"]["C_10_at_s10"] == cc["T2"]["C_10_s10"], "C_10(10) mismatch"
assert t2["defect_and_constants"]["C_9_at_s2"] == cc["T2"]["C_9_s2"], "C_9(2) mismatch"
assert t2["defect_and_constants"]["C_9_at_s10"] == cc["T2"]["C_9_s10"], "C_9(10) mismatch"

max_err = 0.0
for name, pyv, ccv in checks:
    err = abs(pyv - ccv)
    max_err = max(max_err, err)
    assert err < 1e-11, f"Cross-check mismatch {name}: py={pyv} vs cpp={ccv} (err={err})"
print(f"CPP/PY CROSS-CHECK PASS: exact C10/C9 integers + max float diff = {max_err:.3e}")
PY

echo "=== [4/6] Checking manifest.json SHA-256 ==="
if [ -f manifest.json ]; then
  python3 -B - <<'PY'
import hashlib, json, os
mf = json.load(open("manifest.json"))
for rel, exp in sorted(mf["files"].items()):
    assert os.path.isfile(rel), f"Missing file in manifest: {rel}"
    got = hashlib.sha256(open(rel, "rb").read()).hexdigest()
    assert got == exp, f"SHA-256 mismatch for {rel}: {got} != {exp}"
print(f"MANIFEST PASS: {len(mf['files'])} files verified.")
PY
else
  echo "SKIP: manifest.json not yet generated."
fi

echo "=== [5/6] Running adversarial tamper suite ==="
python3 -B scripts/test_tamper.py

echo "=== [6/6] Hygiene checks (PYC_COUNT, LEAK_HITS) ==="
PYC_COUNT=$(find . -maxdepth 4 \( -name '*.pyc' -o -name '__pycache__' \) | wc -l)
LEAK_HITS=$(grep -rnE '/pscratch/|/global/homes/|gho_|ghp_|github_pat_|AKIA|PRIVATE KEY' --exclude-dir=.git --exclude='verify.sh' . | wc -l || true)
echo "PYC_COUNT=$PYC_COUNT"
echo "LEAK_HITS=$LEAK_HITS"
test "$PYC_COUNT" -eq 0
test "$LEAK_HITS" -eq 0
echo "ALL VERIFICATION GATES PASSED."
