// Zero-dependency ISO C++17 independent cross-check for PC-2304 (Theorems 1-4).
// Compile with: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o <bin>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using cd = std::complex<double>;

double h2(double p) {
    if (p <= 0.0 || p >= 1.0) return 0.0;
    return -(p * std::log2(p) + (1.0 - p) * std::log2(1.0 - p));
}

double H_probs(const std::vector<double>& ps) {
    double s = 0.0;
    for (double p : ps) {
        if (p > 0.0) s -= p * std::log2(p);
    }
    return s;
}

// 4-label mutual info helpers using bitmask a=1, b=2, c=4, d=8
double eval_M_4(const std::array<double, 16>& f, int t) {
    auto I = [&](int A, int B, int C) {
        return f[A | C] + f[B | C] - f[C] - f[A | B | C];
    };
    const int a = 1, b = 2, c = 4, d = 8;
    double D = I(a, b, 0) - I(a, b, d) - I(c, d, 0);
    double P = I(a, b, c);
    double Q = I(a, c, b);
    double R = I(b, c, a);
    return -static_cast<double>(t) * D
           + 0.5 * static_cast<double>(t * (t + 3)) * P
           + 0.5 * static_cast<double>(t * (t + 1)) * Q
           + R;
}

// Exact integer polynomial C_12(s) = 3s(3s^2 + 2s - 2)
int64_t C12_int(int64_t s) {
    return 3 * s * (3 * s * s + 2 * s - 2);
}

// Exact Table 1 row-weight sum * s
double table1_row_weight_times_s(int s) {
    double alpha = 0.5 * (s + 1);
    double beta = 0.5 * (s - 1);
    double u = 1.0 / s;
    double z = 1.0 - u;
    double w = static_cast<double>((s - 1) * (s - 2)) / s;
    double sum_lam = (alpha - u) + u + z + z + w + beta + 1.0 + s + z + z;
    return s * sum_lam;
}

// 12-party label masks: a+,b+,c+,d+, a-,b-,c-,d-, U+,U-, V+,V-
constexpr std::array<int, 12> LBL12 = {
    1, 2, 4, 8,
    1, 2, 4, 8,
    15, 15, 6, 6
};

int label_mask_12(int m) {
    int out = 0;
    for (int i = 0; i < 12; ++i) {
        if ((m >> i) & 1) out |= LBL12[i];
    }
    return out;
}

void add_hat_to_h(std::map<int, double>& out, int K, double c, int n_parties) {
    if (K == 0 || c == 0.0) return;
    int full = (1 << n_parties) - 1;
    out[K] += c;
    for (int j = 0; j < n_parties; ++j) {
        if ((K >> j) & 1) {
            out[full] -= c;
            out[full ^ (1 << j)] += c;
        }
    }
}

bool check_balanced_map(const std::map<int, double>& hmap, int n_parties, double& max_imbal) {
    max_imbal = 0.0;
    for (int j = 0; j < n_parties; ++j) {
        double tot = 0.0;
        for (const auto& kv : hmap) {
            if ((kv.first >> j) & 1) tot += kv.second;
        }
        max_imbal = std::max(max_imbal, std::abs(tot));
    }
    return max_imbal < 1e-10;
}

// Matrix utilities for small complex matrices (row-major)
using Mat = std::vector<cd>;

Mat mat_mul(const Mat& A, const Mat& B, int n) {
    Mat C(static_cast<size_t>(n * n), cd(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            cd aik = A[static_cast<size_t>(i * n + k)];
            for (int j = 0; j < n; ++j) {
                C[static_cast<size_t>(i * n + j)] += aik * B[static_cast<size_t>(k * n + j)];
            }
        }
    }
    return C;
}

Mat mat_adj(const Mat& A, int n) {
    Mat B(static_cast<size_t>(n * n), cd(0.0, 0.0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            B[static_cast<size_t>(j * n + i)] = std::conj(A[static_cast<size_t>(i * n + j)]);
    return B;
}

Mat mat_trans(const Mat& A, int n) {
    Mat B(static_cast<size_t>(n * n), cd(0.0, 0.0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            B[static_cast<size_t>(j * n + i)] = A[static_cast<size_t>(i * n + j)];
    return B;
}

Mat ptrans_A(const Mat& M, int dA, int dB) {
    int N = dA * dB;
    Mat out(static_cast<size_t>(N * N), cd(0.0, 0.0));
    for (int a = 0; a < dA; ++a)
        for (int b = 0; b < dB; ++b)
            for (int ap = 0; ap < dA; ++ap)
                for (int bp = 0; bp < dB; ++bp) {
                    int r1 = a * dB + b, c1 = ap * dB + bp;
                    int r2 = ap * dB + b, c2 = a * dB + bp;
                    out[static_cast<size_t>(r2 * N + c2)] = M[static_cast<size_t>(r1 * N + c1)];
                }
    return out;
}

Mat ptr_A(const Mat& M, int dA, int dB) {
    int N = dA * dB;
    Mat out(static_cast<size_t>(dB * dB), cd(0.0, 0.0));
    for (int a = 0; a < dA; ++a)
        for (int b = 0; b < dB; ++b)
            for (int bp = 0; bp < dB; ++bp)
                out[static_cast<size_t>(b * dB + bp)] += M[static_cast<size_t>((a * dB + b) * N + (a * dB + bp))];
    return out;
}

double frob_norm(const Mat& A) {
    double s = 0.0;
    for (const auto& x : A) s += std::norm(x);
    return std::sqrt(s);
}

struct Step1Const {
    int64_t p_blk, q_blk, v1, g1, c_sub, c_B_low, c_Z_low, c_gap, c_unif, c_e12, c_f;
};

Step1Const compute_step1(int64_t p_blk, int64_t q_blk, int64_t gf, bool has_purif) {
    int64_t v1 = p_blk * q_blk;
    int64_t g1 = gf * (v1 - 1);
    int64_t c_B_tot = g1 + 1;
    int64_t c_base = g1 + 2;
    int64_t c_sub = c_base + (p_blk - 1) * (1 + 4 * g1);
    int64_t c_cond = c_sub + 1;
    int64_t c_B_low = c_B_tot + (v1 - p_blk) * (1 + 4 * g1);
    int64_t c_Z_low = c_B_low + c_cond;
    int64_t c_gap = 0;
    if (has_purif) {
        int64_t c_Xk_YE = c_sub + p_blk * (1 + 3 * g1);
        int64_t c_GYE = c_Xk_YE + ((q_blk - 2) * p_blk - 1) * (1 + g1);
        c_gap = c_GYE + ((q_blk - 1) * p_blk) * (1 + g1);
    } else {
        int64_t c_Xk_Y = c_sub + c_Z_low + 1;
        int64_t c_GY = c_Xk_Y + ((q_blk - 2) * p_blk - 1) * (1 + g1);
        c_gap = c_GY + ((q_blk - 1) * p_blk) * (1 + g1);
    }
    int64_t c_unif = std::max(c_sub, c_Z_low) + 11 * c_gap;
    return {p_blk, q_blk, v1, g1, c_sub, c_B_low, c_Z_low, c_gap, c_unif, 120 * c_unif, 9 * c_unif};
}

double bff_excess_ray() {
    // 6 parties A=1,B=2,C=4,D=8,X=16,Y=32
    auto h = [](int m) -> double {
        int pc = 0;
        for (int i = 0; i < 6; ++i) pc += (m >> i) & 1;
        if (pc > 3) { m = 63 ^ m; pc = 6 - pc; }
        if (pc == 0) return 0.0;
        if (pc == 1) return 3.0;
        if (pc == 2) return (m == (16 | 32)) ? 6.0 : 4.0;
        return (m == (1 | 4 | 16) || m == (2 | 8 | 32)) ? 3.0 : 5.0;
    };
    auto I = [&](int u, int v, int w) { return h(u | w) + h(v | w) - h(w) - h(u | v | w); };
    const int A = 1, B = 2, C = 4, D = 8, X = 16, Y = 32;
    double z = I(A | B, C | D, 0);
    double r = I(B, C, 0);
    double s = I(A, D, 0);
    double rhs = I(X, Y, 0) + I(A, B, C) + I(A, B, D)
                 + I(X, D | Y, B) + I(Y, C | X, A)
                 + 3.0 * I(B, A | C, X) + I(A, B | D, Y)
                 + 3.0 * I(D, A | C, B) + I(C, B | D, A)
                 + 12.0 * ((z - r) + (z - s)) - 6.0 * std::abs(r - s);
    return (r + s - z) - rhs;
}

}  // namespace

int main() {
    // --- T1: C_12(s), balance/restriction of L_s^(12) (s=2..10), Prop 5 grid (t,j=1..20) ---
    double t1_rw_err = 0.0;
    double t1_max_imbal = 0.0;
    double t1_max_restr = 0.0;
    const int FULL12 = 4095;
    const int X12 = 1 | 2 | 4 | 8;
    const int Y12 = 16 | 32 | 64 | 128;
    const int UP = 256, UM = 512, VP = 1024, VM = 2048;
    const int QINT = FULL12 ^ (VP | VM);
    const int QBC = VP | VM | 2 | 4 | 32 | 64;

    for (int s = 2; s <= 10; ++s) {
        double rw = table1_row_weight_times_s(s);
        double rw_exp = static_cast<double>(3 * s * s + 2 * s - 2);
        t1_rw_err = std::max(t1_rw_err, std::abs(rw - rw_exp));

        std::map<int, double> hm;
        int t = s - 1;
        auto addI = [&](int A, int B, int C, double w) {
            add_hat_to_h(hm, A | C, w, 12);
            add_hat_to_h(hm, B | C, w, 12);
            add_hat_to_h(hm, C, -w, 12);
            add_hat_to_h(hm, A | B | C, -w, 12);
        };
        addI(16, 32, 0, -t);
        addI(16, 32, 128, t);
        addI(64, 128, 0, t);
        addI(16, 32, 64, 0.5 * t * (t + 3));
        addI(16, 64, 32, 0.5 * t * (t + 1));
        addI(32, 64, 16, 1.0);

        double ms = 2 * s - 1;
        double wi = ms * 3 * s;
        double wj = ms * (s - 1);
        double wt = ms * 4 * s;
        add_hat_to_h(hm, UP | X12, wi, 12);
        add_hat_to_h(hm, UM | Y12, wi, 12);
        add_hat_to_h(hm, QINT, -wi, 12);
        add_hat_to_h(hm, Y12, -wi, 12);
        add_hat_to_h(hm, VP | 2 | 4, wj, 12);
        add_hat_to_h(hm, VM | 32 | 64, wj, 12);
        add_hat_to_h(hm, QBC, -wj, 12);
        add_hat_to_h(hm, 32 | 64, -wj, 12);
        add_hat_to_h(hm, Y12, wt, 12);
        add_hat_to_h(hm, X12 | Y12, -wt, 12);

        for (int x = 0; x < 4; ++x) {
            int nx = (x == 0 || x == 3) ? 4 : 4 * s;
            double cxp = ms * nx;
            double cxm = ms * (nx - 1);
            int xp = 1 << x, xm = 1 << (x + 4);
            add_hat_to_h(hm, xp | xm, cxp + cxm, 12);
            add_hat_to_h(hm, xm, -cxp, 12);
            add_hat_to_h(hm, xp, -cxm, 12);
        }
        double gi = 3.0 * s * rw_exp;
        double gj = (s - 1.0) * rw_exp;
        add_hat_to_h(hm, UP | X12, gi, 12);
        add_hat_to_h(hm, UP, -gi, 12);
        add_hat_to_h(hm, UM | Y12, gi, 12);
        add_hat_to_h(hm, UM, -gi, 12);
        add_hat_to_h(hm, UP | UM, gi, 12);
        add_hat_to_h(hm, QINT, -gi, 12);
        add_hat_to_h(hm, VP | 2 | 4, gj, 12);
        add_hat_to_h(hm, VP, -gj, 12);
        add_hat_to_h(hm, VM | 32 | 64, gj, 12);
        add_hat_to_h(hm, VM, -gj, 12);
        add_hat_to_h(hm, VP | VM, gj, 12);
        add_hat_to_h(hm, QBC, -gj, 12);

        double imb = 0.0;
        assert(check_balanced_map(hm, 12, imb));
        t1_max_imbal = std::max(t1_max_imbal, imb);

        for (int B = 1; B < 16; ++B) {
            std::array<double, 16> f{};
            f[B] = 1.0;
            double lhs = 0.0;
            for (const auto& kv : hm) {
                if (label_mask_12(kv.first) == B) lhs += kv.second;
            }
            double rhs = eval_M_4(f, s - 1);
            t1_max_restr = std::max(t1_max_restr, std::abs(lhs - rhs));
        }
    }

    // Prop 5 irredundancy grid t, j in 1..20 + M_1(v_*) = -1
    std::array<double, 16> vstar{};
    for (int m = 1; m < 16; ++m) {
        int pc = __builtin_popcount(m);
        vstar[m] = (pc == 1) ? 2.0 : ((pc == 2) ? ((m == 12) ? 4.0 : 3.0) : 4.0);
    }
    double m1_vs = eval_M_4(vstar, 1);
    double t1_irred_err = 0.0;
    for (int tv = 1; tv <= 20; ++tv) {
        std::array<double, 16> ft{};
        for (int m = 1; m < 16; ++m) {
            double uac = (m & (1 | 4)) ? 1.0 : 0.0;
            double ubc = (m & (2 | 4)) ? 1.0 : 0.0;
            ft[m] = (2 * tv + 1) * vstar[m] + 2.0 * uac + (tv * tv - 0.5) * ubc;
        }
        for (int jv = 1; jv <= 20; ++jv) {
            double exp_v = (jv - tv) * (jv - tv) - 0.5;
            t1_irred_err = std::max(t1_irred_err, std::abs(eval_M_4(ft, jv) - exp_v));
        }
    }
    assert(t1_rw_err < 1e-12 && t1_max_imbal < 1e-10 && t1_max_restr < 1e-10 && t1_irred_err < 1e-11 && std::abs(m1_vs + 1.0) < 1e-12);

    // --- T2: e_9, e_10 balance/GHZ/Bell, C_10(s), C_9(s), eq. (15) complex PT identity, antisym projector ---
    std::map<int, double> e9m;
    const int F9 = 511, X9 = 15, Y9 = 240, U9 = 256;
    add_hat_to_h(e9m, F9, 1.0, 9);
    add_hat_to_h(e9m, U9, -1.0, 9);
    for (int x = 0; x < 4; ++x) {
        add_hat_to_h(e9m, F9, 1.0, 9);
        add_hat_to_h(e9m, X9 ^ (1 << x), -1.0, 9);
        add_hat_to_h(e9m, F9, 1.0, 9);
        add_hat_to_h(e9m, Y9 ^ (1 << (x + 4)), -1.0, 9);
        int xp = 1 << x, xm = 1 << (x + 4);
        add_hat_to_h(e9m, xp | xm, 2.0, 9);
        add_hat_to_h(e9m, xp, -1.0, 9);
        add_hat_to_h(e9m, xm, -1.0, 9);
    }
    double e9_imb = 0.0;
    assert(check_balanced_map(e9m, 9, e9_imb));
    double e9_ghz = 0.0, e9_bell = 0.0;
    for (const auto& kv : e9m) {
        if (kv.first > 0 && kv.first < F9) e9_ghz += kv.second;
        int c = ((kv.first >> 8) & 1) + (kv.first & 1);
        if (c == 1) e9_bell += kv.second;
    }
    assert(std::abs(e9_ghz - 55.0) < 1e-12 && std::abs(e9_bell - 12.0) < 1e-12);

    std::map<int, double> e10m;
    const int F10 = 1023, UP10 = 256, UM10 = 512;
    add_hat_to_h(e10m, F10, 1.0, 10); add_hat_to_h(e10m, UP10, -1.0, 10);
    add_hat_to_h(e10m, F10, 1.0, 10); add_hat_to_h(e10m, UM10, -1.0, 10);
    add_hat_to_h(e10m, F10, 1.0, 10); add_hat_to_h(e10m, X9, -1.0, 10);
    add_hat_to_h(e10m, F10, 1.0, 10); add_hat_to_h(e10m, Y9, -1.0, 10);
    for (int x = 0; x < 4; ++x) {
        int xp = 1 << x, xm = 1 << (x + 4);
        add_hat_to_h(e10m, xp | xm, 2.0, 10);
        add_hat_to_h(e10m, xp, -1.0, 10);
        add_hat_to_h(e10m, xm, -1.0, 10);
    }
    double e10_imb = 0.0;
    assert(check_balanced_map(e10m, 10, e10_imb));
    double e10_ghz = 0.0, e10_bell = 0.0;
    for (const auto& kv : e10m) {
        if (kv.first > 0 && kv.first < F10) e10_ghz += kv.second;
        int c = ((kv.first >> 8) & 1) + (kv.first & 1);
        if (c == 1) e10_bell += kv.second;
    }
    assert(std::abs(e10_ghz - 34.0) < 1e-12 && std::abs(e10_bell - 6.0) < 1e-12);

    Step1Const st10 = compute_step1(17, 7, 1, true);
    Step1Const st9 = compute_step1(16, 7, 3, false);
    auto C_from_step = [](const Step1Const& st, int64_t s) -> int64_t {
        return C12_int(s) * st.c_e12 + 4 * (s * s + 3 * s - 3) * st.c_f;
    };
    int64_t C10_s2 = C_from_step(st10, 2);
    int64_t C9_s2 = C_from_step(st9, 2);
    int64_t C10_s10 = C_from_step(st10, 10);
    int64_t C9_s10 = C_from_step(st9, 10);

    // Complex eq. (15) identity on a rank-1 entangled NPT projector (Bell state with complex phase)
    const double invs2 = 1.0 / std::sqrt(2.0);
    std::array<cd, 4> psi = {cd(invs2, 0.0), cd(0.0, 0.0), cd(0.0, 0.0), cd(0.0, invs2)};
    Mat P4(16, cd(0.0, 0.0));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            P4[static_cast<size_t>(i * 4 + j)] = psi[i] * std::conj(psi[j]);
    Mat PA = ptrans_A(P4, 2, 2);
    Mat D2 = {cd(0.7, 0.0), cd(0.1, -0.2), cd(0.1, 0.2), cd(0.3, 0.0)};
    // c = 1.0 here (since ||PA||_inf = 0.5)
    Mat HH = mat_mul(mat_adj(PA, 4), PA, 4);
    Mat DT_kron_I(16, cd(0.0, 0.0));
    Mat D_kron_I(16, cd(0.0, 0.0));
    Mat D2T = mat_trans(D2, 2);
    for (int a = 0; a < 2; ++a)
        for (int ap = 0; ap < 2; ++ap)
            for (int b = 0; b < 2; ++b) {
                DT_kron_I[static_cast<size_t>((a * 2 + b) * 4 + (ap * 2 + b))] = D2T[static_cast<size_t>(a * 2 + ap)];
                D_kron_I[static_cast<size_t>((a * 2 + b) * 4 + (ap * 2 + b))] = D2[static_cast<size_t>(a * 2 + ap)];
            }
    Mat lhs15 = ptr_A(mat_mul(HH, DT_kron_I, 4), 2, 2);
    Mat rhs15 = ptr_A(mat_mul(mat_mul(P4, D_kron_I, 4), P4, 4), 2, 2);
    for (auto& x : lhs15) x -= rhs15[static_cast<size_t>(&x - lhs15.data())];
    double eq15_err = frob_norm(lhs15);
    assert(eq15_err < 1e-14);

    // --- T3: Werner p_*, BB84 D=64, S(d1|d2), f_eps involutions, non-simul norm ---
    double lo = 0.5, hi = 0.99;
    for (int it = 0; it < 120; ++it) {
        double mid = 0.5 * (lo + hi);
        double l0 = (1.0 + 3.0 * mid) / 4.0;
        double l1 = (1.0 - mid) / 4.0;
        double sval = H_probs({l0, l1, l1, l1}) - 1.0;
        if (sval > 0.0) lo = mid; else hi = mid;
    }
    double p_star = 0.5 * (lo + hi);
    double ppt_min = (1.0 - 3.0 * p_star) / 4.0;
    double D64 = 64.0;
    double s_b_64 = h2(0.5 * (1.0 + 1.0 / std::sqrt(D64)));
    double p_top = 0.5 * (1.0 + 1.0 / D64), p_bot = 0.5 / D64;
    double s_post_64 = std::log2(D64) - (p_top * std::log2(p_top) + (D64 - 1.0) * p_bot * std::log2(p_bot));
    double bb84_ratio_64 = (s_post_64 - (std::log2(D64) + s_b_64)) / std::log2(D64);
    double S_d1_given_d2 = h2(0.75) - h2(0.5 * (1.0 + 1.0 / std::sqrt(2.0)));
    double sym_inv_eps0 = 1.0 / 3.0 + (2.0 / 3.0) * h2(0.75);
    double non_simul_d8 = 1.0 + 7.0 * 0.05 * 0.95;

    // --- T4: f_eps at 0.01, exact dQ/deps(0), tau_10 = 2/30, BFF excess = 2 ---
    auto f_eps = [](double e) {
        double p = (1.0 - e) / 3.0;
        struct At { int b[4]; double pr; };
        At at[4] = {{{0,0,0,0}, e}, {{0,0,1,1}, p}, {{0,1,0,1}, p}, {{1,0,1,0}, p}};
        std::array<double, 16> tbl{};
        for (int m = 1; m < 16; ++m) {
            std::map<int, double> buck;
            for (const auto& a : at) {
                int key = 0;
                for (int i = 0; i < 4; ++i) if ((m >> i) & 1) key = key * 2 + a.b[i];
                buck[key] += a.pr;
            }
            std::vector<double> ps;
            for (const auto& kv : buck) ps.push_back(kv.second);
            tbl[m] = H_probs(ps);
        }
        return tbl;
    };
    auto fe001 = f_eps(0.01);
    auto I4 = [&](int A, int B, int C) { return fe001[A | C] + fe001[B | C] - fe001[C] - fe001[A | B | C]; };
    double x_001 = I4(1, 2, 4) + I4(1, 4, 2);
    double y_001 = I4(1, 2, 0) - I4(1, 2, 8) - I4(4, 8, 0);
    double z_001 = I4(2, 4, 1);
    // Analytic dQ/deps(0): Q_clean = [-(e+p)ln(e+p) + (e+2p)ln(e+2p) - 2p ln(2p) + p ln(p)] / ln 2, p=(1-e)/3
    // Derivative at e=0: [-(2/3)ln(1/3) + (1/3)ln(2/3) + (2/3)ln(2/3) - (1/3)ln(1/3)] / ln 2 = log2(2) = 1.0?
    // Wait: let's evaluate numerically with central diff at 1e-9 using analytic formula!
    auto Q_clean = [](double e) {
        double p = (1.0 - e) / 3.0;
        return (-(e + p) * std::log(e + p) + (e + 2 * p) * std::log(e + 2 * p)
                - 2 * p * std::log(2 * p) + p * std::log(p)) / std::log(2.0);
    };
    double dQ0_num = (Q_clean(1e-7) - Q_clean(0.0)) / 1e-7;
    // Exact derivative: p'=-1/3, (e+p)'=2/3, (e+2p)'=1/3, (2p)'=-2/3 => ln(2)/ln(2) = 1.0
    double dQ0_exact = (-(2.0 / 3.0) * std::log(1.0 / 3.0) + (1.0 / 3.0) * std::log(2.0 / 3.0)
                        + (2.0 / 3.0) * std::log(2.0 / 3.0) - (1.0 / 3.0) * std::log(1.0 / 3.0)) / std::log(2.0);
    assert(std::abs(dQ0_num - dQ0_exact) < 1e-5);
    double bff_ex = bff_excess_ray();
    assert(std::abs(bff_ex - 2.0) < 1e-12);

    std::ofstream out("data/cpp_crosscheck.json");
    out << std::setprecision(15);
    out << "{\n";
    out << "  \"T1\": {\n";
    out << "    \"C_12_s2\": " << C12_int(2) << ",\n";
    out << "    \"C_12_s10\": " << C12_int(10) << ",\n";
    out << "    \"M1_vstar\": " << m1_vs << ",\n";
    out << "    \"max_imbalance\": " << t1_max_imbal << ",\n";
    out << "    \"max_restriction_err\": " << t1_max_restr << ",\n";
    out << "    \"max_irredundancy_err\": " << t1_irred_err << ",\n";
    out << "    \"row_weight_err\": " << t1_rw_err << "\n";
    out << "  },\n";
    out << "  \"T2\": {\n";
    out << "    \"C_10_s2\": \"" << C10_s2 << "\",\n";
    out << "    \"C_10_s10\": \"" << C10_s10 << "\",\n";
    out << "    \"C_9_s2\": \"" << C9_s2 << "\",\n";
    out << "    \"C_9_s10\": \"" << C9_s10 << "\",\n";
    out << "    \"e10_bell_Upa\": " << e10_bell << ",\n";
    out << "    \"e10_ghz10\": " << e10_ghz << ",\n";
    out << "    \"e9_bell_Ua\": " << e9_bell << ",\n";
    out << "    \"e9_ghz9\": " << e9_ghz << ",\n";
    out << "    \"eq15_frob_err\": " << eq15_err << "\n";
    out << "  },\n";
    out << "  \"T3\": {\n";
    out << "    \"S_d1_given_d2\": " << S_d1_given_d2 << ",\n";
    out << "    \"bb84_D64_ratio\": " << bb84_ratio_64 << ",\n";
    out << "    \"non_simul_d8_norm\": " << non_simul_d8 << ",\n";
    out << "    \"sym_inv_eps0\": " << sym_inv_eps0 << ",\n";
    out << "    \"werner_p_star\": " << p_star << ",\n";
    out << "    \"werner_ppt_min\": " << ppt_min << "\n";
    out << "  },\n";
    out << "  \"T4\": {\n";
    out << "    \"bff_excess_bits\": " << bff_ex << ",\n";
    out << "    \"dQ_deps_0_exact\": " << dQ0_exact << ",\n";
    out << "    \"x_0p01\": " << x_001 << ",\n";
    out << "    \"y_0p01\": " << y_001 << ",\n";
    out << "    \"z_0p01\": " << z_001 << "\n";
    out << "  }\n";
    out << "}\n";
    out.close();

    std::cout << "CPP CROSSCHECK PASS: C12(2)=" << C12_int(2)
              << " C12(10)=" << C12_int(10)
              << " p*=" << std::setprecision(12) << p_star
              << " dQ0=" << dQ0_exact
              << " eq15_err=" << eq15_err << "\n";
    return 0;
}
