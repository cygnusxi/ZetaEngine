# Copyright (c) 2026 Cygnus Codeworks (Paradox Research)
# Source-available for auditing, contributing, and Official Network participation.
# No commercial use, personal gain, or competing networks without written consent.
# See LICENSE in the repository root for full terms.
"""Zeta zero compute engines (Tier 1 GPU/CPU sweeper & Tier 2 arbitrary-precision inspector)."""
import hashlib
import json
import math
import os
import time
from collections import OrderedDict
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any, Dict, List, Optional, Tuple

import mpmath
import numpy as np

try:
    from flint import acb as flint_acb, arb as flint_arb, ctx as flint_ctx

    try:
        from flint import acb_series as flint_acb_series
    except ImportError:
        flint_acb_series = None

    HAS_FLINT = True
except ImportError:
    flint_arb = flint_acb = flint_ctx = flint_acb_series = None
    HAS_FLINT = False

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False

TWO_PI = 2.0 * math.pi
TWO_PI_HI = 6.283185307179586232e+00
TWO_PI_LO = 2.449293598294706414e-16
INV_TWO_PI = 0.15915494309189533577

PAIR_CORR_NUM_BINS = 60
PAIR_CORR_U_MAX = 3.0
FOURIER_NUM_POINTS = 512
FOURIER_X_MIN = 0.5
FOURIER_X_MAX = 4.7
FOURIER_X_GRID = FOURIER_X_MIN + np.arange(FOURIER_NUM_POINTS, dtype=np.float64) * (
    (FOURIER_X_MAX - FOURIER_X_MIN) / float(FOURIER_NUM_POINTS - 1)
)
_FOURIER_X_DEC = tuple(Decimal.from_float(float(x)) for x in FOURIER_X_GRID)
_TWO_PI_60 = Decimal("6.28318530717958647692528676655900576839433879875021164194989")


def _np_two_sum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _np_two_prod(a, b):
    p = a * b
    c = 134217729.0  # 2**27 + 1 (Veltkamp/Dekker split)
    ca = c * a
    ah = ca - (ca - a)
    al = a - ah
    cb = c * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _np_dd_add(ah, al, bh, bl):
    s, e = _np_two_sum(ah, bh)
    e = e + al + bl
    return _np_two_sum(s, e)


def _dd_mod_two_pi_np(rh: np.ndarray, rl: np.ndarray) -> np.ndarray:
    """Reduce double-double angle (rh, rl) modulo 2*pi to full FP64 precision."""
    k = np.rint(rh * INV_TWO_PI)
    kh, kl = _np_two_prod(k, TWO_PI_HI)
    kl = kl + k * TWO_PI_LO
    sh, sl = _np_two_sum(rh, -kh)
    return sh + (sl + (rl - kl))

_HARDY_Z_KERNEL = None
if HAS_CUPY:
    _HARDY_Z_KERNEL = cp.RawKernel(
        r"""
        extern "C" __global__
        void hardy_z_main_sum(
            const double* __restrict__ t,
            const double* __restrict__ theta,
            const long long* __restrict__ n_per_t,
            double* __restrict__ out,
            const long long size
        ) {
            long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
            if (idx >= size) return;

            double ti = t[idx];
            double thi = theta[idx];
            long long n_end = n_per_t[idx];
            double acc = 0.0;

            for (long long n = 1; n <= n_end; ++n) {
                double dn = (double)n;
                acc += rsqrt(dn) * cos(thi - ti * log(dn));
            }
            out[idx] = acc;
        }
        """,
        "hardy_z_main_sum",
    )

_FOURIER_SPECTRUM_KERNEL = None
_FOURIER_GPU_SCRATCH = {"x": None, "dt": None, "cos": None, "sin": None}

if HAS_CUPY:
    _FOURIER_SPECTRUM_KERNEL = cp.RawKernel(
        r"""
        extern "C" __global__
        void fourier_prime_spectrum(
            const double* __restrict__ x_grid,
            const double* __restrict__ dt,
            double* __restrict__ out_cos,
            double* __restrict__ out_sin,
            const long long n_zeros
        ) {
            __shared__ double sh_c[128];
            __shared__ double sh_s[128];

            int m = blockIdx.x;
            int tid = threadIdx.x;
            double xm = x_grid[m];

            double acc_c = 0.0;
            double acc_s = 0.0;
            for (long long j = tid; j < n_zeros; j += blockDim.x) {
                double s, c;
                sincos(xm * dt[j], &s, &c);
                acc_c += c;
                acc_s += s;
            }

            sh_c[tid] = acc_c;
            sh_s[tid] = acc_s;
            __syncthreads();

            for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    sh_c[tid] += sh_c[tid + stride];
                    sh_s[tid] += sh_s[tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0) {
                out_cos[m] = sh_c[0];
                out_sin[m] = sh_s[0];
            }
        }
        """,
        "fourier_prime_spectrum",
    )

_DD_LOG_CACHE = {"n_max": 0, "log_hi": None, "log_lo": None}
_DD_LOG_MODE_STATE = {"mode": None, "reason": None}

_DD_LOG_TABLE_KERNEL = None
_HARDY_Z_DD_CHUNK_KERNEL = None
_HARDY_Z_DD_CHUNK_ONTHEFLY_KERNEL = None
_OS_BIN_KERNEL = None
_OS_BIN_ONTHEFLY_KERNEL = None

# Shared IEEE-strict double-double ln(n) device helper (0 bytes global VRAM;
# 33-entry __constant__ table of ln(1 + idx/32) + odd Taylor Horner series,
# verified to < 5e-31 abs / < 3e-32 rel error vs FLINT/Arb for 1 <= n <= 1e12).
_CUDA_DD_LOG_INT_DEVICE_SRC = r"""
        __constant__ double LN_R_HI[33] = {
            0.00000000000000000e+00, 3.07716586667536873e-02, 6.06246218164348399e-02, 8.96121586896871380e-02,
            1.17783035656383456e-01, 1.45182009844497889e-01, 1.71850256926659228e-01, 1.97825743329919868e-01,
            2.23143551314209765e-01, 2.47836163904581269e-01, 2.71933715483641758e-01, 2.95464212893835898e-01,
            3.18453731118534589e-01, 3.40926586970593193e-01, 3.62905493689368475e-01, 3.84411698910332056e-01,
            4.05465108108164385e-01, 4.26084395310900088e-01, 4.46287102628419530e-01, 4.66089729924599239e-01,
            4.85507815781700824e-01, 5.04556010752395312e-01, 5.23248143764547868e-01, 5.41597282432744409e-01,
            5.59615787935422659e-01, 5.77315365034823613e-01, 5.94707107746692776e-01, 6.11801541105992941e-01,
            6.28608659422374094e-01, 6.45137961373584701e-01, 6.61398482245365016e-01, 6.77398823591806143e-01,
            6.93147180559945286e-01
        };
        __constant__ double LN_R_LO[33] = {
            0.00000000000000000e+00, 1.04317320290059678e-18, 2.64240259387269342e-18, -5.42681293366471353e-18,
            -1.19716857475936773e-18, 8.24241878302247539e-18, -6.02245382101137048e-18, 1.28211943729801419e-17,
            -9.09127059732479905e-18, -1.24322095787025232e-17, 7.83319637697442012e-19, -2.16461086040598997e-17,
            2.71147793673262360e-17, 1.74671364435447471e-17, -2.14923614553109720e-17, -1.61214970076467292e-17,
            -2.88113802596264264e-18, -2.49917677654746604e-17, -1.81825411946495981e-17, -1.41165232399044064e-17,
            -1.66183506938520484e-17, -2.48885188735979048e-17, -3.18338822163509250e-17, -3.74876424612563901e-17,
            2.68549258021230796e-17, -8.90359184697401311e-18, 1.37516899643236755e-17, -3.73977594487260014e-17,
            4.35387426079703869e-17, 9.34696092012090559e-19, -7.60333378563400294e-18, -2.09781838826520053e-18,
            2.31904681384629956e-17
        };

        __device__ __forceinline__ void two_sum(double a, double b, double &s, double &e) {
            s = __dadd_rn(a, b);
            double v = __dadd_rn(s, -a);
            e = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -v)), __dadd_rn(b, -v));
        }
        __device__ __forceinline__ void two_prod(double a, double b, double &p, double &e) {
            p = __dmul_rn(a, b);
            e = fma(a, b, -p);
        }
        __device__ __forceinline__ void dd_add(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double s, e;
            two_sum(ah, bh, s, e);
            e = __dadd_rn(e, __dadd_rn(al, bl));
            two_sum(s, e, ch, cl);
        }
        __device__ __forceinline__ void dd_sub(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double s, e;
            two_sum(ah, -bh, s, e);
            e = __dadd_rn(e, __dadd_rn(al, -bl));
            two_sum(s, e, ch, cl);
        }
        __device__ __forceinline__ void dd_mul(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double p, e;
            two_prod(ah, bh, p, e);
            e = __dadd_rn(e, fma(ah, bl, __dmul_rn(al, bh)));
            two_sum(p, e, ch, cl);
        }
        __device__ __forceinline__ void dd_log_int(long long n, double &lh, double &ll) {
            const double LN2_HI = 6.931471805599452862e-01;
            const double LN2_LO = 2.319046813846299558e-17;

            int e = 0;
            double m = __dmul_rn(frexp((double)n, &e), 2.0);
            e -= 1;

            int idx = __double2int_rn(__dmul_rn(__dadd_rn(m, -1.0), 32.0));
            double r = fma((double)idx, 0.03125, 1.0);
            double num = __dadd_rn(m, -r);
            double denh, denl;
            two_sum(m, r, denh, denl);

            double inv_den = __ddiv_rn(1.0, denh);
            double uh = __dmul_rn(num, inv_den);
            double ph, pl;
            dd_mul(uh, 0.0, denh, denl, ph, pl);
            double ul = __dmul_rn(__dadd_rn(__dadd_rn(num, -ph), -pl), inv_den);
            two_sum(uh, ul, uh, ul);

            double u2h, u2l;
            dd_mul(uh, ul, uh, ul, u2h, u2l);

            double t = 6.66666666666666657e-02;
            t = fma(t, u2h, 7.69230769230769273e-02);
            t = fma(t, u2h, 9.09090909090909116e-02);
            t = fma(t, u2h, 1.11111111111111105e-01);

            double sh = t, sl = 0.0;
            dd_mul(sh, sl, u2h, u2l, sh, sl);
            dd_add(sh, sl, 1.42857142857142849e-01, 7.93016446160826056e-18, sh, sl);
            dd_mul(sh, sl, u2h, u2l, sh, sl);
            dd_add(sh, sl, 2.00000000000000011e-01, -1.11022302462515660e-17, sh, sl);
            dd_mul(sh, sl, u2h, u2l, sh, sl);
            dd_add(sh, sl, 3.33333333333333315e-01, 1.85037170770859413e-17, sh, sl);
            dd_mul(sh, sl, u2h, u2l, sh, sl);
            dd_add(sh, sl, 1.0, 0.0, sh, sl);
            dd_mul(sh, sl, __dmul_rn(2.0, uh), __dmul_rn(2.0, ul), sh, sl);

            dd_add(sh, sl, LN_R_HI[idx], LN_R_LO[idx], sh, sl);

            double eh, el;
            dd_mul((double)e, 0.0, LN2_HI, LN2_LO, eh, el);
            dd_add(sh, sl, eh, el, lh, ll);
        }
"""

if HAS_CUPY:
    _DD_LOG_TABLE_KERNEL = cp.RawKernel(
        r"""
        __device__ __forceinline__ void two_sum(double a, double b, double &s, double &e) {
            s = __dadd_rn(a, b);
            double v = __dadd_rn(s, -a);
            e = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -v)), __dadd_rn(b, -v));
        }
        __device__ __forceinline__ void two_prod(double a, double b, double &p, double &e) {
            p = __dmul_rn(a, b);
            e = fma(a, b, -p);
        }
        __device__ __forceinline__ void dd_add(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double s, e;
            two_sum(ah, bh, s, e);
            e += al + bl;
            two_sum(s, e, ch, cl);
        }
        __device__ __forceinline__ void dd_mul(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double p, e;
            two_prod(ah, bh, p, e);
            e += ah * bl + al * bh;
            two_sum(p, e, ch, cl);
        }

        extern "C" __global__
        void build_dd_log_table(double* __restrict__ log_hi, double* __restrict__ log_lo, const long long n_max) {
            long long n = (long long)blockDim.x * blockIdx.x + threadIdx.x + 1;
            if (n > n_max) return;

            const double LN2_HI = 6.931471805599452862e-01;
            const double LN2_LO = 2.319046813846299558e-17;

            int e = 0;
            double m = frexp((double)n, &e);
            if (m < 0.7071067811865475) { m *= 2.0; e -= 1; }

            double num = m - 1.0;
            double denh, denl;
            two_sum(m, 1.0, denh, denl);
            double uh = num / denh;
            double ph, pl;
            dd_mul(uh, 0.0, denh, denl, ph, pl);
            double ul = ((num - ph) - pl) / denh;

            double u2h, u2l;
            dd_mul(uh, ul, uh, ul, u2h, u2l);

            double sumh = uh, suml = ul;
            double powh = uh, pawl = ul;
            for (int k = 3; k <= 39; k += 2) {
                dd_mul(powh, pawl, u2h, u2l, powh, pawl);
                double dk = (double)k;
                double th = powh / dk;
                double tp, tpe;
                two_prod(th, dk, tp, tpe);
                double tl = ((powh - tp) - tpe + pawl) / dk;
                dd_add(sumh, suml, th, tl, sumh, suml);
            }
            sumh *= 2.0;
            suml *= 2.0;

            double eh, el;
            dd_mul((double)e, 0.0, LN2_HI, LN2_LO, eh, el);
            dd_add(sumh, suml, eh, el, log_hi[n - 1], log_lo[n - 1]);
        }
        """,
        "build_dd_log_table",
    )

    _HARDY_Z_DD_CHUNK_KERNEL = cp.RawKernel(
        r"""
        __device__ __forceinline__ void two_sum(double a, double b, double &s, double &e) {
            s = __dadd_rn(a, b);
            double v = __dadd_rn(s, -a);
            e = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -v)), __dadd_rn(b, -v));
        }
        __device__ __forceinline__ void two_prod(double a, double b, double &p, double &e) {
            p = __dmul_rn(a, b);
            e = fma(a, b, -p);
        }
        __device__ __forceinline__ void dd_sub(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double s, e;
            two_sum(ah, -bh, s, e);
            e += al - bl;
            two_sum(s, e, ch, cl);
        }
        __device__ __forceinline__ void dd_mul(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double p, e;
            two_prod(ah, bh, p, e);
            e += ah * bl + al * bh;
            two_sum(p, e, ch, cl);
        }

        extern "C" __global__
        void hardy_z_dd_chunk(
            const double* __restrict__ t_hi,
            const double* __restrict__ t_lo,
            const double* __restrict__ th_hi,
            const double* __restrict__ th_lo,
            const long long* __restrict__ n_per_t,
            const double* __restrict__ log_hi,
            const double* __restrict__ log_lo,
            double* __restrict__ out,
            const long long size,
            const long long n_start,
            const long long n_end
        ) {
            long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
            if (idx >= size) return;

            long long limit = n_per_t[idx];
            if (n_start > limit) return;
            long long stop = (n_end < limit) ? n_end : limit;

            const double TWO_PI_HI = 6.283185307179586232e+00;
            const double TWO_PI_LO = 2.449293598294706414e-16;
            const double INV_TWO_PI = 0.15915494309189533577;

            double thi_t = t_hi[idx], tlo_t = t_lo[idx];
            double thh = th_hi[idx], thl = th_lo[idx];
            double acc = out[idx];

            for (long long n = n_start; n <= stop; ++n) {
                double lh = log_hi[n - 1];
                double ll = log_lo[n - 1];

                double ph, pl;
                dd_mul(thi_t, tlo_t, lh, ll, ph, pl);

                double rh, rl;
                dd_sub(thh, thl, ph, pl, rh, rl);

                double k = rint(rh * INV_TWO_PI);
                double kh, kl;
                dd_mul(k, 0.0, TWO_PI_HI, TWO_PI_LO, kh, kl);
                dd_sub(rh, rl, kh, kl, rh, rl);

                acc += rsqrt((double)n) * cos(rh + rl);
            }
            out[idx] = acc;
        }
        """,
        "hardy_z_dd_chunk",
    )

    _OS_BIN_KERNEL = cp.RawKernel(
        r"""
        __device__ __forceinline__ double atomicAdd_f64(double* address, double val) {
        #if __CUDA_ARCH__ >= 600
            return atomicAdd(address, val);
        #else
            unsigned long long int* address_as_ull = (unsigned long long int*)address;
            unsigned long long int old = *address_as_ull, assumed;
            do {
                assumed = old;
                old = atomicCAS(address_as_ull, assumed,
                                __double_as_longlong(val + __longlong_as_double(assumed)));
            } while (assumed != old);
            return __longlong_as_double(old);
        #endif
        }

        __device__ __forceinline__ void two_sum(double a, double b, double &s, double &e) {
            s = __dadd_rn(a, b);
            double v = __dadd_rn(s, -a);
            e = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -v)), __dadd_rn(b, -v));
        }
        __device__ __forceinline__ void two_prod(double a, double b, double &p, double &e) {
            p = __dmul_rn(a, b);
            e = fma(a, b, -p);
        }
        __device__ __forceinline__ void dd_sub(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double s, e;
            two_sum(ah, -bh, s, e);
            e += al - bl;
            two_sum(s, e, ch, cl);
        }
        __device__ __forceinline__ void dd_mul(double ah, double al, double bh, double bl, double &ch, double &cl) {
            double p, e;
            two_prod(ah, bh, p, e);
            e += ah * bl + al * bh;
            two_sum(p, e, ch, cl);
        }

        extern "C" __global__
        void os_taylor_bin_dd(
            const double* __restrict__ log_hi,
            const double* __restrict__ log_lo,
            double* __restrict__ bins_f64,
            const double t_mid_hi,
            const double t_mid_lo,
            const double delta,
            const double bw_hi,
            const double bw_lo,
            const double inv_bw,
            const double u_max,
            const long long L,
            const long long n_start,
            const long long n_end,
            const long long terms_per_thread
        ) {
            long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
            long long my_start = n_start + tid * terms_per_thread;
            if (my_start > n_end) return;
            long long my_stop = my_start + terms_per_thread - 1;
            if (my_stop > n_end) my_stop = n_end;

            const double TWO_PI_HI = 6.283185307179586232e+00;
            const double TWO_PI_LO = 2.449293598294706414e-16;
            const double INV_TWO_PI = 0.15915494309189533577;
            const double INV_R[12] = {
                1.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2,
                1.0 / 6.0, 1.0 / 7.0, 0.125, 1.0 / 9.0, 0.1, 1.0 / 11.0
            };

            long long cur_j = -1;
            double acc_re[12];
            double acc_im[12];
            #pragma unroll
            for (int r = 0; r < 12; ++r) {
                acc_re[r] = 0.0;
                acc_im[r] = 0.0;
            }

            for (long long n = my_start; n <= my_stop; ++n) {
                double lh = log_hi[n - 1];
                double ll = log_lo[n - 1];

                long long j_n = llround((delta * lh) * inv_bw);
                if (j_n < 0 || j_n >= L) continue;

                if (j_n != cur_j) {
                    if (cur_j >= 0) {
                        #pragma unroll
                        for (int r = 0; r < 12; ++r) {
                            long long base = 2LL * ((long long)r * L + cur_j);
                            atomicAdd_f64(&bins_f64[base],     acc_re[r]);
                            atomicAdd_f64(&bins_f64[base + 1], acc_im[r]);
                            acc_re[r] = 0.0;
                            acc_im[r] = 0.0;
                        }
                    }
                    cur_j = j_n;
                }

                // Double-double phase: phi = (t_mid * ln(n)) mod 2*pi
                double ph, pl;
                dd_mul(t_mid_hi, t_mid_lo, lh, ll, ph, pl);
                double k_rot = rint(ph * INV_TWO_PI);
                double kh, kl;
                dd_mul(k_rot, 0.0, TWO_PI_HI, TWO_PI_LO, kh, kl);
                double rh, rl;
                dd_sub(ph, pl, kh, kl, rh, rl);

                double s_phi, c_phi;
                sincos(rh + rl, &s_phi, &c_phi);
                double inv_sq = rsqrt((double)n);
                double tr = inv_sq * c_phi;
                double ti = -inv_sq * s_phi;

                // Exact frequency residual: delta_n = delta * ln(n) - (2*pi / L) * j_n
                double dln_h, dln_l;
                dd_mul(delta, 0.0, lh, ll, dln_h, dln_l);
                double jw_h, jw_l;
                dd_mul((double)j_n, 0.0, bw_hi, bw_lo, jw_h, jw_l);
                double del_h, del_l;
                dd_sub(dln_h, dln_l, jw_h, jw_l, del_h, del_l);
                double s_delta = (del_h + del_l) * u_max;

                acc_re[0] += tr;
                acc_im[0] += ti;
                #pragma unroll
                for (int r = 1; r < 12; ++r) {
                    double fac = s_delta * INV_R[r];
                    tr *= fac;
                    ti *= fac;
                    acc_re[r] += tr;
                    acc_im[r] += ti;
                }
            }

            if (cur_j >= 0) {
                #pragma unroll
                for (int r = 0; r < 12; ++r) {
                    long long base = 2LL * ((long long)r * L + cur_j);
                    atomicAdd_f64(&bins_f64[base],     acc_re[r]);
                    atomicAdd_f64(&bins_f64[base + 1], acc_im[r]);
                }
            }
        }
        """,
        "os_taylor_bin_dd",
    )

    _HARDY_Z_DD_CHUNK_ONTHEFLY_KERNEL = cp.RawKernel(
        _CUDA_DD_LOG_INT_DEVICE_SRC
        + r"""
        extern "C" __global__
        void hardy_z_dd_chunk_onthefly(
            const double* __restrict__ t_hi,
            const double* __restrict__ t_lo,
            const double* __restrict__ th_hi,
            const double* __restrict__ th_lo,
            const long long* __restrict__ n_per_t,
            double* __restrict__ out,
            const long long size,
            const long long n_start,
            const long long n_end
        ) {
            long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
            if (idx >= size) return;

            long long limit = n_per_t[idx];
            if (n_start > limit) return;
            long long stop = (n_end < limit) ? n_end : limit;

            const double TWO_PI_HI = 6.283185307179586232e+00;
            const double TWO_PI_LO = 2.449293598294706414e-16;
            const double INV_TWO_PI = 0.15915494309189533577;

            double thi_t = t_hi[idx], tlo_t = t_lo[idx];
            double thh = th_hi[idx], thl = th_lo[idx];
            double acc = out[idx];

            for (long long n = n_start; n <= stop; ++n) {
                double lh, ll;
                dd_log_int(n, lh, ll);

                double ph, pl;
                dd_mul(thi_t, tlo_t, lh, ll, ph, pl);

                double rh, rl;
                dd_sub(thh, thl, ph, pl, rh, rl);

                double k = rint(__dmul_rn(rh, INV_TWO_PI));
                double kh, kl;
                dd_mul(k, 0.0, TWO_PI_HI, TWO_PI_LO, kh, kl);
                dd_sub(rh, rl, kh, kl, rh, rl);

                acc += rsqrt((double)n) * cos(__dadd_rn(rh, rl));
            }
            out[idx] = acc;
        }
        """,
        "hardy_z_dd_chunk_onthefly",
    )

    _OS_BIN_ONTHEFLY_KERNEL = cp.RawKernel(
        r"""
        __device__ __forceinline__ double atomicAdd_f64(double* address, double val) {
        #if __CUDA_ARCH__ >= 600
            return atomicAdd(address, val);
        #else
            unsigned long long int* address_as_ull = (unsigned long long int*)address;
            unsigned long long int old = *address_as_ull, assumed;
            do {
                assumed = old;
                old = atomicCAS(address_as_ull, assumed,
                                __double_as_longlong(val + __longlong_as_double(assumed)));
            } while (assumed != old);
            return __longlong_as_double(old);
        #endif
        }
        """
        + _CUDA_DD_LOG_INT_DEVICE_SRC
        + r"""
        extern "C" __global__
        void os_taylor_bin_dd_onthefly(
            double* __restrict__ bins_f64,
            const double t_mid_hi,
            const double t_mid_lo,
            const double delta,
            const double bw_hi,
            const double bw_lo,
            const double inv_bw,
            const double u_max,
            const long long L,
            const long long n_start,
            const long long n_end,
            const long long terms_per_thread
        ) {
            long long tid = (long long)blockDim.x * blockIdx.x + threadIdx.x;
            long long my_start = n_start + tid * terms_per_thread;
            if (my_start > n_end) return;
            long long my_stop = my_start + terms_per_thread - 1;
            if (my_stop > n_end) my_stop = n_end;

            const double TWO_PI_HI = 6.283185307179586232e+00;
            const double TWO_PI_LO = 2.449293598294706414e-16;
            const double INV_TWO_PI = 0.15915494309189533577;
            const double INV_R[12] = {
                1.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2,
                1.0 / 6.0, 1.0 / 7.0, 0.125, 1.0 / 9.0, 0.1, 1.0 / 11.0
            };

            long long cur_j = -1;
            double acc_re[12];
            double acc_im[12];
            #pragma unroll
            for (int r = 0; r < 12; ++r) {
                acc_re[r] = 0.0;
                acc_im[r] = 0.0;
            }

            for (long long n = my_start; n <= my_stop; ++n) {
                double lh, ll;
                dd_log_int(n, lh, ll);

                long long j_n = llround(__dmul_rn(__dmul_rn(delta, lh), inv_bw));
                if (j_n < 0 || j_n >= L) continue;

                if (j_n != cur_j) {
                    if (cur_j >= 0) {
                        #pragma unroll
                        for (int r = 0; r < 12; ++r) {
                            long long base = 2LL * ((long long)r * L + cur_j);
                            atomicAdd_f64(&bins_f64[base],     acc_re[r]);
                            atomicAdd_f64(&bins_f64[base + 1], acc_im[r]);
                            acc_re[r] = 0.0;
                            acc_im[r] = 0.0;
                        }
                    }
                    cur_j = j_n;
                }

                // Double-double phase: phi = (t_mid * ln(n)) mod 2*pi
                double ph, pl;
                dd_mul(t_mid_hi, t_mid_lo, lh, ll, ph, pl);
                double k_rot = rint(__dmul_rn(ph, INV_TWO_PI));
                double kh, kl;
                dd_mul(k_rot, 0.0, TWO_PI_HI, TWO_PI_LO, kh, kl);
                double rh, rl;
                dd_sub(ph, pl, kh, kl, rh, rl);

                double s_phi, c_phi;
                sincos(__dadd_rn(rh, rl), &s_phi, &c_phi);
                double inv_sq = rsqrt((double)n);
                double tr = inv_sq * c_phi;
                double ti = -inv_sq * s_phi;

                // Exact frequency residual: delta_n = delta * ln(n) - (2*pi / L) * j_n
                double dln_h, dln_l;
                dd_mul(delta, 0.0, lh, ll, dln_h, dln_l);
                double jw_h, jw_l;
                dd_mul((double)j_n, 0.0, bw_hi, bw_lo, jw_h, jw_l);
                double del_h, del_l;
                dd_sub(dln_h, dln_l, jw_h, jw_l, del_h, del_l);
                double s_delta = __dmul_rn(__dadd_rn(del_h, del_l), u_max);

                acc_re[0] += tr;
                acc_im[0] += ti;
                #pragma unroll
                for (int r = 1; r < 12; ++r) {
                    double fac = s_delta * INV_R[r];
                    tr *= fac;
                    ti *= fac;
                    acc_re[r] += tr;
                    acc_im[r] += ti;
                }
            }

            if (cur_j >= 0) {
                #pragma unroll
                for (int r = 0; r < 12; ++r) {
                    long long base = 2LL * ((long long)r * L + cur_j);
                    atomicAdd_f64(&bins_f64[base],     acc_re[r]);
                    atomicAdd_f64(&bins_f64[base + 1], acc_im[r]);
                }
            }
        }
        """,
        "os_taylor_bin_dd_onthefly",
    )


def _arb_contains_zero(z) -> bool:
    """Return True if an Arb ball contains 0 (or exact 0 for float/mpf fallback)."""
    if HAS_FLINT and isinstance(z, flint_arb):
        if hasattr(z, "contains"):
            return bool(z.contains(0))
        return bool(0 in z)
    return float(z) == 0.0


def _arb_abs_lower(z) -> float:
    """Certified lower bound on |z| for an Arb ball."""
    if HAS_FLINT and isinstance(z, flint_arb):
        if hasattr(z, "abs_lower"):
            return float(z.abs_lower())
        return float(abs(z).lower())
    return abs(float(z))


def _arb_abs_upper(z) -> float:
    """Certified upper bound on |z| for an Arb ball."""
    if HAS_FLINT and isinstance(z, flint_arb):
        if hasattr(z, "abs_upper"):
            return float(z.abs_upper())
        return float(abs(z).upper())
    return abs(float(z))


def _arb_strict_sign(z) -> int:
    """Return +1 if z > 0 strictly, -1 if z < 0 strictly, 0 if ball contains 0."""
    if HAS_FLINT and isinstance(z, flint_arb):
        if z > 0:
            return 1
        if z < 0:
            return -1
        return 0
    v = float(z)
    return 1 if v > 0.0 else (-1 if v < 0.0 else 0)


def _theta_arb(t_val, dps: int = 57):
    """Evaluate Riemann-Siegel theta(t) using FLINT/Arb ball arithmetic."""
    flint_ctx.dps = dps
    t = t_val if isinstance(t_val, flint_arb) else flint_arb(str(t_val))
    half = flint_arb("0.5")
    quarter = flint_arb("0.25")
    return flint_acb(quarter, t * half).lgamma().imag - (t * half) * flint_arb.pi().log()


def _hardy_z_arb(t_val, dps: int = 57):
    """Evaluate Hardy's Z(t) using FLINT/Arb ball arithmetic (returns an arb ball)."""
    flint_ctx.dps = dps
    t = t_val if isinstance(t_val, flint_arb) else flint_arb(str(t_val))
    half = flint_arb("0.5")
    quarter = flint_arb("0.25")
    theta = flint_acb(quarter, t * half).lgamma().imag - (t * half) * flint_arb.pi().log()
    z_complex = flint_acb(half, t).zeta()
    return (flint_acb(0, theta).exp() * z_complex).real


def _hardy_z_and_deriv_arb(t_val, dps: int = 57):
    """
    Evaluate (Z(t), Z'(t)) as certified FLINT/Arb balls via acb_series jets.
    Uses theta_1 = Im(L_1) - 0.5 * ln(pi) where L(u) = lgamma(1/4 + i/2*(t+u)).
    """
    flint_ctx.dps = dps
    t = t_val if isinstance(t_val, flint_arb) else flint_arb(str(t_val))
    half = flint_arb("0.5")
    quarter = flint_arb("0.25")
    log_pi = flint_arb.pi().log()

    if flint_acb_series is not None:
        lg = flint_acb_series([flint_acb(quarter, t * half), flint_acb(0, half)], prec=2).lgamma()
        th0 = lg[0].imag - (t * half) * log_pi
        th1 = lg[1].imag - half * log_pi
        zs = flint_acb_series([flint_acb(half, t), flint_acb(0, 1)], prec=2).zeta()
        z0_c, z1_c = zs[0], zs[1]
        e0 = flint_acb(0, th0).exp()
        z_val = (e0 * z0_c).real
        zp_val = (e0 * (z1_c + flint_acb(0, th1) * z0_c)).real
        return z_val, zp_val

    # Clean fallback if acb_series is unavailable
    h = flint_arb(f"1e-{max(10, dps // 3)}")
    z_val = _hardy_z_arb(t, dps=dps)
    zp_val = (_hardy_z_arb(t + h, dps=dps) - _hardy_z_arb(t - h, dps=dps)) / (flint_arb("2") * h)
    return z_val, zp_val


def _find_gram_point_arb(k: int, t_guess, dps: int = 57):
    """Solve theta(g_k) = k * pi to full Arb precision via Newton iterations."""
    flint_ctx.dps = dps
    pi_arb = flint_arb.pi()
    target = flint_arb(int(k)) * pi_arb
    half = flint_arb("0.5")
    quarter = flint_arb("0.25")
    log_pi = pi_arb.log()
    g = t_guess if isinstance(t_guess, flint_arb) else flint_arb(str(t_guess))
    g = g.mid()

    for _ in range(6):
        if flint_acb_series is not None:
            lg = flint_acb_series([flint_acb(quarter, g * half), flint_acb(0, half)], prec=2).lgamma()
            f = (lg[0].imag - (g * half) * log_pi) - target
            df = lg[1].imag - half * log_pi
        else:
            f = _theta_arb(g, dps=dps) - target
            df = (g / (flint_arb("2") * pi_arb)).log() * half
        step = f / df
        g = (g - step).mid()
        if float(abs(step).upper()) < 1e-30:
            break
    return g


def _polish_root_arb_bracket(
    lo_str,
    hi_str,
    dps: int = 57,
    z_lo=None,
    z_hi=None,
    out_digits: Optional[int] = None,
) -> str:
    """
    Refine a certified opposite-sign bracket [lo, hi] to 35+ significant digits
    using safeguarded Illinois-secant + bisection with certified Arb ball sign checks.
    """
    flint_ctx.dps = dps
    lo = (lo_str if isinstance(lo_str, flint_arb) else flint_arb(str(lo_str))).mid()
    hi = (hi_str if isinstance(hi_str, flint_arb) else flint_arb(str(hi_str))).mid()
    if lo > hi:
        lo, hi = hi, lo
        z_lo, z_hi = z_hi, z_lo

    zlo = z_lo if z_lo is not None else _hardy_z_arb(lo, dps=dps)
    zhi = z_hi if z_hi is not None else _hardy_z_arb(hi, dps=dps)
    s_lo = _arb_strict_sign(zlo)
    s_hi = _arb_strict_sign(zhi)

    if out_digits is None:
        mag_digits = max(1, int(math.log10(max(10.0, abs(float(hi.mid()))))) + 1)
        out_digits = max(38, min(dps - 10, mag_digits + 30))

    half = flint_arb("0.5")
    frac_digits = max(28, out_digits - mag_digits + 2)
    tol = flint_arb(f"1e-{min(frac_digits, max(28, dps - 20))}")
    cert_eps = flint_arb(f"1e-{min(frac_digits - 1, 30)}")
    margin_frac = flint_arb("1e-6")

    w_lo = zlo
    w_hi = zhi
    stuck_lo = 0
    stuck_hi = 0
    prev_x, prev_z = lo, zlo
    cur_x, cur_z = hi, zhi

    for it in range(120):
        width = hi - lo
        if float(width.upper()) <= float(tol.mid()):
            break

        # Secant through the two most recent iterates (superlinear 1.618x convergence),
        # safeguarded strictly inside the certified opposite-sign Arb bracket (lo, hi),
        # falling back to Illinois-secant or bisection if out of bracket.
        use_bisect = True
        m = ((lo + hi) * half).mid()
        if s_lo != 0 and s_hi != 0 and s_lo != s_hi:
            cand = None
            denom_recent = cur_z - prev_z
            if not _arb_contains_zero(denom_recent):
                c_rec = (cur_x - cur_z * (cur_x - prev_x) / denom_recent).mid()
                if c_rec > lo and c_rec < hi:
                    cand = c_rec
            if cand is None:
                denom = w_hi - w_lo
                if not _arb_contains_zero(denom):
                    c_ill = (hi - w_hi * width / denom).mid()
                    if c_ill > (lo + margin_frac * width) and c_ill < (hi - margin_frac * width):
                        cand = c_ill
            if cand is not None:
                m = cand
                use_bisect = False

        zm = _hardy_z_arb(m, dps=dps)
        s_m = _arb_strict_sign(zm)
        prev_x, prev_z = cur_x, cur_z
        cur_x, cur_z = m, zm

        # Fast certified exit: if |Z(m)| is tiny, certify a tight [m - cert_eps, m + cert_eps]
        # opposite-sign Arb bracket in 2 evals instead of waiting for the far endpoint to shrink.
        if (s_m == 0 or _arb_abs_upper(zm) < 1e-29) and float(width.upper()) > float(tol.mid()):
            t_l = (m - cert_eps).mid()
            t_r = (m + cert_eps).mid()
            z_l = _hardy_z_arb(t_l, dps=dps)
            z_r = _hardy_z_arb(t_r, dps=dps)
            sl_c = _arb_strict_sign(z_l)
            sr_c = _arb_strict_sign(z_r)
            if sl_c != 0 and sr_c != 0 and sl_c != sr_c:
                # One final secant step inside the 2e-30 certified bracket gives ~35+ exact decimal places
                denom_c = z_r - z_l
                if not _arb_contains_zero(denom_c):
                    root_c = (t_r - z_r * (t_r - t_l) / denom_c).mid()
                    if root_c > t_l and root_c < t_r:
                        return root_c.str(out_digits, radius=False)
                return m.str(out_digits, radius=False)

        if s_m == 0:
            if _arb_abs_upper(zm) < 1e-26 and float(width.upper()) < 1e-24:
                return m.str(out_digits, radius=False)
            if not use_bisect:
                m = ((lo + hi) * half).mid()
                zm = _hardy_z_arb(m, dps=dps)
                s_m = _arb_strict_sign(zm)
            if s_m == 0:
                if float(width.upper()) < 1e-20:
                    return m.str(out_digits, radius=False)
                if _arb_abs_upper(zlo) >= _arb_abs_upper(zhi):
                    lo, zlo, w_lo, s_lo = m, zm, zm, s_m
                else:
                    hi, zhi, w_hi, s_hi = m, zm, zm, s_m
                continue

        if s_lo != 0 and s_m == s_lo:
            lo, zlo, w_lo, s_lo = m, zm, zm, s_m
            stuck_hi += 1
            stuck_lo = 0
            if stuck_hi >= 2:
                w_hi = w_hi * half
        elif s_hi != 0 and s_m == s_hi:
            hi, zhi, w_hi, s_hi = m, zm, zm, s_m
            stuck_lo += 1
            stuck_hi = 0
            if stuck_lo >= 2:
                w_lo = w_lo * half
        else:
            # Recover certified opposite signs if an initial endpoint contained 0
            if s_lo == 0:
                if s_hi != 0 and s_m != s_hi:
                    lo, zlo, w_lo, s_lo = m, zm, zm, s_m
                else:
                    hi, zhi, w_hi, s_hi = m, zm, zm, s_m
            else:
                if s_lo != 0 and s_m != s_lo:
                    hi, zhi, w_hi, s_hi = m, zm, zm, s_m
                else:
                    lo, zlo, w_lo, s_lo = m, zm, zm, s_m

    root = ((lo + hi) * half).mid()
    return root.str(out_digits, radius=False)


def _polish_root_arb(t_mid_str: str, half_width: float, dps: int = 57) -> str:
    """Refine a sign-change bracket [t_mid - hw, t_mid + hw] to 35+ digits via Arb."""
    flint_ctx.dps = dps
    mid = flint_arb(str(t_mid_str))
    hw = flint_arb(str(half_width))
    return _polish_root_arb_bracket(mid - hw, mid + hw, dps=dps)


def _get_log_table_max_mb() -> int:
    """Read ZETA_LOG_TABLE_MAX_MB (default 512; 0 forces on-the-fly; -1 disables cap)."""
    raw = os.environ.get("ZETA_LOG_TABLE_MAX_MB")
    if raw is None or not raw.strip():
        return 2048
    try:
        return int(raw.strip())
    except ValueError:
        return 2048


def _get_os_terms_per_launch(use_onthefly: bool) -> int:
    """Read ZETA_OS_TERMS_PER_LAUNCH (default 8M on-the-fly, 32M cached) for WDDM safety."""
    default = 8_000_000 if use_onthefly else 32_000_000
    raw = os.environ.get("ZETA_OS_TERMS_PER_LAUNCH")
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
        return max(65_536, val) if val > 0 else default
    except ValueError:
        return default


def _release_dd_log_cache() -> int:
    """Release cached double-double ln(n) arrays and return freed bytes."""
    prev_n = int(_DD_LOG_CACHE.get("n_max", 0))
    had_arrays = (
        _DD_LOG_CACHE.get("log_hi") is not None
        or _DD_LOG_CACHE.get("log_lo") is not None
    )
    _DD_LOG_CACHE["n_max"] = 0
    _DD_LOG_CACHE["log_hi"] = None
    _DD_LOG_CACHE["log_lo"] = None
    if had_arrays and HAS_CUPY:
        cp.get_default_memory_pool().free_all_blocks()
        return 16 * prev_n
    return 0


def _dd_log_budget_decision(n_terms: int):
    """
    Evaluate whether on-the-fly double-double ln(n) should be used for n_terms.
    Returns (use_onthefly, reason, required_bytes, budget_bytes, cap_mb, effective_free_bytes).
    """
    required_bytes = 16 * max(0, int(n_terms))
    cap_mb = _get_log_table_max_mb()
    if cap_mb == 0:
        return True, "forced", required_bytes, 0, cap_mb, None

    cap_bytes = None if cap_mb < 0 else (cap_mb * 1024 * 1024)
    cached_bytes = (
        16 * int(_DD_LOG_CACHE["n_max"])
        if _DD_LOG_CACHE.get("log_hi") is not None
        else 0
    )

    effective_free_bytes = None
    vram_budget = None
    if HAS_CUPY:
        try:
            free_vram, _ = cp.cuda.runtime.memGetInfo()
            pool_free = 0
            try:
                pool_free = int(cp.get_default_memory_pool().free_bytes())
            except Exception:
                pool_free = 0
            effective_free_bytes = int(free_vram) + pool_free + cached_bytes
            vram_budget = int(0.25 * effective_free_bytes)
        except Exception:
            effective_free_bytes = None
            vram_budget = None

    if cap_bytes is not None and vram_budget is not None:
        budget_bytes = min(cap_bytes, vram_budget)
    elif cap_bytes is not None:
        budget_bytes = cap_bytes
    elif vram_budget is not None:
        budget_bytes = vram_budget
    else:
        return False, "cached", required_bytes, required_bytes, cap_mb, effective_free_bytes

    use_onthefly = required_bytes > budget_bytes
    reason = "vram_budget" if use_onthefly else "cached"
    return use_onthefly, reason, required_bytes, budget_bytes, cap_mb, effective_free_bytes


def _should_use_onthefly_log(n_terms: int) -> bool:
    """Return True if double-double ln(n) should be computed on the fly instead of cached."""
    return bool(_dd_log_budget_decision(n_terms)[0])


def _select_dd_log_mode(n_terms: int) -> bool:
    """
    Choose cached vs on-the-fly double-double ln(n), releasing cached VRAM when
    entering on-the-fly mode and displaying a clear worker status line on transitions.
    """
    use_onthefly, reason, req_bytes, budget_bytes, cap_mb, free_bytes = (
        _dd_log_budget_decision(n_terms)
    )
    if use_onthefly:
        freed_bytes = _release_dd_log_cache()
        if (
            _DD_LOG_MODE_STATE["mode"] != "onthefly"
            or _DD_LOG_MODE_STATE["reason"] != reason
        ):
            freed_note = (
                f", freed {freed_bytes / (1024 * 1024):.1f} MB cached table"
                if freed_bytes > 0
                else ""
            )
            if reason == "forced":
                print(
                    f"[worker] Running in ON-THE-FLY double-double ln(n) mode "
                    f"(forced by ZETA_LOG_TABLE_MAX_MB=0 | 0 MB log VRAM | N={n_terms:,}{freed_note})",
                    flush=True,
                )
            else:
                cap_desc = "unlimited" if cap_mb < 0 else f"{cap_mb} MB"
                vram_desc = (
                    f", free_vram={free_bytes / (1024 * 1024):.1f} MB"
                    if free_bytes is not None
                    else ""
                )
                print(
                    f"[worker] Auto-switched to ON-THE-FLY double-double ln(n) mode "
                    f"(0 MB log VRAM | N={n_terms:,} needs {req_bytes / (1024 * 1024):.1f} MB > "
                    f"budget {budget_bytes / (1024 * 1024):.1f} MB [cap={cap_desc}{vram_desc}]{freed_note})",
                    flush=True,
                )
            _DD_LOG_MODE_STATE["mode"] = "onthefly"
            _DD_LOG_MODE_STATE["reason"] = reason
        return True

    if _DD_LOG_MODE_STATE["mode"] == "onthefly":
        print(
            f"[worker] Switched back to CACHED double-double ln(n) table mode "
            f"(N={n_terms:,} needs {req_bytes / (1024 * 1024):.1f} MB <= "
            f"budget {budget_bytes / (1024 * 1024):.1f} MB)",
            flush=True,
        )
    _DD_LOG_MODE_STATE["mode"] = "cached"
    _DD_LOG_MODE_STATE["reason"] = "cached"
    return False


def _ensure_dd_log_table(n_max: int):
    if _DD_LOG_CACHE["n_max"] >= n_max and _DD_LOG_CACHE["log_hi"] is not None:
        return _DD_LOG_CACHE["log_hi"], _DD_LOG_CACHE["log_lo"]
    # Release previous smaller table AND return its un-reusable blocks to CUDA
    if _DD_LOG_CACHE["log_hi"] is not None or _DD_LOG_CACHE["log_lo"] is not None:
        _DD_LOG_CACHE.update({"n_max": 0, "log_hi": None, "log_lo": None})
        cp.get_default_memory_pool().free_all_blocks()
    log_hi = cp.empty(n_max, dtype=cp.float64)
    log_lo = cp.empty(n_max, dtype=cp.float64)
    threads = 256
    blocks = (n_max + threads - 1) // threads
    _DD_LOG_TABLE_KERNEL((blocks,), (threads,), (log_hi, log_lo, np.int64(n_max)))
    _DD_LOG_CACHE.update({"n_max": n_max, "log_hi": log_hi, "log_lo": log_lo})
    return log_hi, log_lo


def _dd_theta_batch(t_hi: np.ndarray, t_lo: np.ndarray):
    """Return (th_hi, th_lo) in double-double precision using one high-precision anchor."""
    t0_hi = float(t_hi[0])
    t0_lo = float(t_lo[0])

    if HAS_FLINT:
        flint_ctx.dps = 40
        t0 = flint_arb(t0_hi) + flint_arb(t0_lo)
        th0 = (
            flint_acb(flint_arb("0.25"), t0 * flint_arb("0.5")).lgamma().imag
            - (t0 * flint_arb("0.5")) * flint_arb.pi().log()
        )
        dth0 = (t0 / (flint_arb("2") * flint_arb.pi())).log() * flint_arb("0.5")
        th0_hi = float(th0.mid())
        th0_lo = float((th0 - flint_arb(th0_hi)).mid())
        d1_hi = float(dth0.mid())
        d1_lo = float((dth0 - flint_arb(d1_hi)).mid())
    else:
        mpmath.mp.dps = 40
        t0 = mpmath.mpf(t0_hi) + mpmath.mpf(t0_lo)
        th0 = mpmath.siegeltheta(t0)
        dth0 = mpmath.mpf("0.5") * mpmath.log(t0 / (2 * mpmath.pi))
        th0_hi = float(th0)
        th0_lo = float(th0 - mpmath.mpf(th0_hi))
        d1_hi = float(dth0)
        d1_lo = float(dth0 - mpmath.mpf(d1_hi))

    # dt = (t - t0) in double-double
    dt_hi, dt_err = _np_two_sum(t_hi, -t0_hi)
    dt_lo = dt_err + (t_lo - t0_lo)

    # term1 = d1 * dt + 0.25/t0 * dt^2 - 1/(12*t0^2) * dt^3 in double-double
    p1_hi, p1_err = _np_two_prod(d1_hi, dt_hi)
    p1_lo = (
        p1_err
        + d1_hi * dt_lo
        + d1_lo * dt_hi
        + (0.25 / t0_hi) * (dt_hi * dt_hi)
        - (dt_hi * dt_hi * dt_hi) / (12.0 * t0_hi * t0_hi)
    )

    return _np_dd_add(th0_hi, th0_lo, p1_hi, p1_lo)


def riemann_siegel_theta_np(t, xp):
    """Asymptotic Riemann-Siegel theta(t) accurate to ~1e-12 for t >= 14."""
    inv_t = 1.0 / t
    return (
        0.5 * t * xp.log(t / TWO_PI)
        - 0.5 * t
        - math.pi / 8.0
        + inv_t / 48.0
        + (7.0 / 5760.0) * (inv_t ** 3)
    )


def eval_hardy_z_batch(
    t_vals: np.ndarray, use_gpu: bool = True, t_lo_vals: np.ndarray = None
) -> np.ndarray:
    """
    Evaluate Hardy's Z(t) across a batch of t values using the Riemann-Siegel formula
    with the C0(p) correction term. Uses a register-only CuPy RawKernel on GPU when
    available, else memory-bounded chunked NumPy on CPU.
  High-|t| GPU batches (t_max >= 1e10) use double-double phase reduction with chunked
    kernels to stay within WDDM TDR limits.
    """
    t_arr = np.asarray(t_vals, dtype=np.float64)
    if t_arr.size == 0:
        return np.empty(0, dtype=np.float64)

    xp = cp if (use_gpu and HAS_CUPY) else np
    t = xp.asarray(t_arr, dtype=xp.float64)
    if xp is cp:
        t = cp.ascontiguousarray(t)

    if t_lo_vals is not None:
        t_lo = xp.asarray(t_lo_vals, dtype=xp.float64)
        if xp is cp:
            t_lo = cp.ascontiguousarray(t_lo)
        t_full_np = np.asarray(t_arr, dtype=np.float64) + np.asarray(t_lo_vals, dtype=np.float64)
    else:
        t_lo = xp.zeros_like(t, dtype=xp.float64)
        t_full_np = t_arr

    root_np = np.sqrt(t_full_np / TWO_PI)
    n_per_t_np = np.floor(root_np).astype(np.int64)
    root = xp.asarray(root_np, dtype=xp.float64)
    n_per_t = xp.asarray(n_per_t_np, dtype=xp.int64)

    use_dd_gpu = xp is cp and float(np.max(t_full_np)) >= 1e10 and _HARDY_Z_DD_CHUNK_KERNEL is not None

    if use_dd_gpu:
        n_max = int(np.max(n_per_t_np))
        use_onthefly = (
            _HARDY_Z_DD_CHUNK_ONTHEFLY_KERNEL is not None
            and _select_dd_log_mode(n_max)
        )
        if not use_onthefly:
            log_hi, log_lo = _ensure_dd_log_table(n_max)
        else:
            log_hi = log_lo = None
        t_lo_np = (
            np.asarray(t_lo_vals, dtype=np.float64)
            if t_lo_vals is not None
            else np.zeros_like(t_arr, dtype=np.float64)
        )
        th_hi_np, th_lo_np = _dd_theta_batch(t_arr, t_lo_np)
        th_hi = cp.asarray(th_hi_np, dtype=cp.float64)
        th_lo = cp.asarray(th_lo_np, dtype=cp.float64)
        total = cp.zeros_like(t, dtype=cp.float64)
        threads = 256
        blocks = (int(t.size) + threads - 1) // threads
        n_chunk = 32768
        sync_every = 16 if use_onthefly else 64
        chunk_idx = 0
        for n_start in range(1, n_max + 1, n_chunk):
            n_end = min(n_start + n_chunk - 1, n_max)
            if use_onthefly:
                _HARDY_Z_DD_CHUNK_ONTHEFLY_KERNEL(
                    (blocks,),
                    (threads,),
                    (
                        t,
                        t_lo,
                        th_hi,
                        th_lo,
                        n_per_t,
                        total,
                        np.int64(t.size),
                        np.int64(n_start),
                        np.int64(n_end),
                    ),
                )
            else:
                _HARDY_Z_DD_CHUNK_KERNEL(
                    (blocks,),
                    (threads,),
                    (
                        t,
                        t_lo,
                        th_hi,
                        th_lo,
                        n_per_t,
                        log_hi,
                        log_lo,
                        total,
                        np.int64(t.size),
                        np.int64(n_start),
                        np.int64(n_end),
                    ),
                )
            chunk_idx += 1
            if n_end < n_max and (chunk_idx % sync_every) == 0:
                cp.cuda.Stream.null.synchronize()
    elif xp is cp:
        theta = riemann_siegel_theta_np(t, xp)
        total = cp.empty_like(t, dtype=cp.float64)
        threads = 256
        blocks = (int(t.size) + threads - 1) // threads
        _HARDY_Z_KERNEL(
            (blocks,),
            (threads,),
            (t, theta, n_per_t, total, np.int64(t.size)),
        )
    else:
        theta = riemann_siegel_theta_np(t_full_np, xp)
        t = xp.asarray(t_full_np, dtype=xp.float64)
        n_max = int(np.max(n_per_t))
        total = np.zeros_like(t, dtype=np.float64)
        batch_len = max(1, int(t.size))
        n_chunk = min(4096, max(256, (2048 * 4096) // batch_len))
        for start_n in range(1, n_max + 1, n_chunk):
            end_n = min(start_n + n_chunk, n_max + 1)
            ns = np.arange(start_n, end_n, dtype=np.float64)
            inv_sqrt_n = 1.0 / np.sqrt(ns)
            log_n = np.log(ns)

            # Broadcast: (batch, chunk)
            phase = theta[:, None] - t[:, None] * log_n[None, :]
            terms = inv_sqrt_n[None, :] * np.cos(phase)

            # Mask terms beyond each point's local N(t)
            mask = ns[None, :] <= n_per_t[:, None]
            total += np.sum(np.where(mask, terms, 0.0), axis=1)

    z = 2.0 * total

    # First Riemann-Siegel remainder term: (-1)^(N-1) * (t / 2pi)^(-1/4) * C0(p)
    p = root - n_per_t
    num = xp.cos(TWO_PI * (p * p - p - 1.0 / 16.0))
    den = xp.cos(TWO_PI * p)
    # Removable singularities at p = 0.25 and p = 0.75 have exact limit 0.5
    c0 = xp.where(xp.abs(den) < 1e-12, 0.5, num / den)
    sign = xp.where((n_per_t % 2) == 1, 1.0, -1.0)
    z += sign * (root ** -0.5) * c0

    return cp.asnumpy(z) if (xp is cp) else z


def eval_hardy_z_odlyzko_cufft(
    t_start_str: str,
    delta: float,
    num_points: int,
    oversample: int = 4,
    max_fft_len: int = 1 << 21,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Batched Odlyzko-Schonhage cuFFT evaluator on a uniform grid:
        t_k = Decimal(t_start_str) + k * delta,  k = 0 .. num_points - 1.
    Returns (z_vals, t_hi, t_lo) where (t_hi, t_lo) are exact double-double coordinates.
    """
    if num_points <= 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    if not (HAS_CUPY and _OS_BIN_KERNEL is not None):
        raise RuntimeError("CuPy + _OS_BIN_KERNEL required for Odlyzko-Schonhage cuFFT")

    delta = float(delta)
    t_start_d = Decimal(t_start_str)
    delta_d = Decimal.from_float(delta)

    z_all = np.empty(num_points, dtype=np.float64)
    t_hi_all = np.empty(num_points, dtype=np.float64)
    t_lo_all = np.empty(num_points, dtype=np.float64)

    max_block_m = max(64, max_fft_len // max(4, oversample))

    for b_start in range(0, num_points, max_block_m):
        m_blk = min(max_block_m, num_points - b_start)
        k_c = m_blk // 2

        # Exact double-double midpoint for this sub-block (high precision for T up to 1e20+)
        with localcontext() as ctx:
            ctx.prec = max(45, len(t_start_str) + 25)
            t_mid_d = t_start_d + Decimal(b_start + k_c) * delta_d
            t_mid_hi = float(t_mid_d)
            t_mid_lo = float(t_mid_d - Decimal.from_float(t_mid_hi))

        u = np.arange(m_blk, dtype=np.float64) - float(k_c)
        dt_hi, dt_lo = _np_two_prod(u, delta)
        t_hi_blk, t_lo_blk = _np_dd_add(t_mid_hi, t_mid_lo, dt_hi, dt_lo)
        t_hi_all[b_start : b_start + m_blk] = t_hi_blk
        t_lo_all[b_start : b_start + m_blk] = t_lo_blk

        # Precise sqrt(t / 2pi) including t_lo correction
        root0 = np.sqrt(t_hi_blk / TWO_PI)
        root_np = root0 + t_lo_blk / (2.0 * TWO_PI * root0)
        n_per_t_np = np.floor(root_np).astype(np.int64)
        n_min = int(n_per_t_np[0])
        n_max = int(n_per_t_np[-1])

        # Safety check against frequency wrap-around (falls back to DD-GPU oracle)
        if n_min < 2 or (delta * math.log(n_min) / TWO_PI) >= 0.45:
            z_all[b_start : b_start + m_blk] = eval_hardy_z_batch(
                t_hi_blk, use_gpu=True, t_lo_vals=t_lo_blk
            )
            continue

        # Power-of-2 FFT length >= oversample * m_blk
        L = 1 << (max(64, oversample * m_blk) - 1).bit_length()
        u_max = max(1.0, float(max(k_c, m_blk - 1 - k_c)))
        bw_hi = TWO_PI_HI / float(L)
        bw_lo = TWO_PI_LO / float(L)
        inv_bw = float(L) / TWO_PI_HI

        use_onthefly = (
            _OS_BIN_ONTHEFLY_KERNEL is not None
            and _select_dd_log_mode(n_max)
        )
        if not use_onthefly:
            log_hi, log_lo = _ensure_dd_log_table(n_max)
        else:
            log_hi = log_lo = None

        bins = cp.zeros((12, L), dtype=cp.complex128)
        bins_f64 = bins.view(cp.float64)

        # WDDM-safe chunking over n = 1 .. n_min (single unchunked launch at T <= 1e15)
        threads = 256
        terms_per_thread = 32
        n_chunk = _get_os_terms_per_launch(use_onthefly)
        need_chunk_sync = n_min > n_chunk
        for n_s in range(1, n_min + 1, n_chunk):
            n_e = min(n_s + n_chunk - 1, n_min)
            n_threads = (n_e - n_s + terms_per_thread) // terms_per_thread
            blocks = (n_threads + threads - 1) // threads
            if use_onthefly:
                _OS_BIN_ONTHEFLY_KERNEL(
                    (blocks,),
                    (threads,),
                    (
                        bins_f64,
                        np.float64(t_mid_hi),
                        np.float64(t_mid_lo),
                        np.float64(delta),
                        np.float64(bw_hi),
                        np.float64(bw_lo),
                        np.float64(inv_bw),
                        np.float64(u_max),
                        np.int64(L),
                        np.int64(n_s),
                        np.int64(n_e),
                        np.int64(terms_per_thread),
                    ),
                )
            else:
                _OS_BIN_KERNEL(
                    (blocks,),
                    (threads,),
                    (
                        log_hi,
                        log_lo,
                        bins_f64,
                        np.float64(t_mid_hi),
                        np.float64(t_mid_lo),
                        np.float64(delta),
                        np.float64(bw_hi),
                        np.float64(bw_lo),
                        np.float64(inv_bw),
                        np.float64(u_max),
                        np.int64(L),
                        np.int64(n_s),
                        np.int64(n_e),
                        np.int64(terms_per_thread),
                    ),
                )
            if need_chunk_sync and n_e < n_min:
                cp.cuda.Stream.null.synchronize()

        # Batched 1D cuFFT across all 12 Taylor orders
        a_hat = cp.fft.fft(bins, axis=-1)
        del bins, bins_f64

        # Extract indices m = (k - k_c) mod L in order k = 0 .. m_blk - 1
        if k_c > 0:
            f_grid = cp.concatenate((a_hat[:, L - k_c : L], a_hat[:, : m_blk - k_c]), axis=1)
        else:
            f_grid = a_hat[:, :m_blk].copy()
        del a_hat

        # Horner evaluation of sum_{r=0}^{11} F[r, k] * (-i * u_k / u_max)^r
        w = cp.asarray((-1j) * (u / u_max), dtype=cp.complex128)
        s_gpu = f_grid[11].copy()
        for r in range(10, -1, -1):
            s_gpu = s_gpu * w + f_grid[r]
        del f_grid, w

        # Multiply by exp(i * (theta(t_k) mod 2*pi)) and take Re()
        th_hi_np, th_lo_np = _dd_theta_batch(t_hi_blk, t_lo_blk)
        th_mod = cp.asarray(_dd_mod_two_pi_np(th_hi_np, th_lo_np), dtype=cp.float64)
        total = cp.cos(th_mod) * s_gpu.real - cp.sin(th_mod) * s_gpu.imag
        del s_gpu, th_mod

        # Exact boundary correction if N(t) increments inside this sub-block
        if n_max > n_min:
            t_hi_gpu = cp.asarray(t_hi_blk, dtype=cp.float64)
            t_lo_gpu = cp.asarray(t_lo_blk, dtype=cp.float64)
            th_hi_gpu = cp.asarray(th_hi_np, dtype=cp.float64)
            th_lo_gpu = cp.asarray(th_lo_np, dtype=cp.float64)
            n_per_t_gpu = cp.asarray(n_per_t_np, dtype=cp.int64)
            b_blocks = (m_blk + 255) // 256
            if use_onthefly:
                _HARDY_Z_DD_CHUNK_ONTHEFLY_KERNEL(
                    (b_blocks,),
                    (256,),
                    (
                        t_hi_gpu,
                        t_lo_gpu,
                        th_hi_gpu,
                        th_lo_gpu,
                        n_per_t_gpu,
                        total,
                        np.int64(m_blk),
                        np.int64(n_min + 1),
                        np.int64(n_max),
                    ),
                )
            else:
                _HARDY_Z_DD_CHUNK_KERNEL(
                    (b_blocks,),
                    (256,),
                    (
                        t_hi_gpu,
                        t_lo_gpu,
                        th_hi_gpu,
                        th_lo_gpu,
                        n_per_t_gpu,
                        log_hi,
                        log_lo,
                        total,
                        np.int64(m_blk),
                        np.int64(n_min + 1),
                        np.int64(n_max),
                    ),
                )

        # 2 * main_sum + Riemann-Siegel C0(p) remainder
        z_blk = 2.0 * total
        root = cp.asarray(root_np, dtype=cp.float64)
        n_per_t = cp.asarray(n_per_t_np, dtype=cp.int64)
        p = root - n_per_t
        num = cp.cos(TWO_PI * (p * p - p - 1.0 / 16.0))
        den = cp.cos(TWO_PI * p)
        c0 = cp.where(cp.abs(den) < 1e-12, 0.5, num / den)
        sign = cp.where((n_per_t % 2) == 1, 1.0, -1.0)
        z_blk += sign * (root ** -0.5) * c0

        z_all[b_start : b_start + m_blk] = cp.asnumpy(z_blk)

    return z_all, t_hi_all, t_lo_all


def _bisect_roots_batch(a: np.ndarray, b: np.ndarray, za: np.ndarray, use_gpu: bool, iters: int = 36) -> np.ndarray:
    """Vectorized bisection to refine all sign-change brackets simultaneously."""
    if len(a) == 0:
        return np.array([], dtype=np.float64)
    lo = a.copy()
    hi = b.copy()
    zlo = za.copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        zmid = eval_hardy_z_batch(mid, use_gpu=use_gpu)
        same_sign = (zlo * zmid) > 0.0
        lo = np.where(same_sign, mid, lo)
        zlo = np.where(same_sign, zmid, zlo)
        hi = np.where(same_sign, hi, mid)
    return 0.5 * (lo + hi)


def _expected_zero_count(t_start: float, t_end: float) -> Tuple[int, float]:
    """Approximate expected zeros in [t_start, t_end] from the smooth Riemann-von Mangoldt term."""
    th1 = float(riemann_siegel_theta_np(np.array([t_start]), np)[0])
    th2 = float(riemann_siegel_theta_np(np.array([t_end]), np)[0])
    smooth = (th2 - th1) / math.pi
    return round(smooth), smooth


def _riemann_siegel_theta_np(t):
    """Vectorized Riemann-Siegel theta(t) for t > 10."""
    t = np.asarray(t, dtype=np.float64)
    return (
        0.5 * t * np.log(t / (2.0 * np.pi))
        - 0.5 * t
        - (np.pi / 8.0)
        + 1.0 / (48.0 * t)
        + 7.0 / (5760.0 * (t ** 3))
    )


def _find_gram_points(t_start, t_end):
    """Return (k_array, g_array) for all Gram points g_k in [t_start, t_end]."""
    th_start = float(_riemann_siegel_theta_np(t_start))
    th_end = float(_riemann_siegel_theta_np(t_end))
    k_min = int(math.ceil(th_start / math.pi))
    k_max = int(math.floor(th_end / math.pi))
    if k_max < k_min:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    k_arr = np.arange(k_min, k_max + 1, dtype=np.int64)
    targets = k_arr * math.pi

    # Linear initial guess + 3 Newton iterations (converges to FP64 machine precision)
    g = np.linspace(t_start, t_end, len(k_arr), dtype=np.float64)
    for _ in range(3):
        f = _riemann_siegel_theta_np(g) - targets
        df = 0.5 * np.log(g / (2.0 * math.pi))
        g -= f / df

    # Keep strictly inside [t_start, t_end]
    mask = (g >= t_start) & (g <= t_end)
    return k_arr[mask], g[mask]


def _extract_extreme_s_excursions(
    t_vals: np.ndarray,
    s_minus: np.ndarray,
    s_plus: np.ndarray,
    s_threshold: float = 2.0,
    hysteresis: float = 0.5,
) -> List[Tuple[float, float]]:
    """
    Track contiguous excursions where |S(t)| >= s_threshold until |S(t)| drops
    below (s_threshold - hysteresis) or changes sign, returning (t_peak, peak_abs_s)
    for every distinct excursion.
    """
    n = len(t_vals)
    if n == 0:
        return []
    abs_minus = np.abs(s_minus)
    abs_plus = np.abs(s_plus)
    abs_s = np.maximum(abs_minus, abs_plus)
    if float(np.max(abs_s)) < s_threshold:
        return []

    exit_thresh = s_threshold - hysteresis
    dom_val = np.where(abs_plus >= abs_minus, s_plus, s_minus)
    dom_sign = np.where(dom_val >= 0.0, 1, -1)

    excursions: List[Tuple[float, float]] = []
    in_exc = False
    exc_sign = 0
    peak_val = 0.0
    peak_idx = 0

    for i in range(n):
        val = float(abs_s[i])
        sgn = int(dom_sign[i])
        if not in_exc:
            if val >= s_threshold:
                in_exc = True
                exc_sign = sgn
                peak_val = val
                peak_idx = i
        else:
            if val < exit_thresh:
                excursions.append((float(t_vals[peak_idx]), peak_val))
                in_exc = False
            elif sgn != exc_sign:
                excursions.append((float(t_vals[peak_idx]), peak_val))
                if val >= s_threshold:
                    exc_sign = sgn
                    peak_val = val
                    peak_idx = i
                else:
                    in_exc = False
            elif val > peak_val:
                peak_val = val
                peak_idx = i

    if in_exc:
        excursions.append((float(t_vals[peak_idx]), peak_val))

    return excursions


# Tier 1 tail-histogram & waterline constants (must match server aggregation bit-for-bit).
BASELINE_S_THRESHOLD = 2.0
BASELINE_LEHMER_THRESHOLD = 0.05

S_PEAK_HIST_NUM_BINS = 101
S_PEAK_HIST_MIN = 1.50
S_PEAK_HIST_MAX = 6.50
S_PEAK_HIST_STEP = 0.05

LEHMER_LOG_HIST_NUM_BINS = 66
LEHMER_LOG_HIST_MIN_EXP = -9.0
LEHMER_LOG_HIST_MAX_EXP = -1.0
LEHMER_LOG_HIST_STEP = 0.125


def _s_peak_bin_index(val) -> Optional[int]:
    """Map |S(t)| to a 101-bin histogram index for Tier 1 tail statistics."""
    if val is None or isinstance(val, bool):
        return None
    try:
        v = abs(float(val))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v < S_PEAK_HIST_MIN:
        return None
    if v >= S_PEAK_HIST_MAX:
        return S_PEAK_HIST_NUM_BINS - 1
    idx = int(math.floor((v - S_PEAK_HIST_MIN) / S_PEAK_HIST_STEP + 1e-12))
    return min(S_PEAK_HIST_NUM_BINS - 2, max(0, idx))


def _lehmer_log_bin_index(val) -> Optional[int]:
    """Map positive Lehmer gap delta to a 66-bin log10 index for Tier 1 tail statistics."""
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v <= 0.0:
        return None
    if v < 1e-9:
        return 0
    if v >= 0.1:
        return LEHMER_LOG_HIST_NUM_BINS - 1
    log_v = math.log10(v)
    offset = int(math.floor((log_v - LEHMER_LOG_HIST_MIN_EXP) / LEHMER_LOG_HIST_STEP + 1e-12))
    return 1 + min(LEHMER_LOG_HIST_NUM_BINS - 3, max(0, offset))


def _clamp_tier1_waterlines(
    s_threshold: float = BASELINE_S_THRESHOLD,
    lehmer_threshold: float = BASELINE_LEHMER_THRESHOLD,
) -> Tuple[float, float]:
    """Clamp optional Tier 1 waterlines safely against baseline (2.0, 0.05)."""
    try:
        eff_s = float(s_threshold)
        if not math.isfinite(eff_s):
            eff_s = BASELINE_S_THRESHOLD
    except (TypeError, ValueError):
        eff_s = BASELINE_S_THRESHOLD
    eff_s = max(BASELINE_S_THRESHOLD, eff_s)

    try:
        eff_l = float(lehmer_threshold)
        if not math.isfinite(eff_l):
            eff_l = BASELINE_LEHMER_THRESHOLD
    except (TypeError, ValueError):
        eff_l = BASELINE_LEHMER_THRESHOLD
    eff_l = min(BASELINE_LEHMER_THRESHOLD, max(0.0, eff_l))
    return eff_s, eff_l


def _partition_tier1_anomalies(
    anomalies: List[Dict[str, Any]],
    eff_s: float,
    eff_l: float,
    max_lehmer_pairs: int = 20,
) -> Tuple[List[Dict[str, Any]], List[int], List[int]]:
    """Partition baseline-detected Tier 1 anomalies into emitted rows + filtered tail histograms.

    Strict partition (zero double-counting, zero dropped counts):
      - extreme_s: |metric| >= eff_s emitted; 2.0 <= |metric| < eff_s folded into filtered_s_peak_hist.
      - lehmer_pair: 0 < delta <= eff_l kept up to max_lehmer_pairs (tightest first), with any
        cap-overflow pairs and all (eff_l < delta < 0.05) pairs folded into filtered_lehmer_log_hist.
      - All other anomaly types (lehmer_triple, rosser_violation, missing_zeros, RH candidates, etc.)
        are NEVER filtered.
    """
    filtered_s = [0] * S_PEAK_HIST_NUM_BINS
    filtered_l = [0] * LEHMER_LOG_HIST_NUM_BINS
    kept: List[Dict[str, Any]] = []
    lehmer_pair_candidates: List[Tuple[float, int, Dict[str, Any]]] = []

    for seq_idx, item in enumerate(anomalies):
        a_type = item.get("anomaly_type")
        if a_type == "extreme_s":
            try:
                val = abs(float(item.get("metric_value")))
            except (TypeError, ValueError):
                kept.append(item)
                continue
            if not math.isfinite(val):
                kept.append(item)
            elif val >= eff_s:
                kept.append(item)
            elif val >= BASELINE_S_THRESHOLD:
                bin_idx = _s_peak_bin_index(val)
                if bin_idx is not None:
                    filtered_s[bin_idx] += 1
            else:
                kept.append(item)
        elif a_type == "lehmer_pair":
            try:
                delta = float(item.get("metric_value"))
            except (TypeError, ValueError):
                kept.append(item)
                continue
            if not math.isfinite(delta) or delta <= 0.0:
                kept.append(item)
            elif delta <= eff_l:
                lehmer_pair_candidates.append((delta, seq_idx, item))
            elif delta < BASELINE_LEHMER_THRESHOLD:
                bin_idx = _lehmer_log_bin_index(delta)
                if bin_idx is not None:
                    filtered_l[bin_idx] += 1
            else:
                kept.append(item)
        else:
            kept.append(item)

    if lehmer_pair_candidates:
        lehmer_pair_candidates.sort(key=lambda entry: (entry[0], entry[1]))
        cap = max(0, int(max_lehmer_pairs))
        for _delta, _seq, item in lehmer_pair_candidates[:cap]:
            kept.append(item)
        for delta, _seq, _item in lehmer_pair_candidates[cap:]:
            bin_idx = _lehmer_log_bin_index(delta)
            if bin_idx is not None:
                filtered_l[bin_idx] += 1

    return kept, filtered_s, filtered_l


def _collect_lehmer_anomalies(
    t_window: np.ndarray,
    t_right: np.ndarray,
    mean_spacing: float,
    fmt_fn,
    lehmer_threshold: float = 0.05,
    max_items: Optional[int] = 20,
    max_triple_items: Optional[int] = 20,
) -> Tuple[List[Dict[str, Any]], Any]:
    """
    Detect Lehmer pairs and Lehmer triples starting inside [t_start, t_end),
    optionally using right-side overlap zeros so boundary-straddling hits are never missed.
    Hits are sorted by tightest normalized span before optional [:max_items] slicing.
    """
    anomalies: List[Dict[str, Any]] = []
    n_win = len(t_window)
    if n_win == 0:
        return anomalies, None

    t_all = np.concatenate((t_window, t_right)) if len(t_right) > 0 else t_window
    n_all = len(t_all)
    min_gap_norm = None

    n_pairs = min(n_win, n_all - 1)
    if n_pairs > 0:
        pair_norm = (t_all[1 : n_pairs + 1] - t_all[:n_pairs]) / mean_spacing
        min_gap_norm = float(np.min(pair_norm))
        tight_idx = np.flatnonzero(pair_norm < lehmer_threshold)
        if len(tight_idx) > 0:
            order = tight_idx[np.argsort(pair_norm[tight_idx])]
            if max_items is not None:
                order = order[:max_items]
            for idx in order:
                anomalies.append(
                    {
                        "anomaly_type": "lehmer_pair",
                        "t_exact": fmt_fn(float(t_all[idx])),
                        "metric_value": f"{pair_norm[idx]:.8f}",
                    }
                )

    n_triples = min(n_win, n_all - 2)
    if n_triples > 0:
        triple_norm = (t_all[2 : n_triples + 2] - t_all[:n_triples]) / mean_spacing
        t3_idx = np.flatnonzero(triple_norm < lehmer_threshold)
        if len(t3_idx) > 0:
            order3 = t3_idx[np.argsort(triple_norm[t3_idx])]
            if max_triple_items is not None:
                order3 = order3[:max_triple_items]
            for idx in order3:
                anomalies.append(
                    {
                        "anomaly_type": "lehmer_triple",
                        "t_exact": fmt_fn(float(t_all[idx])),
                        "metric_value": f"{triple_norm[idx]:.8f}",
                    }
                )

    return anomalies, min_gap_norm


def _empty_gram_block_hist() -> Dict[str, int]:
    return {"1": 0, "2": 0, "3": 0, "4": 0, "5+": 0}


def _verify_window_gram_turing(t_start, t_end, zeros, use_gpu=True, s_threshold: float = 2.0):
    """
    Verify zero count using good Gram points (Turing's method), compute true max |S(t)|,
    and detect Rosser's rule violations inside Gram blocks.
    """
    zeros_arr = np.asarray(zeros, dtype=np.float64)
    k_arr, g_arr = _find_gram_points(t_start, t_end)

    # Fallback for tiny windows with < 2 Gram points
    if len(g_arr) < 2:
        expected_int, smooth = _expected_zero_count(t_start, t_end)
        ok = len(zeros_arr) >= expected_int - 1
        return {
            "turing_verified": ok,
            "missing_count": max(0, expected_int - len(zeros_arr)),
            "span_expected": expected_int,
            "span_found": len(zeros_arr),
            "max_abs_s": abs(len(zeros_arr) - smooth),
            "max_s_t": t_end,
            "extreme_s_excursions": [],
            "rosser_violations": [],
            "gram_block_hist": _empty_gram_block_hist(),
        }

    # Evaluate Z(g_k) at all Gram points in one batch
    z_gram = eval_hardy_z_batch(g_arr, use_gpu=use_gpu)
    signs = np.where((k_arr & 1) == 0, 1.0, -1.0)
    is_good = (signs * z_gram) > 0.0
    good_idx = np.flatnonzero(is_good)

    if len(good_idx) < 2:
        expected_int, smooth = _expected_zero_count(t_start, t_end)
        return {
            "turing_verified": False,
            "missing_count": max(0, expected_int - len(zeros_arr)),
            "span_expected": expected_int,
            "span_found": len(zeros_arr),
            "max_abs_s": abs(len(zeros_arr) - smooth),
            "max_s_t": t_end,
            "extreme_s_excursions": [],
            "rosser_violations": [],
            "gram_block_hist": _empty_gram_block_hist(),
        }

    # Count zeros before each Gram point
    counts_at_g = np.searchsorted(zeros_arr, g_arr)

    # 1. Total span check between first and last good Gram point
    first_i, last_i = int(good_idx[0]), int(good_idx[-1])
    span_expected = int(k_arr[last_i] - k_arr[first_i])
    span_found = int(counts_at_g[last_i] - counts_at_g[first_i])
    missing_count = max(0, span_expected - span_found)
    turing_verified = span_found >= span_expected

    # 2. Per-Gram-block Rosser violation check (only meaningful when total span is complete)
    rosser_violations = []
    if turing_verified:
        for a_idx, b_idx in zip(good_idx[:-1], good_idx[1:]):
            block_len = int(k_arr[b_idx] - k_arr[a_idx])
            block_zeros = int(counts_at_g[b_idx] - counts_at_g[a_idx])
            deficit = block_len - block_zeros
            if deficit >= 2:
                rosser_violations.append((float(g_arr[a_idx]), deficit))

    gram_block_hist = _empty_gram_block_hist()
    for a_idx, b_idx in zip(good_idx[:-1], good_idx[1:]):
        g_a = float(g_arr[a_idx])
        if t_start <= g_a < t_end:
            block_len = int(k_arr[b_idx] - k_arr[a_idx])
            if block_len > 0:
                gram_block_hist["5+" if block_len >= 5 else str(block_len)] += 1

    # 3. True max |S(t)| using the median integer anchor across good Gram points
    good_offsets = k_arr[good_idx] - counts_at_g[good_idx]
    offset = int(np.rint(np.median(good_offsets)))

    if len(zeros_arr) > 0:
        theta_over_pi = _riemann_siegel_theta_np(zeros_arr) / math.pi
        idx = np.arange(len(zeros_arr), dtype=np.float64)
        s_minus = offset + idx - theta_over_pi
        s_plus = s_minus + 1.0
        abs_s = np.maximum(np.abs(s_minus), np.abs(s_plus))
        best_pos = int(np.argmax(abs_s))
        max_abs_s = float(abs_s[best_pos])
        max_s_t = float(zeros_arr[best_pos])
        extreme_s_excursions = _extract_extreme_s_excursions(
            zeros_arr, s_minus, s_plus, s_threshold=s_threshold
        )
    else:
        max_abs_s = 0.0
        max_s_t = float(t_start)
        extreme_s_excursions = []

    return {
        "turing_verified": turing_verified,
        "missing_count": missing_count,
        "span_expected": span_expected,
        "span_found": span_found,
        "max_abs_s": max_abs_s,
        "max_s_t": max_s_t,
        "extreme_s_excursions": extreme_s_excursions,
        "rosser_violations": rosser_violations,
        "gram_block_hist": gram_block_hist,
    }


_LAGRANGE8_W = np.array([1.0, -7.0, 21.0, -35.0, 35.0, -21.0, 7.0, -1.0], dtype=np.float64)
_LAGRANGE8_M = np.arange(8, dtype=np.float64)
_LAGRANGE8_OFF = np.arange(8, dtype=np.int64)


def _eval_lagrange8_uniform(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate 8-point (degree-7) barycentric Lagrange interpolation on uniform grid y[0..M-1]."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if len(y) < 8:
        return np.interp(x_arr, np.arange(len(y), dtype=np.float64), y)

    i0 = np.clip(np.floor(x_arr).astype(np.int64) - 3, 0, len(y) - 8)
    s = x_arr - i0
    diff = s[:, None] - _LAGRANGE8_M[None, :]
    exact_mask = np.abs(diff) < 1e-14
    safe_diff = np.where(exact_mask, 1.0, diff)
    terms = _LAGRANGE8_W[None, :] / safe_diff
    vals = y[i0[:, None] + _LAGRANGE8_OFF[None, :]]
    out = np.sum(terms * vals, axis=1) / np.sum(terms, axis=1)
    if np.any(exact_mask):
        rows, cols = np.where(exact_mask)
        out[rows] = vals[rows, cols]
    return out


def _bisect_roots_lagrange8(
    sign_idx: np.ndarray,
    z_all: np.ndarray,
    delta: float,
    iters: int = 40,
    dt_origin: float = 0.0,
) -> np.ndarray:
    """Refine sign-change brackets in offset space (dt = t - t_start) via 8-pt Lagrange."""
    if len(sign_idx) == 0:
        return np.empty(0, dtype=np.float64)
    lo = sign_idx.astype(np.float64)
    hi = lo + 1.0
    zlo = z_all[sign_idx]
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        zmid = _eval_lagrange8_uniform(z_all, mid)
        same_sign = (zlo * zmid) > 0.0
        lo = np.where(same_sign, mid, lo)
        zlo = np.where(same_sign, zmid, zlo)
        hi = np.where(same_sign, hi, mid)
    return dt_origin + 0.5 * (lo + hi) * delta


def _recover_subgrid_roots_lagrange8(
    z_all: np.ndarray,
    delta: float,
    max_candidates: int = 32,
    sub_steps: int = 32,
    min_peak: float = 1e-6,
    dt_origin: float = 0.0,
) -> np.ndarray:
    """
    Subdivide same-sign local minima of |z_all| via 8-pt Lagrange interpolation
    to recover tight Lehmer pairs falling between adjacent uniform grid points.
    Only accepts opposite-sign excursions > min_peak (>> 6e-10 interp error).
    """
    if len(z_all) < 8:
        return np.empty(0, dtype=np.float64)
    same_sign = (z_all[:-2] * z_all[1:-1] > 0.0) & (z_all[1:-1] * z_all[2:] > 0.0)
    abs_z = np.abs(z_all)
    local_min = (abs_z[1:-1] < abs_z[:-2]) & (abs_z[1:-1] <= abs_z[2:])
    cand_idx = np.where(same_sign & local_min)[0] + 1
    if len(cand_idx) == 0:
        return np.empty(0, dtype=np.float64)

    order = np.argsort(abs_z[cand_idx])[:max_candidates]
    offsets = np.linspace(-1.0, 1.0, 2 * sub_steps + 1, dtype=np.float64)
    recovered_dt: List[float] = []

    for idx in cand_idx[order]:
        x_sub = float(idx) + offsets
        y_sub = _eval_lagrange8_uniform(z_all, x_sub)
        base_sign = 1.0 if z_all[idx] > 0.0 else -1.0
        opp = -base_sign * y_sub
        if float(np.max(opp)) < min_peak:
            continue
        sc = np.where(y_sub[:-1] * y_sub[1:] <= 0.0)[0]
        if len(sc) == 0:
            continue
        lo = x_sub[sc].copy()
        hi = x_sub[sc + 1].copy()
        zlo = y_sub[sc].copy()
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            zmid = _eval_lagrange8_uniform(z_all, mid)
            same = (zlo * zmid) > 0.0
            lo = np.where(same, mid, lo)
            zlo = np.where(same, zmid, zlo)
            hi = np.where(same, hi, mid)
        recovered_dt.extend((dt_origin + 0.5 * (lo + hi) * delta).tolist())

    return np.array(recovered_dt, dtype=np.float64) if recovered_dt else np.empty(0, dtype=np.float64)


def _verify_window_gram_turing_high_t(
    t_start_str: str,
    t_end_str: str,
    dt_zeros: np.ndarray,
    z_all: np.ndarray,
    delta: float,
    use_gpu: bool = True,
    eval_dt_start: float = 0.0,
    eval_dt_end: float = None,
    use_outer_anchors: bool = None,
    s_threshold: float = 2.0,
) -> Dict[str, Any]:
    """
    High-T Turing verification in offset space (dt = t - t_start).
    Establishes prefix and suffix Turing zones via Trudgian (2011) Theorem 2.2
    integral bounds over consecutive Gram blocks so S(g_first) = 0 and S(g_last) = 0
    are rigorously verified, then requires exact equality span_found == span_expected.
    """
    t_start_d = Decimal(t_start_str)
    t_end_d = Decimal(t_end_str)
    width = float(t_end_d - t_start_d)
    t0_f = float(t_start_d)
    eval_dt_start = float(eval_dt_start)
    if eval_dt_end is None:
        eval_dt_end = eval_dt_start + max(0, len(z_all) - 1) * float(delta) if len(z_all) > 1 else width
    else:
        eval_dt_end = float(eval_dt_end)

    dt_zeros = np.asarray(dt_zeros, dtype=np.float64)
    dps = max(45, int(math.log10(max(10.0, float(t_end_d)))) + 35)

    if HAS_FLINT:
        flint_ctx.dps = dps
        t0 = flint_arb(t_start_str)
        pi_arb = flint_arb.pi()
        th0 = flint_acb(flint_arb("0.25"), t0 * flint_arb("0.5")).lgamma().imag - (t0 * flint_arb("0.5")) * pi_arb.log()
        dth0 = (t0 / (flint_arb("2") * pi_arb)).log() * flint_arb("0.5")
        q = th0 / pi_arb
        q_fl = q.mid().floor() if hasattr(q, "floor") else None
        k_lo = (
            int(q_fl.unique_fmpz())
            if (q_fl is not None and hasattr(q_fl, "unique_fmpz"))
            else int(math.floor(float(q.mid())))
        )
        d1_hi = float(dth0.mid())
        d1_lo = float((dth0 - flint_arb(d1_hi)).mid())
        th0_minus_klo_pi = float((th0 - flint_arb(k_lo) * pi_arb).mid())
    else:
        mpmath.mp.dps = dps
        t0 = mpmath.mpf(t_start_str)
        th0 = mpmath.siegeltheta(t0)
        dth0 = mpmath.mpf("0.5") * mpmath.log(t0 / (2 * mpmath.pi))
        k_lo = int(mpmath.floor(th0 / mpmath.pi))
        d1_hi = float(dth0)
        d1_lo = float(dth0 - mpmath.mpf(d1_hi))
        th0_minus_klo_pi = float(th0 - k_lo * mpmath.pi)

    dth_width = d1_hi * width + (0.25 / t0_f) * width * width
    dth_start = d1_hi * eval_dt_start + (0.25 / t0_f) * eval_dt_start * eval_dt_start
    dth_end = d1_hi * eval_dt_end + (0.25 / t0_f) * eval_dt_end * eval_dt_end

    j_min = int(math.floor((th0_minus_klo_pi + dth_start) / math.pi)) - 2
    j_max = int(math.ceil((th0_minus_klo_pi + dth_end) / math.pi)) + 2
    j_arr = np.arange(j_min, max(j_min, j_max) + 1, dtype=np.int64)
    targets = j_arr * math.pi - th0_minus_klo_pi

    dt_g = targets / d1_hi
    for _ in range(3):
        p_hi, p_err = _np_two_prod(d1_hi, dt_g)
        f = p_hi + (p_err + d1_lo * dt_g + (0.25 / t0_f) * dt_g * dt_g - (dt_g ** 3) / (12.0 * t0_f * t0_f)) - targets
        df = d1_hi + (0.5 / t0_f) * dt_g
        dt_g -= f / df

    mask = (dt_g >= eval_dt_start) & (dt_g <= eval_dt_end)
    k_arr = k_lo + j_arr[mask]
    dt_g = dt_g[mask]

    smooth = dth_width / math.pi
    expected_int = round(smooth)
    win_end_strict = eval_dt_end > width + 1e-12
    win_mask_all = (dt_zeros >= 0.0) & (dt_zeros < width if win_end_strict else dt_zeros <= width)
    n_win_zeros = int(np.count_nonzero(win_mask_all))

    if len(dt_g) < 2:
        ok = n_win_zeros >= expected_int - 1
        return {
            "turing_verified": ok,
            "anchors_verified": False,
            "missing_count": max(0, expected_int - n_win_zeros),
            "span_expected": expected_int,
            "span_found": n_win_zeros,
            "max_abs_s": abs(n_win_zeros - smooth),
            "max_s_dt": width,
            "extreme_s_excursions": [],
            "rosser_violations": [],
            "deficit_blocks": [],
            "offset": 0,
            "k_lo": k_lo,
            "g_first_dt": None,
            "g_last_dt": None,
            "gram_block_hist": _empty_gram_block_hist(),
        }

    # Fast 8-pt Lagrange evaluation of Z(g_k); oracle-check any ambiguous near-zero points
    z_gram = _eval_lagrange8_uniform(z_all, (dt_g - eval_dt_start) / delta)
    ambig = np.flatnonzero(np.abs(z_gram) < 1e-7)
    if len(ambig) > 0:
        if HAS_FLINT and len(ambig) <= 8:
            arb_dps = max(35, int(math.log10(max(10.0, float(t_end_d)))) + 20)
            for idx_a in ambig:
                t_exact_str = str(t_start_d + Decimal(f"{float(dt_g[idx_a]):.15f}"))
                z_gram[idx_a] = float(_hardy_z_arb(t_exact_str, dps=arb_dps).mid())
        else:
            t0_hi = float(t_start_d)
            t0_lo = float(t_start_d - Decimal.from_float(t0_hi))
            g_hi, g_lo = _np_dd_add(t0_hi, t0_lo, dt_g[ambig], np.zeros_like(dt_g[ambig]))
            z_gram[ambig] = eval_hardy_z_batch(g_hi, use_gpu=use_gpu, t_lo_vals=g_lo)

    signs = np.where((k_arr & 1) == 0, 1.0, -1.0)
    is_good = (signs * z_gram) > 0.0
    good_idx = np.flatnonzero(is_good)
    anchor_safe = np.abs(z_gram) >= 1e-7

    if len(good_idx) < 2:
        return {
            "turing_verified": False,
            "anchors_verified": False,
            "missing_count": max(0, expected_int - n_win_zeros),
            "span_expected": expected_int,
            "span_found": n_win_zeros,
            "max_abs_s": abs(n_win_zeros - smooth),
            "max_s_dt": width,
            "extreme_s_excursions": [],
            "rosser_violations": [],
            "deficit_blocks": [],
            "offset": 0,
            "k_lo": k_lo,
            "g_first_dt": None,
            "g_last_dt": None,
            "gram_block_hist": _empty_gram_block_hist(),
        }

    counts_at_g = np.searchsorted(dt_zeros, dt_g)
    z_cumsum = np.empty(len(dt_zeros) + 1, dtype=np.float64)
    z_cumsum[0] = 0.0
    if len(dt_zeros) > 0:
        np.cumsum(dt_zeros, out=z_cumsum[1:])

    # Trudgian (2011) Theorem 2.2: |integral_{t1}^{t2} S(t) dt| <= 2.067 + 0.059 * ln(t2) (t2 > t1 > 168*pi)
    t_max_eval = max(168.0 * math.pi + 1.0, t0_f + eval_dt_end)
    c_turing = 2.067 + 0.059 * math.log(t_max_eval) + 1e-4
    d1_total = d1_hi + d1_lo
    inv_2t0 = 0.5 / t0_f
    inv_4t0_sq = 0.25 / (t0_f * t0_f)
    inv_12t0 = 1.0 / (12.0 * t0_f)
    inv_pi = 1.0 / math.pi
    max_zone_blocks = 256

    def _theta_rel_int(u_a, L):
        d_loc = d1_total + inv_2t0 * u_a - inv_4t0_sq * (u_a * u_a)
        return (0.5 * d_loc * (L * L) + inv_12t0 * (L * L * L)) * inv_pi

    def _prove_s_le_0(g_pos: int) -> bool:
        i = int(good_idx[g_pos])
        end_pos = min(len(good_idx), g_pos + 1 + max_zone_blocks)
        if end_pos <= g_pos + 1:
            return False
        j_i = good_idx[g_pos + 1 : end_pos]
        u_a = float(dt_g[i])
        c_a = int(counts_at_g[i])
        sum_a = float(z_cumsum[c_a])
        u_b = dt_g[j_i]
        c_b = counts_at_g[j_i]
        L = u_b - u_a
        sum_rem = (c_b - c_a) * u_b - (z_cumsum[c_b] - sum_a)
        i_fwd = sum_rem - _theta_rel_int(u_a, L)
        s_upper = (c_turing - i_fwd) / L
        return bool(np.any(s_upper < 2.0 - 1e-4))

    def _prove_s_ge_0(g_pos: int) -> bool:
        i = int(good_idx[g_pos])
        start_pos = max(0, g_pos - max_zone_blocks)
        if g_pos <= start_pos:
            return False
        j_i = good_idx[start_pos:g_pos]
        u_b = float(dt_g[i])
        k_b = int(k_arr[i])
        c_b = int(counts_at_g[i])
        sum_b = float(z_cumsum[c_b])
        u_a = dt_g[j_i]
        k_a = k_arr[j_i]
        c_a = counts_at_g[j_i]
        L = u_b - u_a
        sum_lead = (sum_b - z_cumsum[c_a]) - (c_b - c_a) * u_a
        theta_int_bwd = (k_b - k_a) * L - _theta_rel_int(u_a, L)
        i_bwd = theta_int_bwd - sum_lead
        s_lower = (-c_turing - i_bwd) / L
        return bool(np.any(s_lower > -2.0 + 1e-4))

    mean_gap_est = math.pi / d1_hi
    if use_outer_anchors is None:
        outer_mode = (
            (eval_dt_start <= -20.0 * mean_gap_est)
            and (eval_dt_end >= width + 20.0 * mean_gap_est)
            and (t0_f + eval_dt_start > 168.0 * math.pi)
        )
    else:
        outer_mode = bool(use_outer_anchors) and (t0_f + eval_dt_start > 168.0 * math.pi)

    first_gpos = None
    last_gpos = None
    good_dt = dt_g[good_idx]

    if outer_mode:
        # Prefix anchor: last Turing-verified good Gram point at or before dt = 0.0
        left_positions = np.flatnonzero(good_dt <= 0.0)
        for g_pos in reversed(left_positions.tolist()):
            if anchor_safe[good_idx[g_pos]] and _prove_s_ge_0(g_pos) and _prove_s_le_0(g_pos):
                first_gpos = g_pos
                break

        # Suffix anchor: first Turing-verified good Gram point at or after dt = width
        right_positions = np.flatnonzero(good_dt >= width)
        for g_pos in right_positions.tolist():
            if anchor_safe[good_idx[g_pos]] and _prove_s_le_0(g_pos) and _prove_s_ge_0(g_pos):
                last_gpos = g_pos
                break
    else:
        # Interior prefix/suffix Turing zones inside [0, width]
        prefix_limit = min(0.45 * width, max(12.0, 64.0 * mean_gap_est))
        suffix_limit = max(0.55 * width, width - max(12.0, 64.0 * mean_gap_est))
        left_positions = np.flatnonzero((good_dt >= 0.0) & (good_dt <= prefix_limit))
        for g_pos in left_positions.tolist():
            if anchor_safe[good_idx[g_pos]] and _prove_s_ge_0(g_pos) and _prove_s_le_0(g_pos):
                first_gpos = g_pos
                break

        right_positions = np.flatnonzero((good_dt >= suffix_limit) & (good_dt <= width))
        for g_pos in reversed(right_positions.tolist()):
            if anchor_safe[good_idx[g_pos]] and _prove_s_le_0(g_pos) and _prove_s_ge_0(g_pos):
                last_gpos = g_pos
                break

    if first_gpos is not None and last_gpos is not None and first_gpos < last_gpos:
        anchors_verified = True
        first_i = int(good_idx[first_gpos])
        last_i = int(good_idx[last_gpos])
        span_expected = int(k_arr[last_i] - k_arr[first_i])
        span_found = int(counts_at_g[last_i] - counts_at_g[first_i])
        missing_count = max(0, span_expected - span_found)
        turing_verified = span_found == span_expected
        g_first_dt = float(dt_g[first_i])
        g_last_dt = float(dt_g[last_i])
    else:
        anchors_verified = False
        first_i, last_i = int(good_idx[0]), int(good_idx[-1])
        span_expected = int(k_arr[last_i] - k_arr[first_i])
        span_found = int(counts_at_g[last_i] - counts_at_g[first_i])
        missing_count = max(2, span_expected - span_found)
        turing_verified = False
        g_first_dt = float(dt_g[good_idx[first_gpos]]) if first_gpos is not None else None
        g_last_dt = float(dt_g[good_idx[last_gpos]]) if last_gpos is not None else None

    # Per-Gram-block Rosser violation check strictly between verified Turing anchors
    rosser_violations: List[Tuple[float, int]] = []
    deficit_blocks: List[Tuple[float, float, int]] = []
    if turing_verified:
        block_good = good_idx[first_gpos : last_gpos + 1]
        for a_idx, b_idx in zip(block_good[:-1], block_good[1:]):
            block_len = int(k_arr[b_idx] - k_arr[a_idx])
            block_zeros = int(counts_at_g[b_idx] - counts_at_g[a_idx])
            deficit = block_len - block_zeros
            if deficit >= 2:
                g_dt = float(dt_g[a_idx])
                if 0.0 <= g_dt < width or (not win_end_strict and g_dt == width):
                    rosser_violations.append((g_dt, deficit))
    elif missing_count > 0:
        # Isolate candidate deficit Gram blocks (prioritizing uncompensated deficits)
        block_good = (
            good_idx[first_gpos : last_gpos + 1]
            if (anchors_verified and first_gpos is not None and last_gpos is not None)
            else good_idx
        )
        block_records: List[Tuple[float, float, int]] = []
        for a_idx, b_idx in zip(block_good[:-1], block_good[1:]):
            block_len = int(k_arr[b_idx] - k_arr[a_idx])
            block_zeros = int(counts_at_g[b_idx] - counts_at_g[a_idx])
            block_records.append((float(dt_g[a_idx]), float(dt_g[b_idx]), block_len - block_zeros))
        uncomp: List[Tuple[float, float, int]] = []
        comp: List[Tuple[float, float, int]] = []
        for bi, (ga_dt, gb_dt, deficit) in enumerate(block_records):
            if deficit < 2:
                continue
            prev_surplus = bi > 0 and block_records[bi - 1][2] <= -2
            next_surplus = (bi + 1) < len(block_records) and block_records[bi + 1][2] <= -2
            if not (prev_surplus or next_surplus):
                uncomp.append((ga_dt, gb_dt, deficit))
            else:
                comp.append((ga_dt, gb_dt, deficit))
        deficit_blocks = uncomp + comp

    # Exact S(t) offset anchored to verified S(g_first) = 0 (unaffected by local |S(t)| >= 2 excursions)
    if turing_verified:
        offset = int((k_arr[first_i] - k_lo) - counts_at_g[first_i])
    else:
        good_offsets = (k_arr[good_idx] - k_lo) - counts_at_g[good_idx]
        offset = int(np.rint(np.median(good_offsets)))

    if len(dt_zeros) > 0:
        p_hi, p_err = _np_two_prod(d1_hi, dt_zeros)
        dth_z = p_hi + (p_err + d1_lo * dt_zeros + (0.25 / t0_f) * dt_zeros * dt_zeros - (dt_zeros ** 3) / (12.0 * t0_f * t0_f))
        rel_theta_over_pi = (th0_minus_klo_pi + dth_z) / math.pi
        idx = np.arange(len(dt_zeros), dtype=np.float64)
        s_minus_all = offset + idx - rel_theta_over_pi
        s_plus_all = s_minus_all + 1.0

        dt_win = dt_zeros[win_mask_all]
        s_minus_win = s_minus_all[win_mask_all]
        s_plus_win = s_plus_all[win_mask_all]
        if len(dt_win) > 0:
            abs_s_win = np.maximum(np.abs(s_minus_win), np.abs(s_plus_win))
            best_pos = int(np.argmax(abs_s_win))
            max_abs_s = float(abs_s_win[best_pos])
            max_s_dt = float(dt_win[best_pos])
            extreme_s_excursions = _extract_extreme_s_excursions(
                dt_win, s_minus_win, s_plus_win, s_threshold=s_threshold
            )
        else:
            max_abs_s = 0.0
            max_s_dt = 0.0
            extreme_s_excursions = []
    else:
        max_abs_s = 0.0
        max_s_dt = 0.0
        extreme_s_excursions = []

    gram_block_hist = _empty_gram_block_hist()
    hist_good = (
        good_idx[first_gpos : last_gpos + 1]
        if (anchors_verified and first_gpos is not None and last_gpos is not None)
        else good_idx
    )
    for a_idx, b_idx in zip(hist_good[:-1], hist_good[1:]):
        g_dt = float(dt_g[a_idx])
        if 0.0 <= g_dt < width:
            block_len = int(k_arr[b_idx] - k_arr[a_idx])
            if block_len > 0:
                gram_block_hist["5+" if block_len >= 5 else str(block_len)] += 1

    return {
        "turing_verified": turing_verified,
        "anchors_verified": anchors_verified,
        "missing_count": missing_count,
        "span_expected": span_expected,
        "span_found": span_found,
        "max_abs_s": max_abs_s,
        "max_s_dt": max_s_dt,
        "extreme_s_excursions": extreme_s_excursions,
        "rosser_violations": rosser_violations,
        "deficit_blocks": deficit_blocks,
        "offset": offset,
        "k_lo": k_lo,
        "g_first_dt": g_first_dt,
        "g_last_dt": g_last_dt,
        "gram_block_hist": gram_block_hist,
    }


def _compute_pair_correlation_hist(
    dt_zeros: np.ndarray,
    mean_spacing: float,
    num_bins: int = PAIR_CORR_NUM_BINS,
    u_max: float = PAIR_CORR_U_MAX,
) -> List[int]:
    """Count ordered pairs (j > i) with normalized distance u in [0, u_max)."""
    z = np.asarray(dt_zeros, dtype=np.float64)
    n = len(z)
    if n < 2 or mean_spacing <= 0.0 or not math.isfinite(mean_spacing):
        return [0] * num_bins
    if np.any(np.diff(z) < 0.0):
        z = np.sort(z)

    counts = np.zeros(num_bins, dtype=np.int64)
    inv_ms = 1.0 / float(mean_spacing)
    scale = float(num_bins) / float(u_max)
    for k in range(1, n):
        u = (z[k:] - z[:-k]) * inv_ms
        if float(np.min(u)) >= u_max:
            break
        valid = u[(u >= 0.0) & (u < u_max)]
        if valid.size > 0:
            bins = np.floor(valid * scale).astype(np.int64)
            bins = np.minimum(bins, num_bins - 1)
            counts += np.bincount(bins, minlength=num_bins)
    return counts.tolist()


def _compute_fourier_prime_spectrum(
    t_start_str: str,
    dt_zeros: np.ndarray,
    use_gpu: bool = True,
) -> List[float]:
    """
    Phase-exact Fourier Prime-Spectrum F(x_m) = sum_n cos(x_m * (t_start + dt_n))
    on the fixed 512-point grid x_m = 0.5 + m * (4.7 - 0.5) / 511.

    Reduces phi_0(x_m) = (x_m * Decimal(t_start_str)) mod (2*pi) once per window
    in >=55-digit Decimal to preserve full phase precision at T >= 3e12+.
    """
    dt_arr = np.asarray(dt_zeros, dtype=np.float64)
    n = len(dt_arr)
    if n == 0:
        return [0.0] * FOURIER_NUM_POINTS

    t_start_clean = str(t_start_str).strip()
    with localcontext() as ctx:
        ctx.prec = max(55, len(t_start_clean) + 30)
        t0_d = Decimal(t_start_clean)
        phi0 = np.array(
            [float((x_d * t0_d) % _TWO_PI_60) for x_d in _FOURIER_X_DEC],
            dtype=np.float64,
        )

    if use_gpu and HAS_CUPY and _FOURIER_SPECTRUM_KERNEL is not None:
        if _FOURIER_GPU_SCRATCH["x"] is None:
            _FOURIER_GPU_SCRATCH["x"] = cp.asarray(FOURIER_X_GRID, dtype=cp.float64)
            _FOURIER_GPU_SCRATCH["cos"] = cp.empty(FOURIER_NUM_POINTS, dtype=cp.float64)
            _FOURIER_GPU_SCRATCH["sin"] = cp.empty(FOURIER_NUM_POINTS, dtype=cp.float64)

        dt_buf = _FOURIER_GPU_SCRATCH["dt"]
        if dt_buf is None or dt_buf.size < n:
            cap = 1 << max(13, (n - 1).bit_length())  # >= 8192 elems, power-of-2
            _FOURIER_GPU_SCRATCH["dt"] = None
            dt_buf = cp.empty(cap, dtype=cp.float64)
            _FOURIER_GPU_SCRATCH["dt"] = dt_buf

        dt_contig = np.ascontiguousarray(dt_arr, dtype=np.float64)
        dt_buf[:n].set(dt_contig)

        _FOURIER_SPECTRUM_KERNEL(
            (FOURIER_NUM_POINTS,),
            (128,),
            (
                _FOURIER_GPU_SCRATCH["x"],
                dt_buf,
                _FOURIER_GPU_SCRATCH["cos"],
                _FOURIER_GPU_SCRATCH["sin"],
                np.int64(n),
            ),
        )
        sum_cos = cp.asnumpy(_FOURIER_GPU_SCRATCH["cos"])
        sum_sin = cp.asnumpy(_FOURIER_GPU_SCRATCH["sin"])
    else:
        chunk_size = 2048
        x_col = FOURIER_X_GRID[:, None]
        sum_cos = np.zeros(FOURIER_NUM_POINTS, dtype=np.float64)
        sum_sin = np.zeros(FOURIER_NUM_POINTS, dtype=np.float64)
        for i in range(0, n, chunk_size):
            angles = x_col * dt_arr[i : i + chunk_size][None, :]
            sum_cos += np.sum(np.cos(angles), axis=1)
            sum_sin += np.sum(np.sin(angles), axis=1)

    res = np.cos(phi0) * sum_cos - np.sin(phi0) * sum_sin
    return [float(v) for v in res.tolist()]


def _build_telemetry_and_anomalies(
    zeros: np.ndarray,
    z_grid: np.ndarray,
    t_start: float,
    t_end: float,
    elapsed: float,
    lehmer_threshold: float = 0.05,
    s_threshold: float = 2.0,
    use_gpu: bool = True,
    right_overlap_zeros: np.ndarray = None,
    t_start_str: Optional[str] = None,
    include_filtered_hists: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], bool]:
    """Compute compact ML telemetry, GUE spacing histogram, and flag anomalies."""
    zeros_found = int(len(zeros))
    eff_s, eff_l = _clamp_tier1_waterlines(s_threshold, lehmer_threshold)

    # Mean spacing at window midpoint: 2pi / ln(t / 2pi)
    t_mid = max(14.0, 0.5 * (t_start + t_end))
    mean_spacing = TWO_PI / math.log(t_mid / TWO_PI)

    anomalies: List[Dict[str, Any]] = []
    min_gap_norm = None
    hist_counts = [0] * 40  # 40 bins from 0.0 to 4.0 in steps of 0.1

    if zeros_found >= 2:
        gaps = np.diff(zeros)
        norm_gaps = gaps / mean_spacing
        counts, _ = np.histogram(norm_gaps, bins=40, range=(0.0, 4.0))
        hist_counts = counts.tolist()

    t_right = (
        np.asarray(right_overlap_zeros, dtype=np.float64)
        if right_overlap_zeros is not None and len(right_overlap_zeros) > 0
        else np.empty(0, dtype=np.float64)
    )
    lehmer_hits, min_gap_norm = _collect_lehmer_anomalies(
        zeros,
        t_right,
        mean_spacing,
        lambda v: f"{v:.12f}",
        lehmer_threshold=BASELINE_LEHMER_THRESHOLD if include_filtered_hists else lehmer_threshold,
        max_items=None if include_filtered_hists else 20,
    )
    anomalies.extend(lehmer_hits)

    gram = _verify_window_gram_turing(
        t_start,
        t_end,
        zeros,
        use_gpu=use_gpu,
        s_threshold=BASELINE_S_THRESHOLD if include_filtered_hists else s_threshold,
    )
    turing_verified = gram["turing_verified"]
    max_abs_s = gram["max_abs_s"]

    if not turing_verified and gram["missing_count"] > 0:
        anomalies.append(
            {
                "anomaly_type": "missing_zeros",
                "t_exact": f"{t_start:.12f}",
                "metric_value": f"found={gram['span_found']},expected={gram['span_expected']}",
            }
        )

    if turing_verified:
        for peak_t, peak_s in gram.get("extreme_s_excursions", []):
            anomalies.append(
                {
                    "anomaly_type": "extreme_s",
                    "t_exact": f"{peak_t:.12f}",
                    "metric_value": f"{peak_s:.6f}",
                }
            )

    for g_t, deficit in gram["rosser_violations"]:
        if deficit >= 4:
            anomalies.append(
                {
                    "anomaly_type": "rosser_violation",
                    "t_exact": f"{g_t:.12f}",
                    "metric_value": str(deficit),
                }
            )

    filtered_s_peak_hist: Optional[List[int]] = None
    filtered_lehmer_log_hist: Optional[List[int]] = None
    if include_filtered_hists:
        anomalies, fs_hist, fl_hist = _partition_tier1_anomalies(
            anomalies, eff_s, eff_l, max_lehmer_pairs=20
        )
        if turing_verified:
            filtered_s_peak_hist = fs_hist
            filtered_lehmer_log_hist = fl_hist

    # Deterministic SHA-256 fingerprint of the detected zeros
    h = hashlib.sha256()
    for z_val in zeros:
        h.update(f"{z_val:.9f}\n".encode("ascii"))

    pair_corr_histogram = None
    fourier_cos = None
    gram_block_hist = gram.get("gram_block_hist") if turing_verified else None
    if zeros_found >= 2 and turing_verified:
        t0_str = t_start_str if t_start_str is not None else repr(float(t_start))
        dt_zeros = np.asarray(zeros, dtype=np.float64) - float(t_start)
        pair_corr_histogram = _compute_pair_correlation_hist(dt_zeros, mean_spacing)
        fourier_cos = _compute_fourier_prime_spectrum(t0_str, dt_zeros, use_gpu=use_gpu)

    telemetry = {
        "max_abs_z": float(np.max(np.abs(z_grid))) if len(z_grid) else 0.0,
        "max_abs_s": float(max_abs_s),
        "min_gap_normalized": min_gap_norm,
        "spacing_histogram": hist_counts,
        "pair_corr_histogram": pair_corr_histogram,
        "fourier_cos": fourier_cos,
        "gram_block_hist": gram_block_hist,
        "filtered_s_peak_hist": filtered_s_peak_hist,
        "filtered_lehmer_log_hist": filtered_lehmer_log_hist,
        "result_hash": h.hexdigest(),
        "compute_seconds": round(elapsed, 4),
    }
    return telemetry, anomalies, turing_verified


def _find_suspect_brackets(
    grid: np.ndarray, z_all: np.ndarray, max_brackets: int = 8
) -> List[List[str]]:
    """
    Locate narrow [t_lo, t_hi] brackets where Z(t) approaches zero without crossing.
    Sorted by smallest |Z(t)| so Tier 2 checks the most likely missed Lehmer pairs first.
    """
    if len(grid) < 3:
        return []
    same_sign = (z_all[:-2] * z_all[1:-1] > 0.0) & (z_all[1:-1] * z_all[2:] > 0.0)
    abs_z = np.abs(z_all)
    # Strict '<' on the left prevents adjacent indices from creating overlapping brackets
    local_min = (abs_z[1:-1] < abs_z[:-2]) & (abs_z[1:-1] <= abs_z[2:])
    cand_idx = np.where(same_sign & local_min)[0] + 1
    if len(cand_idx) == 0:
        return []

    order = np.argsort(abs_z[cand_idx])[:max_brackets]
    return [
        [f"{grid[idx - 1]:.12f}", f"{grid[idx + 1]:.12f}"]
        for idx in cand_idx[order]
    ]


def _format_zeta_decimal(val: Decimal) -> str:
    """Format a finite Decimal as an exact plain fixed-point string (never scientific notation)."""
    with localcontext() as ctx:
        ctx.prec = 64
        d = val if isinstance(val, Decimal) else Decimal(str(val).strip())
        if d == 0:
            return "0"
        s = format(d, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s or "0"


def _choose_slice_width(
    t_start_d: Decimal,
    prefer_gpu: bool,
    slice_width_override: Optional[int] = None,
) -> int:
    """Select the internal Tier 1 slice width for super-window partitioning."""
    if slice_width_override is not None and int(slice_width_override) > 0:
        return int(slice_width_override)

    raw_env = (os.environ.get("ZETA_SLICE_WIDTH") or "").strip()
    if raw_env:
        try:
            env_val = int(raw_env)
            if env_val > 0:
                return env_val
        except ValueError:
            pass

    if prefer_gpu and HAS_CUPY:
        if t_start_d < Decimal("1e14"):
            return 900
        if t_start_d < Decimal("1e17"):
            return 2700
        return 900

    return 900


def _compute_stitched_result_hash(
    t_start_str: str,
    t_end_str: str,
    zeros_found: int,
    turing_verified: bool,
    spacing_histogram: List[int],
    max_abs_s: float,
    min_gap_normalized: Optional[float],
) -> str:
    """Deterministic, slice-width-independent 16-char SHA-256 hex digest for super-windows."""
    summary = {
        "t_start": str(t_start_str).strip(),
        "t_end": str(t_end_str).strip(),
        "zeros_found": int(zeros_found),
        "turing_verified": bool(turing_verified),
        "spacing_histogram": [int(v) for v in spacing_histogram],
        "max_abs_s": round(float(max_abs_s), 6),
        "min_gap_normalized": (
            round(float(min_gap_normalized), 6)
            if min_gap_normalized is not None
            else None
        ),
    }
    encoded = json.dumps(summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _anomaly_sort_key(item: Dict[str, Any]):
    raw_t = str(item.get("t_exact", "")).strip()
    try:
        with localcontext() as ctx:
            ctx.prec = 64
            t_dec = Decimal(raw_t)
        return (0, t_dec, str(item.get("anomaly_type", "")), str(item.get("metric_value", "")))
    except (InvalidOperation, ValueError):
        return (1, Decimal(0), raw_t, str(item.get("anomaly_type", "")))


def _sweep_single_slice_tier1(
    t_start_str: str,
    t_end_str: str,
    samples_per_mean_gap: int = 16,
    batch_size: int = 2048,
    prefer_gpu: bool = True,
    force_cufft: bool = False,
    lehmer_threshold: float = 0.05,
    s_threshold: float = 2.0,
    _edge_capture: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Single-slice Tier 1 bulk sweeper on Re(s) = 1/2 (core kernel path)."""
    t0 = time.perf_counter()
    t_start_d = Decimal(t_start_str)
    t_end_d = Decimal(t_end_str)
    t_start = float(t_start_d)
    t_end = float(t_end_d)

    use_gpu = bool(prefer_gpu and HAS_CUPY)
    method = "odlyzko_cuda_fp64" if use_gpu else "odlyzko_cpu_fp64"

    t_ref = max(14.0, t_end)
    mean_gap = TWO_PI / math.log(t_ref / TWO_PI)
    step = mean_gap / float(samples_per_mean_gap)
    width = float(t_end_d - t_start_d)
    num_points = max(16, int(math.ceil(width / step)) + 1)

    use_cufft = use_gpu and _OS_BIN_KERNEL is not None and (force_cufft or t_end >= 1e10)

    if use_cufft:
        delta = width / float(num_points - 1) if num_points > 1 else width
        lehmer_overlap_dist = 2.0 * mean_gap
        lehmer_overlap_steps = max(2, int(math.ceil(lehmer_overlap_dist / delta)))

        # Adaptive Turing outer-anchor padding within existing power-of-2 FFT headroom
        # (oversample=4). If < 20 mean gaps of free headroom per side exist on a large
        # window, fall back cleanly to interior prefix/suffix Turing zones with only
        # the ~2 mean-gap right overlap for Lehmer boundary detection.
        pad_target_steps = int(math.ceil(32.0 * mean_gap / delta))
        min_outer_pad_steps = int(math.ceil(20.0 * mean_gap / delta))
        l_base = 1 << (max(64, 4 * num_points) - 1).bit_length()
        max_pts_same_l = l_base // 4
        free_steps_per_side = max(0, (max_pts_same_l - num_points) // 2)
        can_left_pad = (t_start - pad_target_steps * delta) > (168.0 * math.pi + 10.0)

        if can_left_pad and free_steps_per_side >= min_outer_pad_steps:
            pad_left_steps = min(pad_target_steps, free_steps_per_side)
            pad_right_steps = max(lehmer_overlap_steps, min(pad_target_steps, free_steps_per_side))
            use_outer_anchors = True
        elif can_left_pad and num_points < 4096:
            pad_left_steps = pad_target_steps
            pad_right_steps = max(lehmer_overlap_steps, pad_target_steps)
            use_outer_anchors = True
        else:
            pad_left_steps = 0
            pad_right_steps = lehmer_overlap_steps
            use_outer_anchors = False

        total_points = pad_left_steps + num_points + pad_right_steps
        with localcontext() as ctx:
            ctx.prec = max(45, len(t_start_str) + 25)
            delta_d = Decimal.from_float(delta)
            t_eval_start_d = t_start_d - Decimal(pad_left_steps) * delta_d
        eval_dt_start = -float(pad_left_steps) * delta
        eval_dt_end = eval_dt_start + float(total_points - 1) * delta

        z_all, _, _ = eval_hardy_z_odlyzko_cufft(str(t_eval_start_d), delta, total_points)

        sign_changes = np.where(z_all[:-1] * z_all[1:] <= 0.0)[0]
        dt_all = _bisect_roots_lagrange8(
            sign_changes, z_all, delta, dt_origin=eval_dt_start
        )

        eff_s, eff_l = _clamp_tier1_waterlines(s_threshold, lehmer_threshold)
        gram = _verify_window_gram_turing_high_t(
            t_start_str,
            t_end_str,
            dt_all,
            z_all,
            delta,
            use_gpu=use_gpu,
            eval_dt_start=eval_dt_start,
            eval_dt_end=eval_dt_end,
            use_outer_anchors=use_outer_anchors,
            s_threshold=BASELINE_S_THRESHOLD,
        )
        if not gram["turing_verified"] and gram["missing_count"] > 0:
            extra_dt = _recover_subgrid_roots_lagrange8(
                z_all,
                delta,
                max_candidates=max(24, gram["missing_count"] * 6),
                dt_origin=eval_dt_start,
            )
            if len(extra_dt) > 0:
                dt_all = np.sort(np.concatenate((dt_all, extra_dt)))
                gram = _verify_window_gram_turing_high_t(
                    t_start_str,
                    t_end_str,
                    dt_all,
                    z_all,
                    delta,
                    use_gpu=use_gpu,
                    eval_dt_start=eval_dt_start,
                    eval_dt_end=eval_dt_end,
                    use_outer_anchors=use_outer_anchors,
                    s_threshold=BASELINE_S_THRESHOLD,
                )

        elapsed = time.perf_counter() - t0
        turing_verified = gram["turing_verified"]
        max_abs_s = gram["max_abs_s"]

        # Partition roots: strictly [0, width) for counts/histogram/hash; right overlap for Lehmer straddling
        dt_zeros = dt_all[(dt_all >= 0.0) & (dt_all < width)]
        dt_right = dt_all[(dt_all >= width) & (dt_all <= width + lehmer_overlap_dist)]
        zeros_found = int(len(dt_zeros))

        t_mid = max(14.0, 0.5 * (t_start + t_end))
        mean_spacing = TWO_PI / math.log(t_mid / TWO_PI)

        anomalies: List[Dict[str, Any]] = []
        hist_counts = [0] * 40

        def _fmt_t(dt_val: float, digits: int = 12) -> str:
            return f"{t_start_d + Decimal(f'{dt_val:.{digits}f}'):.{digits}f}"

        if zeros_found >= 2:
            gaps = np.diff(dt_zeros)
            norm_gaps = gaps / mean_spacing
            counts, _ = np.histogram(norm_gaps, bins=40, range=(0.0, 4.0))
            hist_counts = counts.tolist()

        lehmer_hits, min_gap_norm = _collect_lehmer_anomalies(
            dt_zeros,
            dt_right,
            mean_spacing,
            lambda v: _fmt_t(v, 12),
            lehmer_threshold=BASELINE_LEHMER_THRESHOLD,
            max_items=None,
        )
        anomalies.extend(lehmer_hits)

        if not turing_verified and (
            gram["missing_count"] > 0 or gram["span_found"] != gram["span_expected"]
        ):
            anomalies.append(
                {
                    "anomaly_type": "missing_zeros",
                    "t_exact": _fmt_t(0.0, 12),
                    "metric_value": f"found={gram['span_found']},expected={gram['span_expected']}",
                }
            )
        if turing_verified:
            for peak_dt, peak_s in gram.get("extreme_s_excursions", []):
                anomalies.append(
                    {
                        "anomaly_type": "extreme_s",
                        "t_exact": _fmt_t(peak_dt, 12),
                        "metric_value": f"{peak_s:.6f}",
                    }
                )
        for g_dt, deficit in gram["rosser_violations"]:
            if deficit >= 4:
                anomalies.append(
                    {
                        "anomaly_type": "rosser_violation",
                        "t_exact": _fmt_t(g_dt, 12),
                        "metric_value": str(deficit),
                    }
                )

        anomalies, fs_hist, fl_hist = _partition_tier1_anomalies(
            anomalies, eff_s, eff_l, max_lehmer_pairs=20
        )
        filtered_s_peak_hist = fs_hist if turing_verified else None
        filtered_lehmer_log_hist = fl_hist if turing_verified else None

        h = hashlib.sha256()
        for dt_z in dt_zeros:
            h.update(f"{_fmt_t(float(dt_z), 9)}\n".encode("ascii"))

        z_window = z_all[pad_left_steps : pad_left_steps + num_points]
        pair_corr_histogram = None
        fourier_cos = None
        gram_block_hist = gram.get("gram_block_hist") if turing_verified else None
        if zeros_found >= 2 and turing_verified:
            pair_corr_histogram = _compute_pair_correlation_hist(dt_zeros, mean_spacing)
            fourier_cos = _compute_fourier_prime_spectrum(
                t_start_str, dt_zeros, use_gpu=use_gpu
            )

        telemetry = {
            "max_abs_z": float(np.max(np.abs(z_window))) if len(z_window) else 0.0,
            "max_abs_s": float(max_abs_s),
            "min_gap_normalized": min_gap_norm,
            "spacing_histogram": hist_counts,
            "pair_corr_histogram": pair_corr_histogram,
            "fourier_cos": fourier_cos,
            "gram_block_hist": gram_block_hist,
            "filtered_s_peak_hist": filtered_s_peak_hist,
            "filtered_lehmer_log_hist": filtered_lehmer_log_hist,
            "result_hash": h.hexdigest(),
            "compute_seconds": round(elapsed, 4),
        }

        suspect_brackets: List[List[str]] = []
        if not turing_verified and len(z_all) >= 3:
            same_sign = (z_all[:-2] * z_all[1:-1] > 0.0) & (z_all[1:-1] * z_all[2:] > 0.0)
            abs_z = np.abs(z_all)
            local_min = (abs_z[1:-1] < abs_z[:-2]) & (abs_z[1:-1] <= abs_z[2:])
            cand_idx = np.where(same_sign & local_min)[0] + 1
            if len(cand_idx) > 0:
                lo_dt = eval_dt_start + (cand_idx - 1) * delta
                hi_dt = eval_dt_start + (cand_idx + 1) * delta
                in_win = (hi_dt >= 0.0) & (lo_dt <= width)
                use_cand = cand_idx[in_win] if np.any(in_win) else cand_idx
                order = np.argsort(abs_z[use_cand])[:8]
                suspect_brackets = [
                    [
                        _fmt_t(eval_dt_start + (int(idx) - 1) * delta, 12),
                        _fmt_t(eval_dt_start + (int(idx) + 1) * delta, 12),
                    ]
                    for idx in use_cand[order]
                ]

        if _edge_capture is not None:
            edge_span = float(PAIR_CORR_U_MAX) * float(mean_spacing)
            _edge_capture["width"] = float(width)
            _edge_capture["mean_spacing"] = float(mean_spacing)
            if len(dt_zeros) > 0:
                _edge_capture["first_dt"] = float(dt_zeros[0])
                _edge_capture["last_dt"] = float(dt_zeros[-1])
                _edge_capture["head_dt"] = dt_zeros[dt_zeros < edge_span].copy()
                _edge_capture["tail_dt"] = dt_zeros[dt_zeros > (width - edge_span)].copy()
            else:
                _edge_capture["first_dt"] = None
                _edge_capture["last_dt"] = None
                _edge_capture["head_dt"] = np.empty(0, dtype=np.float64)
                _edge_capture["tail_dt"] = np.empty(0, dtype=np.float64)

        return {
            "method": method,
            "zeros_found": zeros_found,
            "turing_verified": turing_verified,
            "telemetry": telemetry,
            "anomalies": anomalies,
            "suspect_brackets": suspect_brackets,
        }

    # --- Existing < 1e10 / CPU path with ~2 mean-gap right-side Lehmer overlap ---
    delta_cpu = width / float(num_points - 1) if num_points > 1 else width
    lehmer_overlap_dist = 2.0 * mean_gap
    overlap_steps = max(2, int(math.ceil(lehmer_overlap_dist / delta_cpu)))
    total_cpu_points = num_points + overlap_steps
    grid_full = t_start + np.arange(total_cpu_points, dtype=np.float64) * delta_cpu
    z_full = np.empty_like(grid_full)
    for i in range(0, total_cpu_points, batch_size):
        z_full[i : i + batch_size] = eval_hardy_z_batch(
            grid_full[i : i + batch_size], use_gpu=use_gpu
        )

    sign_changes = np.where(z_full[:-1] * z_full[1:] <= 0.0)[0]
    zeros_full = _bisect_roots_batch(
        grid_full[sign_changes],
        grid_full[sign_changes + 1],
        z_full[sign_changes],
        use_gpu=use_gpu,
    )
    zeros = zeros_full[(zeros_full >= t_start) & (zeros_full < t_end)]
    right_zeros = zeros_full[(zeros_full >= t_end) & (zeros_full <= t_end + lehmer_overlap_dist)]
    grid = grid_full[:num_points]
    z_all = z_full[:num_points]

    elapsed = time.perf_counter() - t0
    telemetry, anomalies, turing_verified = _build_telemetry_and_anomalies(
        zeros,
        z_all,
        t_start,
        t_end,
        elapsed,
        lehmer_threshold=lehmer_threshold,
        s_threshold=s_threshold,
        use_gpu=use_gpu,
        right_overlap_zeros=right_zeros,
        t_start_str=t_start_str,
    )
    suspect_brackets = [] if turing_verified else _find_suspect_brackets(grid, z_all)

    if _edge_capture is not None:
        t_mid_cpu = max(14.0, 0.5 * (t_start + t_end))
        ms_cpu = TWO_PI / math.log(t_mid_cpu / TWO_PI)
        edge_span = float(PAIR_CORR_U_MAX) * float(ms_cpu)
        dt_cpu = np.asarray(zeros, dtype=np.float64) - float(t_start)
        _edge_capture["width"] = float(width)
        _edge_capture["mean_spacing"] = float(ms_cpu)
        if len(dt_cpu) > 0:
            _edge_capture["first_dt"] = float(dt_cpu[0])
            _edge_capture["last_dt"] = float(dt_cpu[-1])
            _edge_capture["head_dt"] = dt_cpu[dt_cpu < edge_span].copy()
            _edge_capture["tail_dt"] = dt_cpu[dt_cpu > (width - edge_span)].copy()
        else:
            _edge_capture["first_dt"] = None
            _edge_capture["last_dt"] = None
            _edge_capture["head_dt"] = np.empty(0, dtype=np.float64)
            _edge_capture["tail_dt"] = np.empty(0, dtype=np.float64)

    return {
        "method": method,
        "zeros_found": int(len(zeros)),
        "turing_verified": turing_verified,
        "telemetry": telemetry,
        "anomalies": anomalies,
        "suspect_brackets": suspect_brackets,
    }


def sweep_window_tier1(
    t_start_str: str,
    t_end_str: str,
    samples_per_mean_gap: int = 16,
    batch_size: int = 2048,
    prefer_gpu: bool = True,
    force_cufft: bool = False,
    lehmer_threshold: float = 0.05,
    s_threshold: float = 2.0,
    slice_width: Optional[int] = None,
    progress_cb=None,
) -> Dict[str, Any]:
    """
    Tier 1 bulk sweeper on Re(s) = 1/2 with transparent super-window slicing & lossless stitching.

    Narrow windows (width <= chosen_slice_width) execute the exact single-slice path untouched.
    Wider super-windows are partitioned into contiguous exact 64-digit Decimal slices and stitched
    losslessly (including exact cross-boundary spacing gaps & pair-correlation counts).
    """
    with localcontext() as ctx:
        ctx.prec = 64
        t_start_d = Decimal(str(t_start_str).strip())
        t_end_d = Decimal(str(t_end_str).strip())
        width_d = t_end_d - t_start_d

    chosen_slice_width = _choose_slice_width(t_start_d, prefer_gpu, slice_width)
    if width_d <= Decimal(chosen_slice_width):
        res = _sweep_single_slice_tier1(
            t_start_str,
            t_end_str,
            samples_per_mean_gap=samples_per_mean_gap,
            batch_size=batch_size,
            prefer_gpu=prefer_gpu,
            force_cufft=force_cufft,
            lehmer_threshold=lehmer_threshold,
            s_threshold=s_threshold,
        )
        if progress_cb is not None:
            progress_cb(1, 1, res)
        return res

    t0 = time.perf_counter()
    slices: List[Tuple[str, str]] = []
    with localcontext() as ctx:
        ctx.prec = 64
        step_d = Decimal(chosen_slice_width)
        cur = t_start_d
        while cur < t_end_d:
            nxt = min(cur + step_d, t_end_d)
            slices.append((_format_zeta_decimal(cur), _format_zeta_decimal(nxt)))
            cur = nxt

    total_slices = len(slices)
    total_zeros = 0
    all_verified = True
    stitched_anomalies: List[Dict[str, Any]] = []
    stitched_suspect_brackets: List[Any] = []
    method = "odlyzko_cuda_fp64" if (prefer_gpu and HAS_CUPY) else "odlyzko_cpu_fp64"

    spacing_hist = np.zeros(40, dtype=np.int64)
    pair_corr_hist: Optional[np.ndarray] = np.zeros(PAIR_CORR_NUM_BINS, dtype=np.int64)
    fourier_cos: Optional[np.ndarray] = np.zeros(FOURIER_NUM_POINTS, dtype=np.float64)
    gram_block_hist: Optional[Dict[str, int]] = _empty_gram_block_hist()
    filtered_s_peak_hist: Optional[np.ndarray] = np.zeros(S_PEAK_HIST_NUM_BINS, dtype=np.int64)
    filtered_lehmer_log_hist: Optional[np.ndarray] = np.zeros(LEHMER_LOG_HIST_NUM_BINS, dtype=np.int64)
    max_abs_s = 0.0
    max_abs_z = 0.0
    min_gap_norm: Optional[float] = None

    # Exact cross-boundary tracking for consecutive gaps and pair correlation (u < PAIR_CORR_U_MAX)
    prev_last_dist_to_boundary: Optional[float] = None
    prev_tail_rel = np.empty(0, dtype=np.float64)  # <= 0 offsets relative to current slice start
    pair_scale = float(PAIR_CORR_NUM_BINS) / float(PAIR_CORR_U_MAX)

    for slice_idx, (s_start_str, s_end_str) in enumerate(slices, 1):
        edge_info: Dict[str, Any] = {}
        slice_res = _sweep_single_slice_tier1(
            s_start_str,
            s_end_str,
            samples_per_mean_gap=samples_per_mean_gap,
            batch_size=batch_size,
            prefer_gpu=prefer_gpu,
            force_cufft=force_cufft,
            lehmer_threshold=lehmer_threshold,
            s_threshold=s_threshold,
            _edge_capture=edge_info,
        )
        if slice_idx == 1 and slice_res.get("method"):
            method = str(slice_res["method"])

        s_zeros = int(slice_res.get("zeros_found", 0))
        s_verified = bool(slice_res.get("turing_verified", False))
        total_zeros += s_zeros
        if not s_verified:
            all_verified = False
            s_brackets = slice_res.get("suspect_brackets") or []
            if s_brackets:
                stitched_suspect_brackets.extend(s_brackets)
            else:
                stitched_suspect_brackets.append([s_start_str, s_end_str])

        s_anoms = slice_res.get("anomalies") or []
        if s_anoms:
            stitched_anomalies.extend(s_anoms)

        tel = slice_res.get("telemetry") or {}
        s_sh = tel.get("spacing_histogram")
        if s_sh is not None:
            spacing_hist += np.asarray(s_sh, dtype=np.int64)

        s_ms = edge_info.get("mean_spacing")
        s_w = edge_info.get("width")
        first_dt = edge_info.get("first_dt")
        last_dt = edge_info.get("last_dt")
        head_dt = edge_info.get("head_dt")
        tail_dt = edge_info.get("tail_dt")

        # Bridge consecutive gap across boundary from previous non-empty slice to this slice
        if (
            prev_last_dist_to_boundary is not None
            and first_dt is not None
            and s_ms is not None
            and s_ms > 0.0
        ):
            cross_gap = (prev_last_dist_to_boundary + float(first_dt)) / float(s_ms)
            if 0.0 <= cross_gap < 4.0:
                b_idx = min(39, int(math.floor(cross_gap * 10.0)))
                spacing_hist[b_idx] += 1
            if cross_gap > 0.0:
                if min_gap_norm is None or cross_gap < min_gap_norm:
                    min_gap_norm = float(cross_gap)

        # Stitch pair_corr_histogram (including cross-boundary pairs)
        if not s_verified:
            pair_corr_hist = None
            fourier_cos = None
            gram_block_hist = None
            filtered_s_peak_hist = None
            filtered_lehmer_log_hist = None
        else:
            if filtered_s_peak_hist is not None:
                s_fs = tel.get("filtered_s_peak_hist")
                if s_fs is not None and len(s_fs) == S_PEAK_HIST_NUM_BINS:
                    filtered_s_peak_hist += np.asarray(s_fs, dtype=np.int64)
                else:
                    filtered_s_peak_hist = None
            if filtered_lehmer_log_hist is not None:
                s_fl = tel.get("filtered_lehmer_log_hist")
                if s_fl is not None and len(s_fl) == LEHMER_LOG_HIST_NUM_BINS:
                    filtered_lehmer_log_hist += np.asarray(s_fl, dtype=np.int64)
                else:
                    filtered_lehmer_log_hist = None
            if pair_corr_hist is not None:
                s_pc = tel.get("pair_corr_histogram")
                if s_pc is not None:
                    pair_corr_hist += np.asarray(s_pc, dtype=np.int64)
                elif s_zeros >= 2:
                    pair_corr_hist = None

                if (
                    pair_corr_hist is not None
                    and prev_tail_rel.size > 0
                    and head_dt is not None
                    and len(head_dt) > 0
                    and s_ms is not None
                    and s_ms > 0.0
                ):
                    diff_mat = (head_dt[None, :] - prev_tail_rel[:, None]) / float(s_ms)
                    valid = diff_mat[(diff_mat >= 0.0) & (diff_mat < float(PAIR_CORR_U_MAX))]
                    if valid.size > 0:
                        bins = np.floor(valid * pair_scale).astype(np.int64)
                        bins = np.minimum(bins, PAIR_CORR_NUM_BINS - 1)
                        pair_corr_hist += np.bincount(bins, minlength=PAIR_CORR_NUM_BINS)

            if fourier_cos is not None:
                s_fc = tel.get("fourier_cos")
                if s_fc is not None:
                    fourier_cos += np.asarray(s_fc, dtype=np.float64)
                elif s_zeros == 1 and first_dt is not None:
                    fourier_cos += np.asarray(
                        _compute_fourier_prime_spectrum(
                            s_start_str,
                            np.array([float(first_dt)], dtype=np.float64),
                            use_gpu=bool(prefer_gpu and HAS_CUPY),
                        ),
                        dtype=np.float64,
                    )
                elif s_zeros >= 2:
                    fourier_cos = None

            if gram_block_hist is not None:
                s_gb = tel.get("gram_block_hist")
                if isinstance(s_gb, dict):
                    for k in ("1", "2", "3", "4", "5+"):
                        gram_block_hist[k] += int(s_gb.get(k, 0))
                else:
                    gram_block_hist = None

        # Advance cross-boundary state to the end of this slice
        if s_w is not None:
            if last_dt is not None:
                prev_last_dist_to_boundary = float(s_w) - float(last_dt)
            elif prev_last_dist_to_boundary is not None:
                prev_last_dist_to_boundary += float(s_w)

            if s_ms is not None and s_ms > 0.0:
                edge_span = float(PAIR_CORR_U_MAX) * float(s_ms)
                shifted_prev = prev_tail_rel - float(s_w)
                shifted_prev = shifted_prev[shifted_prev > -edge_span]
                if tail_dt is not None and len(tail_dt) > 0:
                    cur_tail = np.asarray(tail_dt, dtype=np.float64) - float(s_w)
                    cur_tail = cur_tail[cur_tail > -edge_span]
                    prev_tail_rel = (
                        np.concatenate((shifted_prev, cur_tail))
                        if shifted_prev.size > 0
                        else cur_tail
                    )
                else:
                    prev_tail_rel = shifted_prev

        s_max_s = tel.get("max_abs_s")
        if s_max_s is not None and float(s_max_s) > max_abs_s:
            max_abs_s = float(s_max_s)

        s_max_z = tel.get("max_abs_z")
        if s_max_z is not None and float(s_max_z) > max_abs_z:
            max_abs_z = float(s_max_z)

        s_min_g = tel.get("min_gap_normalized")
        if s_min_g is not None:
            gv = float(s_min_g)
            if min_gap_norm is None or gv < min_gap_norm:
                min_gap_norm = gv

        if progress_cb is not None:
            progress_cb(slice_idx, total_slices, slice_res)

    stitched_anomalies.sort(key=_anomaly_sort_key)
    spacing_list = spacing_hist.tolist()
    elapsed = time.perf_counter() - t0

    telemetry = {
        "max_abs_z": float(max_abs_z),
        "max_abs_s": float(max_abs_s),
        "min_gap_normalized": min_gap_norm,
        "spacing_histogram": spacing_list,
        "pair_corr_histogram": pair_corr_hist.tolist() if (all_verified and pair_corr_hist is not None) else None,
        "fourier_cos": [float(v) for v in fourier_cos.tolist()] if (all_verified and fourier_cos is not None) else None,
        "gram_block_hist": gram_block_hist if (all_verified and gram_block_hist is not None) else None,
        "filtered_s_peak_hist": filtered_s_peak_hist.tolist() if (all_verified and filtered_s_peak_hist is not None) else None,
        "filtered_lehmer_log_hist": filtered_lehmer_log_hist.tolist() if (all_verified and filtered_lehmer_log_hist is not None) else None,
        "result_hash": _compute_stitched_result_hash(
            t_start_str,
            t_end_str,
            total_zeros,
            all_verified,
            spacing_list,
            max_abs_s,
            min_gap_norm,
        ),
        "compute_seconds": round(elapsed, 4),
    }

    return {
        "method": method,
        "zeros_found": int(total_zeros),
        "turing_verified": bool(all_verified),
        "telemetry": telemetry,
        "anomalies": stitched_anomalies,
        "suspect_brackets": stitched_suspect_brackets if not all_verified else [],
    }


def _polish_root_mp(t_guess: float, half_width: float, dps: int = 35) -> mpmath.mpf:
    """Polish a root bracket to high precision in ~5 evals (vs 50 bisection steps)."""
    mpmath.mp.dps = dps
    lo = mpmath.mpf(t_guess - half_width)
    hi = mpmath.mpf(t_guess + half_width)
    try:
        return mpmath.findroot(mpmath.siegelz, (lo, hi), solver="anderson")
    except Exception:
        # Fallback to bisection if secant steps outside the bracket
        zlo = mpmath.siegelz(lo)
        for _ in range(50):
            mid = (lo + hi) / 2
            zmid = mpmath.siegelz(mid)
            if zlo * zmid > 0:
                lo, zlo = mid, zmid
            else:
                hi = mid
        return (lo + hi) / 2


def _tier2_siegelz_scalar(t, dps: int) -> float:
    if HAS_FLINT:
        t_in = t if isinstance(t, (flint_arb, str)) else mpmath.nstr(t, dps)
        z = _hardy_z_arb(t_in, dps=dps)
        return float(z.mid())
    mpmath.mp.dps = dps
    return float(mpmath.siegelz(t))


def _tier2_polish_root(t_guess, half_width: float, dps: int):
    if HAS_FLINT:
        g_str = t_guess if isinstance(t_guess, str) else mpmath.nstr(t_guess, dps)
        return _polish_root_arb(g_str, half_width, dps=dps)
    return _polish_root_mp(float(t_guess), half_width, dps=dps)


def _tier2_polish_bracket(t_lo, t_hi, dps: int, z_lo=None, z_hi=None):
    """Polish an exact [t_lo, t_hi] sign-change bracket without FP64 truncation."""
    if HAS_FLINT:
        lo_in = t_lo if isinstance(t_lo, (flint_arb, str)) else mpmath.nstr(t_lo, dps)
        hi_in = t_hi if isinstance(t_hi, (flint_arb, str)) else mpmath.nstr(t_hi, dps)
        return _polish_root_arb_bracket(lo_in, hi_in, dps=dps, z_lo=z_lo, z_hi=z_hi)
    mpmath.mp.dps = dps
    lo = mpmath.mpf(t_lo)
    hi = mpmath.mpf(t_hi)
    try:
        return mpmath.findroot(mpmath.siegelz, (lo, hi), solver="anderson")
    except Exception:
        zlo = mpmath.siegelz(lo)
        for _ in range(50):
            mid = (lo + hi) / 2
            zmid = mpmath.siegelz(mid)
            if zlo * zmid > 0:
                lo, zlo = mid, zmid
            else:
                hi = mid
        return (lo + hi) / 2


def _tier2_root_to_str(r, dps: int) -> str:
    if isinstance(r, str):
        return r
    if HAS_FLINT and isinstance(r, flint_arb):
        return r.str(max(38, dps - 12), radius=False)
    return mpmath.nstr(r, max(38, dps - 12))


def _dedupe_root_strings(roots: List[str], dps: int, tol_str: str = "1e-18") -> List[str]:
    """Sort and deduplicate high-precision root strings using high-prec Decimal."""
    if not roots:
        return []
    with localcontext() as ctx:
        ctx.prec = max(64, dps + 16)
        tol = Decimal(tol_str)
        items = sorted(((Decimal(r), r) for r in roots), key=lambda x: x[0])
        out: List[str] = []
        last_d: Optional[Decimal] = None
        for d, s in items:
            if last_d is None or (d - last_d) > tol:
                out.append(s)
                last_d = d
    return out


def _parse_suspect_bracket(entry: Any) -> Tuple[str, str, Optional[str], Dict[str, Any]]:
    """
    Parse a suspect_brackets entry into (lo_str, hi_str, anomaly_type, meta).
    Supports [lo, hi], [lo, hi, anomaly_type], or {"lo": ..., "hi": ..., ...}.
    """
    if isinstance(entry, dict):
        lo_s = str(entry.get("lo") or entry.get("t_lo") or entry.get("start") or entry.get("t_exact"))
        hi_s = str(entry.get("hi") or entry.get("t_hi") or entry.get("end") or entry.get("t_exact"))
        return lo_s, hi_s, entry.get("anomaly_type"), entry
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        a_type = str(entry[2]) if len(entry) >= 3 and entry[2] is not None else None
        return str(entry[0]), str(entry[1]), a_type, {}
    raise ValueError(f"Unsupported suspect_bracket format: {entry!r}")


def _scan_bracket_arb(
    lo_in,
    hi_in,
    dps: int,
    surgical_steps: int = 32,
    min_roots_hint: int = 0,
) -> Tuple[List[str], List[float]]:
    """
    Scan [lo_in, hi_in] in FLINT/Arb (or mpmath fallback), polishing every sign change
    to 35+ digits without FP64 truncation. If fewer than min_roots_hint roots are found,
    adaptively zooms once around the tightest same-sign local minimum(s) of |Z(t)|.
    """
    z_samples: List[float] = []
    found_roots: List[str] = []

    if HAS_FLINT:
        flint_ctx.dps = dps
        b_lo = (lo_in if isinstance(lo_in, flint_arb) else flint_arb(str(lo_in))).mid()
        b_hi = (hi_in if isinstance(hi_in, flint_arb) else flint_arb(str(hi_in))).mid()
        if b_lo >= b_hi:
            return [], []

        def _scan_grid(g_lo, g_hi, steps: int):
            step = (g_hi - g_lo) / flint_arb(steps)
            pts = [(g_lo + step * flint_arb(k)).mid() for k in range(steps + 1)]
            pts[-1] = g_hi
            z_balls = [_hardy_z_arb(pt, dps=dps) for pt in pts]
            z_mids = [float(zb.mid()) for zb in z_balls]
            z_samples.extend(z_mids)
            local_roots: List[str] = []
            for k in range(steps):
                s0 = _arb_strict_sign(z_balls[k])
                s1 = _arb_strict_sign(z_balls[k + 1])
                if s0 != 0 and s1 != 0 and s0 != s1:
                    local_roots.append(
                        _polish_root_arb_bracket(
                            pts[k], pts[k + 1], dps=dps, z_lo=z_balls[k], z_hi=z_balls[k + 1]
                        )
                    )
                elif s0 == 0 or s1 == 0:
                    # Endpoint ball contains 0: polish conservatively across the adjacent sub-bracket
                    a_pt = pts[max(0, k - 1)] if s0 == 0 else pts[k]
                    b_pt = pts[k + 1] if s0 == 0 else pts[min(steps, k + 2)]
                    local_roots.append(_polish_root_arb_bracket(a_pt, b_pt, dps=dps))
            return pts, z_balls, z_mids, local_roots

        pts, z_balls, z_mids, roots0 = _scan_grid(b_lo, b_hi, max(4, int(surgical_steps)))
        found_roots.extend(roots0)
        found_roots = _dedupe_root_strings(found_roots, dps=dps)

        # Adaptive zoom around tightest same-sign local minima if target root count not yet met
        if len(found_roots) < min_roots_hint or (min_roots_hint == 0 and len(found_roots) == 0):
            cand_indices = []
            for k in range(1, len(pts) - 1):
                s_prev = _arb_strict_sign(z_balls[k - 1])
                s_cur = _arb_strict_sign(z_balls[k])
                s_next = _arb_strict_sign(z_balls[k + 1])
                if s_prev != 0 and s_prev == s_cur == s_next:
                    az = abs(z_mids[k])
                    if az <= abs(z_mids[k - 1]) and az <= abs(z_mids[k + 1]):
                        cand_indices.append((az, k))
            cand_indices.sort(key=lambda x: x[0])
            sub_steps = max(16, int(surgical_steps) // 2)
            for _, k in cand_indices[:2]:
                _, _, _, sub_roots = _scan_grid(pts[k - 1], pts[k + 1], sub_steps)
                if sub_roots:
                    found_roots.extend(sub_roots)
                    found_roots = _dedupe_root_strings(found_roots, dps=dps)
                    if min_roots_hint > 0 and len(found_roots) >= min_roots_hint:
                        break
        return found_roots, z_samples

    # mpmath fallback when python-flint is unavailable
    mpmath.mp.dps = dps
    b_lo = mpmath.mpf(str(lo_in))
    b_hi = mpmath.mpf(str(hi_in))
    if b_lo >= b_hi:
        return [], []
    steps = max(4, int(surgical_steps))
    step = (b_hi - b_lo) / steps
    t_prev = b_lo
    z_prev = float(mpmath.siegelz(t_prev))
    z_samples.append(z_prev)
    for k in range(1, steps + 1):
        t_cur = b_hi if k == steps else (b_lo + step * k)
        z_cur = float(mpmath.siegelz(t_cur))
        z_samples.append(z_cur)
        if z_prev * z_cur <= 0.0:
            found_roots.append(_tier2_root_to_str(_tier2_polish_bracket(t_prev, t_cur, dps=dps), dps=dps))
        t_prev, z_prev = t_cur, z_cur
    return _dedupe_root_strings(found_roots, dps=dps), z_samples


def _classify_rh_candidate_extremum(
    lo_str: str,
    hi_str: str,
    dps: int = 57,
    scan_steps: int = 32,
    z_eval_fn=None,
    z_deriv_eval_fn=None,
) -> Optional[Dict[str, Any]]:
    """
    Locate the tightest uncrossed same-sign local extremum t* of |Z(t)| inside [lo_str, hi_str],
    refine Z'(t*) = 0 to hi - lo <= 1e-20 in FLINT/Arb, and classify via high-dps Arb ball arithmetic:
      - real_pair: Z(t*) strictly crosses zero (missed tight Lehmer pair -> return sub-brackets).
      - double_zero_candidate: Z(t*) ball contains 0 (or |Z(t*)| < 1e-18) while Z'(t*) changes sign
        across t* with no Z(t) sign change.
      - offline_zero_candidate: Z(t*) ball strictly excludes 0 (same sign on both sides with
        certified |Z(t*)| > 0 bounded away from zero while Z'(t*) changes sign).
    """
    if not HAS_FLINT:
        return None

    work_dps = max(55, int(dps))
    classify_dps = max(65, work_dps + 12)
    flint_ctx.dps = classify_dps

    lo_arb = flint_arb(str(lo_str)).mid()
    hi_arb = flint_arb(str(hi_str)).mid()
    if lo_arb >= hi_arb:
        return None

    mag_digits = max(1, int(math.log10(max(10.0, abs(float(hi_arb.mid()))))) + 1)
    out_digits = max(38, min(work_dps - 10, mag_digits + 30))

    if z_eval_fn is None:
        z_eval_fn = _hardy_z_arb
        if z_deriv_eval_fn is None:
            z_deriv_eval_fn = _hardy_z_and_deriv_arb

    half = flint_arb("0.5")

    # Step 1: Coarse scan across [lo, hi] for crossings or tightest same-sign local minimum of |Z(t)|
    n_steps = max(8, int(scan_steps))
    step = (hi_arb - lo_arb) / flint_arb(n_steps)
    pts = [(lo_arb + step * flint_arb(k)).mid() for k in range(n_steps + 1)]
    pts[-1] = hi_arb
    z_vals = [z_eval_fn(pt, work_dps) for pt in pts]
    signs = [_arb_strict_sign(zv) for zv in z_vals]

    cross_brackets: List[List[str]] = []
    for k in range(n_steps):
        if signs[k] != 0 and signs[k + 1] != 0 and signs[k] != signs[k + 1]:
            cross_brackets.append([pts[k].str(out_digits, radius=False), pts[k + 1].str(out_digits, radius=False)])
    if cross_brackets:
        return {"classification": "real_pair", "brackets": cross_brackets}

    # Find interior same-sign local minima of |Z(t)|
    best_cand = None
    for k in range(1, n_steps):
        s_k = signs[k]
        s_prev = signs[k - 1]
        s_next = signs[k + 1]
        # Accept either all same non-zero sign or midpoint containing 0 with same-sign neighbors
        if s_prev != 0 and s_prev == s_next and (s_k == s_prev or s_k == 0):
            az_prev = abs(float(z_vals[k - 1].mid()))
            az_cur = abs(float(z_vals[k].mid()))
            az_next = abs(float(z_vals[k + 1].mid()))
            if az_cur <= az_prev and az_cur <= az_next:
                if best_cand is None or az_cur < best_cand[0]:
                    best_cand = (az_cur, pts[k - 1], pts[k + 1], s_prev)

    if best_cand is None:
        # Fallback: if endpoints have same sign and interior has a minimum, use [lo_arb, hi_arb]
        if signs[0] != 0 and signs[0] == signs[-1]:
            best_cand = (min(abs(float(z.mid())) for z in z_vals), lo_arb, hi_arb, signs[0])
        else:
            return None

    _, a, b, s_base = best_cand
    s_base_arb = flint_arb(s_base)
    target_width = 1e-20
    flint_ctx.dps = classify_dps

    # Step 2: Refine Z'(t*) = 0 until b - a <= 1e-20
    deriv_sign_change = False
    if z_deriv_eval_fn is not None:
        z_a, zp_a = z_deriv_eval_fn(a, classify_dps)
        z_b, zp_b = z_deriv_eval_fn(b, classify_dps)
        fp_a = s_base_arb * zp_a
        fp_b = s_base_arb * zp_b
        sp_a = _arb_strict_sign(fp_a)
        sp_b = _arb_strict_sign(fp_b)

        # If derivative endpoints aren't strictly opposite yet, narrow via short golden-section first
        if not (sp_a < 0 and sp_b > 0):
            inv_phi = (flint_arb("5").sqrt() - flint_arb("1")) * half
            for _ in range(24):
                w = b - a
                if float(w.upper()) <= target_width:
                    break
                c = (b - inv_phi * w).mid()
                d = (a + inv_phi * w).mid()
                zc = z_eval_fn(c, classify_dps)
                zd = z_eval_fn(d, classify_dps)
                if _arb_strict_sign(zc) == -s_base:
                    return {
                        "classification": "real_pair",
                        "brackets": [
                            [a.str(out_digits, radius=False), c.str(out_digits, radius=False)],
                            [c.str(out_digits, radius=False), b.str(out_digits, radius=False)],
                        ],
                    }
                if _arb_strict_sign(zd) == -s_base:
                    return {
                        "classification": "real_pair",
                        "brackets": [
                            [a.str(out_digits, radius=False), d.str(out_digits, radius=False)],
                            [d.str(out_digits, radius=False), b.str(out_digits, radius=False)],
                        ],
                    }
                if not ((s_base_arb * (zc - zd)) > 0):
                    b = d
                else:
                    a = c
                z_a, zp_a = z_deriv_eval_fn(a, classify_dps)
                z_b, zp_b = z_deriv_eval_fn(b, classify_dps)
                fp_a = s_base_arb * zp_a
                fp_b = s_base_arb * zp_b
                sp_a = _arb_strict_sign(fp_a)
                sp_b = _arb_strict_sign(fp_b)
                if sp_a < 0 and sp_b > 0:
                    break

        if sp_a < 0 and sp_b > 0:
            deriv_sign_change = True
            w_a, w_b = fp_a, fp_b
            stuck_a = stuck_b = 0
            margin_frac = flint_arb("0.05")
            for _ in range(120):
                width_ab = b - a
                if float(width_ab.upper()) <= target_width:
                    break
                m = ((a + b) * half).mid()
                denom = w_b - w_a
                if not _arb_contains_zero(denom):
                    cand = (b - w_b * width_ab / denom).mid()
                    if cand > (a + margin_frac * width_ab) and cand < (b - margin_frac * width_ab):
                        m = cand
                zm, zpm = z_deriv_eval_fn(m, classify_dps)
                # Always check strict crossing of Z(t) first
                if _arb_strict_sign(zm) == -s_base:
                    return {
                        "classification": "real_pair",
                        "brackets": [
                            [a.str(out_digits, radius=False), m.str(out_digits, radius=False)],
                            [m.str(out_digits, radius=False), b.str(out_digits, radius=False)],
                        ],
                    }
                fpm = s_base_arb * zpm
                spm = _arb_strict_sign(fpm)
                if spm == 0:
                    # Bisect if ball around derivative contains 0 and bracket not yet <= 1e-20
                    m_bis = ((a + b) * half).mid()
                    if m_bis != m:
                        zm, zpm = z_deriv_eval_fn(m_bis, classify_dps)
                        if _arb_strict_sign(zm) == -s_base:
                            return {
                                "classification": "real_pair",
                                "brackets": [
                                    [a.str(out_digits, radius=False), m_bis.str(out_digits, radius=False)],
                                    [m_bis.str(out_digits, radius=False), b.str(out_digits, radius=False)],
                                ],
                            }
                        fpm = s_base_arb * zpm
                        spm = _arb_strict_sign(fpm)
                        m = m_bis
                    if spm == 0:
                        a = b = m
                        break
                if spm < 0:
                    a, fp_a, w_a = m, fpm, fpm
                    stuck_b += 1
                    stuck_a = 0
                    if stuck_b >= 2:
                        w_b = w_b * half
                else:
                    b, fp_b, w_b = m, fpm, fpm
                    stuck_a += 1
                    stuck_b = 0
                    if stuck_a >= 2:
                        w_a = w_a * half
            t_star = ((a + b) * half).mid()
        else:
            t_star = ((a + b) * half).mid()
    else:
        # Arb golden-section minimization on f(t) = s_base * Z(t) to hi - lo <= 1e-20
        inv_phi = (flint_arb("5").sqrt() - flint_arb("1")) * half
        w = b - a
        c = (b - inv_phi * w).mid()
        d = (a + inv_phi * w).mid()
        zc = z_eval_fn(c, classify_dps)
        zd = z_eval_fn(d, classify_dps)

        for _ in range(220):
            if float((b - a).upper()) <= target_width:
                break
            # Always check strict crossing first
            if _arb_strict_sign(zc) == -s_base:
                return {
                    "classification": "real_pair",
                    "brackets": [
                        [a.str(out_digits, radius=False), c.str(out_digits, radius=False)],
                        [c.str(out_digits, radius=False), b.str(out_digits, radius=False)],
                    ],
                }
            if _arb_strict_sign(zd) == -s_base:
                return {
                    "classification": "real_pair",
                    "brackets": [
                        [a.str(out_digits, radius=False), d.str(out_digits, radius=False)],
                        [d.str(out_digits, radius=False), b.str(out_digits, radius=False)],
                    ],
                }
            if not ((s_base_arb * (zc - zd)) > 0):
                b = d
                d = c
                zd = zc
                c = (b - inv_phi * (b - a)).mid()
                zc = z_eval_fn(c, classify_dps)
            else:
                a = c
                c = d
                zc = zd
                d = (a + inv_phi * (b - a)).mid()
                zd = z_eval_fn(d, classify_dps)

        t_star = ((a + b) * half).mid()

    # Step 3: Evaluate Z(t*) at high dps and check strict crossing FIRST, then double vs offline zero
    z_star = z_eval_fn(t_star, classify_dps)
    s_star = _arb_strict_sign(z_star)
    if s_star != 0 and s_star != s_base:
        return {
            "classification": "real_pair",
            "brackets": [
                [a.str(out_digits, radius=False), t_star.str(out_digits, radius=False)],
                [t_star.str(out_digits, radius=False), b.str(out_digits, radius=False)],
            ],
        }

    # Confirm derivative sign change across t* if not already certified via z_deriv_eval_fn
    if not deriv_sign_change:
        h_probe = max((b - a) * flint_arb("4"), flint_arb("1e-12"))
        z_l = z_eval_fn((t_star - h_probe).mid(), classify_dps)
        z_r = z_eval_fn((t_star + h_probe).mid(), classify_dps)
        f_l = s_base_arb * z_l
        f_m = s_base_arb * z_star
        f_r = s_base_arb * z_r
        # Certified local minimum: f(t* - h) > f(t*) and f(t* + h) > f(t*) with same-sign outer values
        if (
            _arb_strict_sign(z_l) == s_base
            and _arb_strict_sign(z_r) == s_base
            and (f_l > f_m)
            and (f_r > f_m)
        ):
            deriv_sign_change = True

    if not deriv_sign_change:
        return None

    t_exact_str = t_star.str(out_digits, radius=False)
    z_abs_lo = _arb_abs_lower(z_star)
    z_abs_hi = _arb_abs_upper(z_star)
    z_abs_mid = abs(float(z_star.mid()))
    metric_str = f"{z_abs_mid:.6e}"

    if _arb_contains_zero(z_star) or z_abs_hi < 1e-18:
        a_type = "double_zero_candidate"
    elif (not _arb_contains_zero(z_star)) and z_abs_lo > 0.0 and s_star == s_base:
        a_type = "offline_zero_candidate"
    else:
        return None

    return {
        "classification": a_type,
        "t_exact": t_exact_str,
        "metric_value": metric_str,
        "anomaly": {
            "anomaly_type": a_type,
            "t_exact": t_exact_str,
            "metric_value": metric_str,
        },
        "z_ball": z_star,
    }


def _cufft_padded_window_sweep(
    t_start_str: str,
    t_end_str: str,
    samples_per_mean_gap: int = 16,
) -> Dict[str, Any]:
    """Run the padded cuFFT high-T grid evaluation + Lagrange-8 root bisection."""
    t_start_d = Decimal(t_start_str)
    t_end_d = Decimal(t_end_str)
    t_start = float(t_start_d)
    t_end = float(t_end_d)
    width = float(t_end_d - t_start_d)
    t_ref = max(14.0, t_end)
    mean_gap = TWO_PI / math.log(t_ref / TWO_PI)
    step = mean_gap / float(samples_per_mean_gap)
    num_points = max(16, int(math.ceil(width / step)) + 1)
    delta = width / float(num_points - 1) if num_points > 1 else width

    lehmer_overlap_dist = 2.0 * mean_gap
    lehmer_overlap_steps = max(2, int(math.ceil(lehmer_overlap_dist / delta)))
    pad_target_steps = int(math.ceil(32.0 * mean_gap / delta))
    min_outer_pad_steps = int(math.ceil(20.0 * mean_gap / delta))
    l_base = 1 << (max(64, 4 * num_points) - 1).bit_length()
    max_pts_same_l = l_base // 4
    free_steps_per_side = max(0, (max_pts_same_l - num_points) // 2)
    can_left_pad = (t_start - pad_target_steps * delta) > (168.0 * math.pi + 10.0)

    if can_left_pad and free_steps_per_side >= min_outer_pad_steps:
        pad_left_steps = min(pad_target_steps, free_steps_per_side)
        pad_right_steps = max(lehmer_overlap_steps, min(pad_target_steps, free_steps_per_side))
        use_outer_anchors = True
    elif can_left_pad and num_points < 4096:
        pad_left_steps = pad_target_steps
        pad_right_steps = max(lehmer_overlap_steps, pad_target_steps)
        use_outer_anchors = True
    else:
        pad_left_steps = 0
        pad_right_steps = lehmer_overlap_steps
        use_outer_anchors = False

    total_points = pad_left_steps + num_points + pad_right_steps
    delta_d = Decimal.from_float(delta)
    t_eval_start_d = t_start_d - Decimal(pad_left_steps) * delta_d
    eval_dt_start = -float(pad_left_steps) * delta
    eval_dt_end = eval_dt_start + float(total_points - 1) * delta

    z_all, _, _ = eval_hardy_z_odlyzko_cufft(str(t_eval_start_d), delta, total_points)
    sign_changes = np.where(z_all[:-1] * z_all[1:] <= 0.0)[0]
    dt_all = _bisect_roots_lagrange8(sign_changes, z_all, delta, dt_origin=eval_dt_start)

    return {
        "z_all": z_all,
        "dt_all": dt_all,
        "delta": delta,
        "width": width,
        "num_points": num_points,
        "pad_left_steps": pad_left_steps,
        "eval_dt_start": eval_dt_start,
        "eval_dt_end": eval_dt_end,
        "use_outer_anchors": use_outer_anchors,
        "lehmer_overlap_dist": lehmer_overlap_dist,
    }


def _merge_arb_roots_into_dt(
    dt_base: np.ndarray,
    arb_roots: List[str],
    t_start_str: str,
    dps: int,
    dedupe_tol: float = 1e-6,
    replace_ranges: Optional[List[Tuple[float, float]]] = None,
) -> np.ndarray:
    """
    Merge Arb-polished root strings into a sorted offset array dt_base (dt = t - t_start),
    replacing any existing FP64 root within dedupe_tol so zeros are never double-counted.
    replace_ranges drops stale dt_base entries strictly inside each (lo, hi) before insert.
    """
    if not arb_roots and not replace_ranges:
        return dt_base
    with localcontext() as ctx:
        ctx.prec = max(64, dps + 16)
        t0_d = Decimal(t_start_str)
        arb_dts = [float(Decimal(r) - t0_d) for r in arb_roots]

    base_arr = np.asarray(dt_base, dtype=np.float64)
    keep = np.ones(len(base_arr), dtype=bool)
    if replace_ranges and len(base_arr) > 0:
        for r_lo, r_hi in replace_ranges:
            inside = (base_arr > float(r_lo)) & (base_arr < float(r_hi))
            keep &= ~inside
    base_kept = base_arr[keep]
    if len(arb_dts) > 0 and len(base_kept) > 0:
        keep2 = np.ones(len(base_kept), dtype=bool)
        base_list = base_kept.tolist()
        for dt_new in arb_dts:
            pos = int(np.searchsorted(base_kept, dt_new))
            for cand in (pos - 1, pos):
                if 0 <= cand < len(base_list) and abs(base_list[cand] - dt_new) <= dedupe_tol:
                    keep2[cand] = False
        base_kept = base_kept[keep2]
    if not arb_dts:
        return base_kept if len(base_kept) else base_arr
    merged = np.concatenate((base_kept, np.array(arb_dts, dtype=np.float64)))
    merged.sort()
    return merged


def _verify_window_gram_turing_arb_high_t(
    t_start_str: str,
    t_end_str: str,
    polished_roots: List[str],
    dps: int,
    s_threshold: float = 2.0,
) -> Dict[str, Any]:
    """
    High-T Turing verification purely in offset/Decimal + FLINT/Arb space (no FP64 root truncation).
    Evaluates Gram points Z(g_k) with Arb ball arithmetic and verifies prefix/suffix Turing zones
    using Trudgian (2011) Theorem 2.2 with exact span equality.
    """
    with localcontext() as ctx:
        ctx.prec = max(64, dps + 16)
        t_start_d = Decimal(t_start_str)
        t_end_d = Decimal(t_end_str)
        width = float(t_end_d - t_start_d)
        dt_zeros = np.array([float(Decimal(r) - t_start_d) for r in polished_roots], dtype=np.float64)

    t0_f = float(t_start_d)
    if HAS_FLINT:
        flint_ctx.dps = dps
        t0 = flint_arb(t_start_str)
        pi_arb = flint_arb.pi()
        th0 = _theta_arb(t0, dps=dps)
        dth0 = (t0 / (flint_arb("2") * pi_arb)).log() * flint_arb("0.5")
        q = th0 / pi_arb
        q_fl = q.mid().floor() if hasattr(q, "floor") else None
        k_lo = (
            int(q_fl.unique_fmpz())
            if (q_fl is not None and hasattr(q_fl, "unique_fmpz"))
            else int(math.floor(float(q.mid())))
        )
        d1_hi = float(dth0.mid())
        d1_lo = float((dth0 - flint_arb(d1_hi)).mid())
        th0_minus_klo_pi = float((th0 - flint_arb(k_lo) * pi_arb).mid())
    else:
        mpmath.mp.dps = dps
        t0 = mpmath.mpf(t_start_str)
        th0 = mpmath.siegeltheta(t0)
        dth0 = mpmath.mpf("0.5") * mpmath.log(t0 / (2 * mpmath.pi))
        k_lo = int(mpmath.floor(th0 / mpmath.pi))
        d1_hi = float(dth0)
        d1_lo = float(dth0 - mpmath.mpf(d1_hi))
        th0_minus_klo_pi = float(th0 - k_lo * mpmath.pi)

    dth_width = d1_hi * width + (0.25 / t0_f) * width * width
    j_min = int(math.floor(th0_minus_klo_pi / math.pi)) - 1
    j_max = int(math.ceil((th0_minus_klo_pi + dth_width) / math.pi)) + 2
    j_arr = np.arange(j_min, max(j_min, j_max) + 1, dtype=np.int64)
    targets = j_arr * math.pi - th0_minus_klo_pi

    dt_g = targets / d1_hi
    for _ in range(3):
        p_hi, p_err = _np_two_prod(d1_hi, dt_g)
        f = p_hi + (p_err + d1_lo * dt_g + (0.25 / t0_f) * dt_g * dt_g - (dt_g ** 3) / (12.0 * t0_f * t0_f)) - targets
        df = d1_hi + (0.5 / t0_f) * dt_g
        dt_g -= f / df

    mask = (dt_g >= 0.0) & (dt_g <= width)
    k_arr = k_lo + j_arr[mask]
    dt_g = dt_g[mask]

    smooth = dth_width / math.pi
    expected_int = round(smooth)
    if len(dt_g) < 2:
        ok = len(dt_zeros) >= expected_int - 1
        return {
            "turing_verified": ok,
            "anchors_verified": False,
            "missing_count": max(0, expected_int - len(dt_zeros)),
            "span_expected": expected_int,
            "span_found": len(dt_zeros),
            "max_abs_s": abs(len(dt_zeros) - smooth),
            "max_s_idx": None,
            "extreme_s_excursions": [],
            "rosser_violations": [],
            "deficit_blocks": [],
        }

    # Evaluate Z(g_k) with certified Arb ball arithmetic (or mpmath fallback)
    z_gram = np.empty(len(dt_g), dtype=np.float64)
    anchor_safe = np.ones(len(dt_g), dtype=bool)
    for gi in range(len(dt_g)):
        if HAS_FLINT:
            g_exact = _find_gram_point_arb(
                int(k_arr[gi]), flint_arb(t_start_str) + flint_arb(f"{float(dt_g[gi]):.15f}"), dps=dps
            )
            zb = _hardy_z_arb(g_exact, dps=dps)
            z_gram[gi] = float(zb.mid())
            anchor_safe[gi] = not _arb_contains_zero(zb) and _arb_abs_lower(zb) >= 1e-7
        else:
            t_g_mp = mpmath.mpf(t_start_str) + mpmath.mpf(f"{float(dt_g[gi]):.15f}")
            zv = float(mpmath.siegelz(t_g_mp))
            z_gram[gi] = zv
            anchor_safe[gi] = abs(zv) >= 1e-7

    signs = np.where((k_arr & 1) == 0, 1.0, -1.0)
    good_idx = np.flatnonzero((signs * z_gram) > 0.0)
    if len(good_idx) < 2:
        return {
            "turing_verified": False,
            "anchors_verified": False,
            "missing_count": max(0, expected_int - len(dt_zeros)),
            "span_expected": expected_int,
            "span_found": len(dt_zeros),
            "max_abs_s": abs(len(dt_zeros) - smooth),
            "max_s_idx": None,
            "extreme_s_excursions": [],
            "rosser_violations": [],
            "deficit_blocks": [],
        }

    counts_at_g = np.searchsorted(dt_zeros, dt_g)
    z_cumsum = np.empty(len(dt_zeros) + 1, dtype=np.float64)
    z_cumsum[0] = 0.0
    if len(dt_zeros) > 0:
        np.cumsum(dt_zeros, out=z_cumsum[1:])

    t_max_eval = max(168.0 * math.pi + 1.0, t0_f + width)
    c_turing = 2.067 + 0.059 * math.log(t_max_eval) + 1e-4
    d1_total = d1_hi + d1_lo
    inv_2t0 = 0.5 / t0_f
    inv_4t0_sq = 0.25 / (t0_f * t0_f)
    inv_12t0 = 1.0 / (12.0 * t0_f)
    inv_pi = 1.0 / math.pi
    max_zone_blocks = 256

    def _theta_rel_int(u_a, L):
        d_loc = d1_total + inv_2t0 * u_a - inv_4t0_sq * (u_a * u_a)
        return (0.5 * d_loc * (L * L) + inv_12t0 * (L * L * L)) * inv_pi

    def _prove_s_le_0(g_pos: int) -> bool:
        i = int(good_idx[g_pos])
        end_pos = min(len(good_idx), g_pos + 1 + max_zone_blocks)
        if end_pos <= g_pos + 1:
            return False
        j_i = good_idx[g_pos + 1 : end_pos]
        u_a = float(dt_g[i])
        c_a = int(counts_at_g[i])
        sum_a = float(z_cumsum[c_a])
        u_b = dt_g[j_i]
        c_b = counts_at_g[j_i]
        L = u_b - u_a
        sum_rem = (c_b - c_a) * u_b - (z_cumsum[c_b] - sum_a)
        i_fwd = sum_rem - _theta_rel_int(u_a, L)
        s_upper = (c_turing - i_fwd) / L
        return bool(np.any(s_upper < 2.0 - 1e-4))

    def _prove_s_ge_0(g_pos: int) -> bool:
        i = int(good_idx[g_pos])
        start_pos = max(0, g_pos - max_zone_blocks)
        if g_pos <= start_pos:
            return False
        j_i = good_idx[start_pos:g_pos]
        u_b = float(dt_g[i])
        k_b = int(k_arr[i])
        c_b = int(counts_at_g[i])
        sum_b = float(z_cumsum[c_b])
        u_a = dt_g[j_i]
        k_a = k_arr[j_i]
        c_a = counts_at_g[j_i]
        L = u_b - u_a
        sum_lead = (sum_b - z_cumsum[c_a]) - (c_b - c_a) * u_a
        theta_int_bwd = (k_b - k_a) * L - _theta_rel_int(u_a, L)
        i_bwd = theta_int_bwd - sum_lead
        s_lower = (-c_turing - i_bwd) / L
        return bool(np.any(s_lower > -2.0 + 1e-4))

    mean_gap_est = math.pi / d1_hi
    good_dt = dt_g[good_idx]
    first_gpos = None
    last_gpos = None

    # Use Trudgian interior zones when window is wide enough; for short Arb windows (< 30 gaps),
    # fall back cleanly to outer good Gram span check if Turing zones cannot fit inside width.
    if width >= 24.0 * mean_gap_est:
        prefix_limit = min(0.45 * width, max(12.0, 64.0 * mean_gap_est))
        suffix_limit = max(0.55 * width, width - max(12.0, 64.0 * mean_gap_est))
        for g_pos in np.flatnonzero((good_dt >= 0.0) & (good_dt <= prefix_limit)).tolist():
            if anchor_safe[good_idx[g_pos]] and _prove_s_ge_0(g_pos) and _prove_s_le_0(g_pos):
                first_gpos = g_pos
                break
        for g_pos in reversed(np.flatnonzero((good_dt >= suffix_limit) & (good_dt <= width)).tolist()):
            if anchor_safe[good_idx[g_pos]] and _prove_s_le_0(g_pos) and _prove_s_ge_0(g_pos):
                last_gpos = g_pos
                break

    if first_gpos is not None and last_gpos is not None and first_gpos < last_gpos:
        anchors_verified = True
        first_i = int(good_idx[first_gpos])
        last_i = int(good_idx[last_gpos])
        span_expected = int(k_arr[last_i] - k_arr[first_i])
        span_found = int(counts_at_g[last_i] - counts_at_g[first_i])
        missing_count = max(0, span_expected - span_found)
        turing_verified = span_found == span_expected
    elif width < 24.0 * mean_gap_est:
        anchors_verified = False
        first_gpos, last_gpos = 0, len(good_idx) - 1
        first_i, last_i = int(good_idx[0]), int(good_idx[-1])
        span_expected = int(k_arr[last_i] - k_arr[first_i])
        span_found = int(counts_at_g[last_i] - counts_at_g[first_i])
        missing_count = max(0, span_expected - span_found)
        turing_verified = span_found == span_expected
    else:
        anchors_verified = False
        first_i, last_i = int(good_idx[0]), int(good_idx[-1])
        span_expected = int(k_arr[last_i] - k_arr[first_i])
        span_found = int(counts_at_g[last_i] - counts_at_g[first_i])
        missing_count = max(2, span_expected - span_found)
        turing_verified = False

    rosser_violations: List[Tuple[float, int]] = []
    deficit_blocks: List[Tuple[float, float, int]] = []
    block_good = (
        good_idx[first_gpos : last_gpos + 1]
        if (first_gpos is not None and last_gpos is not None and first_gpos < last_gpos)
        else good_idx
    )
    if turing_verified:
        for a_idx, b_idx in zip(block_good[:-1], block_good[1:]):
            block_len = int(k_arr[b_idx] - k_arr[a_idx])
            block_zeros = int(counts_at_g[b_idx] - counts_at_g[a_idx])
            deficit = block_len - block_zeros
            if deficit >= 2:
                rosser_violations.append((float(dt_g[a_idx]), deficit))
    elif missing_count > 0:
        for a_idx, b_idx in zip(block_good[:-1], block_good[1:]):
            block_len = int(k_arr[b_idx] - k_arr[a_idx])
            block_zeros = int(counts_at_g[b_idx] - counts_at_g[a_idx])
            deficit = block_len - block_zeros
            if deficit >= 2:
                deficit_blocks.append((float(dt_g[a_idx]), float(dt_g[b_idx]), deficit))

    if turing_verified:
        offset = int((k_arr[first_i] - k_lo) - counts_at_g[first_i])
    else:
        good_offsets = (k_arr[good_idx] - k_lo) - counts_at_g[good_idx]
        offset = int(np.rint(np.median(good_offsets)))

    extreme_s_excursions: List[Tuple[int, float, float]] = []
    if len(dt_zeros) > 0:
        p_hi, p_err = _np_two_prod(d1_hi, dt_zeros)
        dth_z = p_hi + (p_err + d1_lo * dt_zeros + (0.25 / t0_f) * dt_zeros * dt_zeros - (dt_zeros ** 3) / (12.0 * t0_f * t0_f))
        rel_theta_over_pi = (th0_minus_klo_pi + dth_z) / math.pi
        idx = np.arange(len(dt_zeros), dtype=np.float64)
        s_minus = offset + idx - rel_theta_over_pi
        s_plus = s_minus + 1.0
        abs_s = np.maximum(np.abs(s_minus), np.abs(s_plus))
        best_pos = int(np.argmax(abs_s))
        max_abs_s = float(abs_s[best_pos])
        max_s_idx: Optional[int] = best_pos
        for pk_dt, pk_s in _extract_extreme_s_excursions(dt_zeros, s_minus, s_plus, s_threshold=s_threshold):
            pk_i = int(np.argmin(np.abs(dt_zeros - pk_dt)))
            extreme_s_excursions.append((pk_i, pk_dt, pk_s))
    else:
        max_abs_s = 0.0
        max_s_idx = None

    return {
        "turing_verified": turing_verified,
        "anchors_verified": anchors_verified,
        "missing_count": missing_count,
        "span_expected": span_expected,
        "span_found": span_found,
        "max_abs_s": max_abs_s,
        "max_s_idx": max_s_idx,
        "extreme_s_excursions": extreme_s_excursions,
        "rosser_violations": rosser_violations,
        "deficit_blocks": deficit_blocks,
    }


def _certify_rosser_block_arb(
    lo_s: str,
    hi_s: str,
    dps: int,
    surgical_steps: int = 32,
) -> Tuple[bool, Optional[Dict[str, Any]], List[str], List[float]]:
    """
    Auto-locate the full enclosing good Gram block [g_a, g_b] around [lo_s, hi_s] in FLINT/Arb,
    certify (-1)^k Z(g_a) > 0 and (-1)^{k'} Z(g_b) > 0 via strict Arb balls, scan & polish all
    zeros inside (g_a, g_b), and return the certified rosser_violation anomaly if deficit >= 2.
    """
    if not HAS_FLINT:
        return False, None, [], []

    flint_ctx.dps = dps
    pi_arb = flint_arb.pi()
    lo_arb = flint_arb(str(lo_s)).mid()
    hi_arb = flint_arb(str(hi_s)).mid()
    mean_gap = TWO_PI / math.log(max(14.0, float(hi_arb.mid())) / TWO_PI)
    mag_digits = max(1, int(math.log10(max(10.0, abs(float(hi_arb.mid()))))) + 1)
    out_digits = max(38, min(dps - 10, mag_digits + 30))

    q_lo = _theta_arb(lo_arb, dps=dps) / pi_arb
    k_start = int(round(float(q_lo.mid())))

    # Walk backward from k_start to find the enclosing good Gram point g_a <= hi_arb
    g_a = None
    k_a = None
    z_samples: List[float] = []
    for dk in range(0, 16):
        k_cand = k_start - dk
        guess = lo_arb + flint_arb(f"{(k_cand - float(q_lo.mid())) * mean_gap:.12f}")
        gk = _find_gram_point_arb(k_cand, guess, dps=dps)
        if gk > hi_arb + flint_arb(f"{0.25 * mean_gap:.12f}"):
            continue
        zk = _hardy_z_arb(gk, dps=dps)
        z_samples.append(float(zk.mid()))
        sign_k = 1 if (k_cand & 1) == 0 else -1
        if _arb_strict_sign(zk) == sign_k:
            g_a, k_a = gk, k_cand
            break

    if g_a is None or k_a is None:
        return False, None, [], z_samples

    # Walk forward from k_a + 1 to find the next good Gram point g_b
    g_b = None
    k_b = None
    for dk in range(1, 33):
        k_cand = k_a + dk
        guess = g_a + flint_arb(f"{dk * mean_gap:.12f}")
        gk = _find_gram_point_arb(k_cand, guess, dps=dps)
        zk = _hardy_z_arb(gk, dps=dps)
        z_samples.append(float(zk.mid()))
        sign_k = 1 if (k_cand & 1) == 0 else -1
        if _arb_strict_sign(zk) == sign_k:
            g_b, k_b = gk, k_cand
            break

    if g_b is None or k_b is None:
        return False, None, [], z_samples

    block_len = int(k_b - k_a)
    scan_n = max(int(surgical_steps), 16 * block_len)
    roots, sub_samples = _scan_bracket_arb(g_a, g_b, dps=dps, surgical_steps=scan_n, min_roots_hint=max(0, block_len - 2))
    z_samples.extend(sub_samples)

    # Keep roots strictly inside (g_a, g_b)
    with localcontext() as ctx:
        ctx.prec = max(64, dps + 16)
        ga_d = Decimal(g_a.str(out_digits + 6, radius=False))
        gb_d = Decimal(g_b.str(out_digits + 6, radius=False))
        in_block = [r for r in roots if ga_d < Decimal(r) < gb_d]

    deficit = block_len - len(in_block)
    if deficit >= 2:
        anomaly = {
            "anomaly_type": "rosser_violation",
            "t_exact": g_a.str(out_digits, radius=False),
            "metric_value": str(deficit),
        }
        return True, anomaly, in_block, z_samples
    return False, None, in_block, z_samples


def _certify_extreme_s_local_arb(
    t_peak_str: str,
    dps: int,
    s_threshold: float = 2.0,
) -> Tuple[bool, Optional[float], List[float]]:
    """
    CPU-only local Arb Turing walk around t_peak_str to rigorously anchor S(g_anchor) = 0
    without guessing offset. Returns (verified, exact_abs_s, z_samples).
    """
    if not HAS_FLINT:
        return False, None, []

    flint_ctx.dps = dps
    pi_arb = flint_arb.pi()
    t_peak = flint_arb(str(t_peak_str)).mid()
    t_peak_f = float(t_peak.mid())
    if t_peak_f <= 168.0 * math.pi + 20.0:
        return False, None, []

    mean_gap = TWO_PI / math.log(t_peak_f / TWO_PI)
    th_peak_over_pi = _theta_arb(t_peak, dps=dps) / pi_arb
    k_center = int(math.floor(float(th_peak_over_pi.mid())))

    # Scan a local band of ~24 Gram intervals below t_peak (and ~16 above) to establish
    # a Trudgian-verified good Gram anchor g_anchor with S(g_anchor) = 0.
    half_left = 28
    half_right = 18
    k_min = k_center - half_left
    k_max = k_center + half_right
    k_list = list(range(k_min, k_max + 1))

    g_balls = []
    z_g = []
    is_good = []
    z_samples: List[float] = []
    for k in k_list:
        guess = t_peak + flint_arb(f"{(k - float(th_peak_over_pi.mid())) * mean_gap:.12f}")
        gk = _find_gram_point_arb(k, guess, dps=dps)
        zk = _hardy_z_arb(gk, dps=dps)
        g_balls.append(gk)
        z_g.append(zk)
        z_samples.append(float(zk.mid()))
        sgn = 1 if (k & 1) == 0 else -1
        is_good.append(_arb_strict_sign(zk) == sgn and _arb_abs_lower(zk) >= 1e-7)

    # Collect zeros across [g_balls[0], g_balls[-1]] in Arb
    band_roots, sub_s = _scan_bracket_arb(
        g_balls[0], g_balls[-1], dps=dps, surgical_steps=16 * (k_max - k_min)
    )
    z_samples.extend(sub_s)

    with localcontext() as ctx:
        ctx.prec = max(64, dps + 16)
        g0_d = Decimal(g_balls[0].str(max(38, dps - 10), radius=False))
        dt_g = np.array([float(Decimal(gb.str(max(38, dps - 10), radius=False)) - g0_d) for gb in g_balls], dtype=np.float64)
        dt_z = np.array([float(Decimal(r) - g0_d) for r in band_roots], dtype=np.float64)
        dt_peak = float(Decimal(t_peak_str) - g0_d)

    k_arr = np.array(k_list, dtype=np.int64)
    good_idx = np.flatnonzero(np.array(is_good, dtype=bool))
    if len(good_idx) < 4:
        return False, None, z_samples

    counts_at_g = np.searchsorted(dt_z, dt_g)
    z_cumsum = np.concatenate(([0.0], np.cumsum(dt_z)))
    c_turing = 2.067 + 0.059 * math.log(t_peak_f + half_right * mean_gap) + 1e-4
    d1 = 0.5 * math.log(t_peak_f / TWO_PI)
    inv_pi = 1.0 / math.pi

    def _prove_s0(g_pos: int) -> bool:
        i = int(good_idx[g_pos])
        if g_pos == 0 or g_pos >= len(good_idx) - 1:
            return False
        # Forward upper bound
        j_fwd = good_idx[g_pos + 1 :]
        u_a = float(dt_g[i])
        c_a = int(counts_at_g[i])
        u_b = dt_g[j_fwd]
        c_b = counts_at_g[j_fwd]
        L_f = u_b - u_a
        i_fwd = ((c_b - c_a) * u_b - (z_cumsum[c_b] - z_cumsum[c_a])) - (0.5 * d1 * L_f * L_f * inv_pi)
        if not bool(np.any((c_turing - i_fwd) / L_f < 2.0 - 1e-4)):
            return False
        # Backward lower bound
        j_bwd = good_idx[:g_pos]
        u_b0 = float(dt_g[i])
        k_b0 = int(k_arr[i])
        c_b0 = int(counts_at_g[i])
        u_a0 = dt_g[j_bwd]
        k_a0 = k_arr[j_bwd]
        c_a0 = counts_at_g[j_bwd]
        L_b = u_b0 - u_a0
        sum_lead = (z_cumsum[c_b0] - z_cumsum[c_a0]) - (c_b0 - c_a0) * u_a0
        i_bwd = ((k_b0 - k_a0) * L_b - 0.5 * d1 * L_b * L_b * inv_pi) - sum_lead
        return bool(np.any((-c_turing - i_bwd) / L_b > -2.0 + 1e-4))

    # Find two verified anchors straddling t_peak so span_found == span_expected holds across t_peak
    anchor_left = None
    anchor_right = None
    for g_pos in reversed(np.flatnonzero(dt_g[good_idx] <= dt_peak).tolist()):
        if _prove_s0(g_pos):
            anchor_left = int(good_idx[g_pos])
            break
    for g_pos in np.flatnonzero(dt_g[good_idx] >= dt_peak).tolist():
        if _prove_s0(g_pos):
            anchor_right = int(good_idx[g_pos])
            break

    if anchor_left is None or anchor_right is None:
        return False, None, z_samples
    if int(counts_at_g[anchor_right] - counts_at_g[anchor_left]) != int(k_arr[anchor_right] - k_arr[anchor_left]):
        return False, None, z_samples

    # Exact ordinal of t_peak from verified S(g_{anchor_left}) = 0
    zeros_before_peak = int(np.searchsorted(dt_z, dt_peak - 1e-10))
    n_before_peak = (int(k_arr[anchor_left]) + 1) + (zeros_before_peak - int(counts_at_g[anchor_left]))
    s_minus = float((flint_arb(n_before_peak - 1) - th_peak_over_pi).mid())
    s_plus = s_minus + 1.0
    exact_abs_s = max(abs(s_minus), abs(s_plus))
    return True, exact_abs_s, z_samples


def _tier2_hash_root_list(root_strs: List[str]) -> str:
    h = hashlib.sha256()
    for r in root_strs:
        h.update(f"{r}\n".encode("ascii"))
    return h.hexdigest()


def _dedupe_tier2_anomalies(anomalies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for item in anomalies:
        key = (item.get("anomaly_type"), item.get("t_exact"), item.get("metric_value"))
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    out.sort(key=_anomaly_sort_key)
    return out


def _partition_window_slices(
    t_start_d: Decimal,
    t_end_d: Decimal,
    slice_w: int,
) -> List[Tuple[str, str]]:
    slices: List[Tuple[str, str]] = []
    with localcontext() as ctx:
        ctx.prec = 64
        step_d = Decimal(int(slice_w))
        cur = t_start_d
        while cur < t_end_d:
            nxt = min(cur + step_d, t_end_d)
            slices.append((_format_zeta_decimal(cur), _format_zeta_decimal(nxt)))
            cur = nxt
    return slices


def _bracket_bounds_decimal(entry: Any) -> Tuple[Decimal, Decimal]:
    with localcontext() as ctx:
        ctx.prec = 64
        if isinstance(entry, dict):
            lo_s = str(entry.get("lo") or entry.get("t_lo") or entry.get("start") or entry.get("t_exact"))
            hi_s = str(entry.get("hi") or entry.get("t_hi") or entry.get("end") or entry.get("t_exact"))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            lo_s, hi_s = str(entry[0]), str(entry[1])
        else:
            raise ValueError(f"Unsupported suspect_bracket format: {entry!r}")
        lo_d = Decimal(lo_s.strip())
        hi_d = Decimal(hi_s.strip())
        lo_d, hi_d = min(lo_d, hi_d), max(lo_d, hi_d)
        return lo_d, hi_d


def _map_brackets_to_slices(
    t_start_d: Decimal,
    t_end_d: Decimal,
    slice_w: int,
    suspect_brackets: Optional[List[Any]],
) -> "OrderedDict[Tuple[str, str], List[Any]]":
    slices = _partition_window_slices(t_start_d, t_end_d, slice_w)
    num_slices = len(slices)
    step_d = Decimal(int(slice_w))
    slice_keys = OrderedDict((key, []) for key in slices)

    with localcontext() as ctx:
        ctx.prec = 64
        for entry in suspect_brackets or []:
            lo_d, hi_d = _bracket_bounds_decimal(entry)
            i_lo = int((lo_d - t_start_d) // step_d)
            i_hi = int((hi_d - t_start_d) // step_d)
            if hi_d > lo_d and (hi_d - t_start_d) % step_d == 0:
                i_hi = int((hi_d - t_start_d) // step_d) - 1
            i_lo = max(0, min(i_lo, num_slices - 1))
            i_hi = max(0, min(i_hi, num_slices - 1))
            if i_hi < i_lo:
                i_hi = i_lo
            for idx in range(i_lo, i_hi + 1):
                slice_keys[slices[idx]].append(entry)

    out: OrderedDict = OrderedDict()
    for key, vals in slice_keys.items():
        if vals:
            out[key] = vals
    return out


def _super_window_result_hash(
    t_start_str: str,
    t_end_str: str,
    zeros_found: int,
    turing_verified: bool,
    root_strs: List[str],
) -> str:
    if root_strs:
        return _tier2_hash_root_list(root_strs)
    return _compute_stitched_result_hash(
        t_start_str,
        t_end_str,
        int(zeros_found),
        bool(turing_verified),
        [],
        0.0,
        None,
    )


def _tier2_uncrossed_min_brackets_from_cufft(
    cufft_info: Dict[str, Any],
    t_start_d: Decimal,
    width_f: float,
    work_dps: int,
    max_brackets: int = 8,
    half_grid_steps: int = 2,
) -> List[Tuple[str, str]]:
    """Top uncrossed same-sign |Z| local minima on the padded cuFFT grid (±half_grid_steps)."""
    z_all = np.asarray(cufft_info["z_all"], dtype=np.float64)
    if len(z_all) < 3:
        return []
    delta = float(cufft_info["delta"])
    eval_dt_start = float(cufft_info["eval_dt_start"])
    width = float(width_f)

    same_sign = (z_all[:-2] * z_all[1:-1] > 0.0) & (z_all[1:-1] * z_all[2:] > 0.0)
    abs_z = np.abs(z_all)
    local_min = (abs_z[1:-1] < abs_z[:-2]) & (abs_z[1:-1] <= abs_z[2:])
    cand_idx = np.where(same_sign & local_min)[0] + 1
    if len(cand_idx) == 0:
        return []

    lo_dt = eval_dt_start + (cand_idx - half_grid_steps) * delta
    hi_dt = eval_dt_start + (cand_idx + half_grid_steps) * delta
    in_win = (hi_dt >= 0.0) & (lo_dt <= width)
    use_cand = cand_idx[in_win] if np.any(in_win) else cand_idx
    order = np.argsort(abs_z[use_cand])[:max_brackets]

    brackets: List[Tuple[str, str]] = []
    with localcontext() as ctx:
        ctx.prec = max(64, work_dps + 16)
        for idx in use_cand[order]:
            lo_s = f"{t_start_d + Decimal(f'{float(eval_dt_start + (int(idx) - half_grid_steps) * delta):.15f}'):.15f}"
            hi_s = f"{t_start_d + Decimal(f'{float(eval_dt_start + (int(idx) + half_grid_steps) * delta):.15f}'):.15f}"
            brackets.append((lo_s, hi_s))
    return brackets


def _split_dt_interval_around_roots(
    ga_dt: float,
    gb_dt: float,
    root_dts: np.ndarray,
    margin: float = 1e-5,
) -> List[Tuple[float, float]]:
    """Split [ga_dt, gb_dt] into same-sign sub-intervals avoiding known roots (±margin)."""
    if len(root_dts) == 0:
        return [(float(ga_dt), float(gb_dt))]
    interior = np.sort(root_dts[(root_dts > ga_dt) & (root_dts < gb_dt)])
    if len(interior) == 0:
        return [(float(ga_dt), float(gb_dt))]
    segments: List[Tuple[float, float]] = []
    cur = float(ga_dt)
    for r in interior:
        hi_seg = float(r) - margin
        if hi_seg > cur + 1e-15:
            segments.append((cur, hi_seg))
        cur = float(r) + margin
    if float(gb_dt) > cur + 1e-15:
        segments.append((cur, float(gb_dt)))
    return segments or [(float(ga_dt), float(gb_dt))]


def _recover_deficit_block_with_lagrange_arb(
    cufft_info: Dict[str, Any],
    t_start_str: str,
    t_start_d: Decimal,
    ga_dt: float,
    gb_dt: float,
    expected_min_roots: int,
    work_dps: int,
    surgical_steps: int,
) -> Tuple[List[str], List[float]]:
    """Dense Lagrange-8 pre-scan on a Turing deficit block, then Arb polish / targeted fallback."""
    z_samples: List[float] = []
    block_roots: List[str] = []
    delta = float(cufft_info["delta"])
    eval_dt_start = float(cufft_info["eval_dt_start"])
    z_all = np.asarray(cufft_info["z_all"], dtype=np.float64)
    ga_dt = float(ga_dt)
    gb_dt = float(gb_dt)
    width_blk = max(0.0, gb_dt - ga_dt)
    if width_blk <= 0.0:
        return [], z_samples

    dense_step = delta / 16.0
    n_steps = int(math.ceil(width_blk / dense_step)) if dense_step > 0.0 else 256
    n_steps = max(256, min(2048, n_steps))
    u_grid = np.linspace(ga_dt, gb_dt, n_steps + 1, dtype=np.float64)
    x_grid = (u_grid - eval_dt_start) / delta
    z_lag = _eval_lagrange8_uniform(z_all, x_grid)
    z_samples.extend(z_lag.tolist())

    with localcontext() as ctx:
        ctx.prec = max(64, work_dps + 16)

        def _off_to_str(dt_off: float) -> str:
            return f"{t_start_d + Decimal(f'{float(dt_off):.15f}'):.15f}"

        for k in range(len(u_grid) - 1):
            if z_lag[k] * z_lag[k + 1] > 0.0:
                continue
            lo_s = _off_to_str(float(u_grid[k]))
            hi_s = _off_to_str(float(u_grid[k + 1]))
            if HAS_FLINT:
                z_lo = _hardy_z_arb(lo_s, dps=work_dps)
                z_hi = _hardy_z_arb(hi_s, dps=work_dps)
                s_lo = _arb_strict_sign(z_lo)
                s_hi = _arb_strict_sign(z_hi)
                if s_lo != 0 and s_hi != 0 and s_lo != s_hi:
                    block_roots.append(
                        _polish_root_arb_bracket(lo_s, hi_s, dps=work_dps, z_lo=z_lo, z_hi=z_hi)
                    )
                    continue
            w_lo = float(u_grid[max(0, k - 1)])
            w_hi = float(u_grid[min(len(u_grid) - 1, k + 2)])
            w_lo_s, w_hi_s = _off_to_str(w_lo), _off_to_str(w_hi)
            roots_w, sub_z = _scan_bracket_arb(
                w_lo_s, w_hi_s, dps=work_dps, surgical_steps=12, min_roots_hint=1
            )
            z_samples.extend(sub_z)
            block_roots.extend(roots_w)

    block_roots = _dedupe_root_strings(block_roots, dps=work_dps)
    need = max(1, int(expected_min_roots))
    if len(block_roots) >= need:
        return block_roots, z_samples

    abs_lag = np.abs(z_lag)
    fallback_brackets: List[Tuple[str, str]] = []
    if len(z_lag) >= 3:
        same_sign = (z_lag[:-2] * z_lag[1:-1] > 0.0) & (z_lag[1:-1] * z_lag[2:] > 0.0)
        local_min = (abs_lag[1:-1] < abs_lag[:-2]) & (abs_lag[1:-1] <= abs_lag[2:])
        cand_idx = np.where(same_sign & local_min)[0] + 1
        if len(cand_idx) > 0:
            order = np.argsort(abs_lag[cand_idx])[:4]
            for idx in cand_idx[order]:
                pad = max(dense_step, width_blk * 0.05)
                fallback_brackets.append(
                    (_off_to_str(float(u_grid[idx]) - pad), _off_to_str(float(u_grid[idx]) + pad))
                )
        dz = np.gradient(z_lag, u_grid)
        score = abs_lag + np.abs(dz)
        interior = np.arange(1, len(z_lag) - 1, dtype=np.int64)
        if len(interior) > 0:
            order_inf = interior[np.argsort(score[interior])[:4]]
            for idx in order_inf:
                pad = max(dense_step, width_blk * 0.05)
                fallback_brackets.append(
                    (_off_to_str(float(u_grid[idx]) - pad), _off_to_str(float(u_grid[idx]) + pad))
                )

    seen_fb = set()
    for lo_s, hi_s in fallback_brackets:
        key = (lo_s, hi_s)
        if key in seen_fb:
            continue
        seen_fb.add(key)
        roots_f, sub_z = _scan_bracket_arb(
            lo_s,
            hi_s,
            dps=work_dps,
            surgical_steps=max(surgical_steps, 32),
            min_roots_hint=max(1, need - len(block_roots)),
        )
        z_samples.extend(sub_z)
        block_roots.extend(roots_f)
        block_roots = _dedupe_root_strings(block_roots, dps=work_dps)
        if len(block_roots) >= need:
            break

    return _dedupe_root_strings(block_roots, dps=work_dps), z_samples


def inspect_window_tier2(
    t_start_str: str,
    t_end_str: str,
    suspect_brackets: List[Any] = None,
    base_zeros_found: int = None,
    prefer_gpu: bool = True,
    dps: int = 30,
    samples_per_mean_gap: int = 24,
    surgical_steps: int = 32,
    mode: str = "recovery",
    milestone_type: Optional[str] = None,
    lehmer_threshold: float = 0.05,
    s_threshold: float = 2.0,
) -> Dict[str, Any]:
    """
    Tier 2 inspector:
      Phase 0 (T < 1e10, recovery): 48x dense vectorized GPU/NumPy sweep + Arb/mpmath anomaly polish.
      Phase 1a (recovery): Surgical FLINT/Arb scan on suspect_brackets verified via high-T Turing
        (with deficit-block fast path before ever falling back to a full-window Phase 2 Arb sweep).
      Phase 1b (milestone_cert): Surgical FLINT/Arb certification of Watchboard milestones
        (lehmer_pair, lehmer_triple, extreme_s, rosser_violation) without double-counting
        base_zeros_found and without Phase 2 fallback.
      Phase 2: Full-window arbitrary-precision Arb/offset fallback + RH candidate classification
        (double_zero_candidate vs. offline_zero_candidate).
    """
    t0 = time.perf_counter()
    t_start_d = Decimal(t_start_str)
    t_end_d = Decimal(t_end_str)
    t_start_f = float(t_start_d)
    t_end_f = float(t_end_d)
    tier2_method = "riemann_siegel_arb" if HAS_FLINT else "riemann_siegel_mpmath"

    norm_mode = (mode or "recovery").strip().lower()
    is_milestone_cert = norm_mode in ("milestone_cert", "certify", "milestone", "certification")

    # Auto-detect milestone certification if structured bracket dicts request it
    if not is_milestone_cert and suspect_brackets:
        if any(isinstance(b, dict) and b.get("mode") in ("milestone_cert", "certify") for b in suspect_brackets):
            is_milestone_cert = True

    use_gpu = bool(prefer_gpu and HAS_CUPY)
    can_use_cufft = use_gpu and _OS_BIN_KERNEL is not None

    with localcontext() as ctx:
        ctx.prec = 64
        t_start_d = Decimal(str(t_start_str).strip())
        t_end_d = Decimal(str(t_end_str).strip())
        width_d = t_end_d - t_start_d
    slice_w = _choose_slice_width(t_start_d, prefer_gpu=prefer_gpu)
    t_start_f = float(t_start_d)
    t_end_f = float(t_end_d)

    if width_d > Decimal(slice_w):
        if is_milestone_cert:
            sw_work_dps = max(int(dps), 55, int(math.log10(max(10.0, t_end_f))) + 45)
            slice_map = _map_brackets_to_slices(
                t_start_d, t_end_d, slice_w, suspect_brackets
            )
            slice_results: List[Dict[str, Any]] = []
            for s_lo, s_hi in slice_map:
                slice_results.append(
                    inspect_window_tier2(
                        s_lo,
                        s_hi,
                        suspect_brackets=slice_map[(s_lo, s_hi)],
                        base_zeros_found=None,
                        prefer_gpu=prefer_gpu,
                        mode="milestone_cert",
                        milestone_type=milestone_type,
                        lehmer_threshold=lehmer_threshold,
                        s_threshold=s_threshold,
                    )
                )
            merged_anoms: List[Dict[str, Any]] = []
            merged_cert_roots: List[str] = []
            max_abs_z = 0.0
            max_abs_s = 0.0
            min_gap: Optional[float] = None
            method_out = tier2_method
            for res in slice_results:
                merged_anoms.extend(res.get("anomalies") or [])
                merged_cert_roots.extend(res.get("certified_roots") or [])
                tel = res.get("telemetry") or {}
                max_abs_z = max(max_abs_z, float(tel.get("max_abs_z") or 0.0))
                max_abs_s = max(max_abs_s, float(tel.get("max_abs_s") or 0.0))
                mg = tel.get("min_gap_normalized")
                if mg is not None:
                    min_gap = mg if min_gap is None else min(min_gap, float(mg))
                if res.get("method"):
                    method_out = str(res["method"])
            merged_anoms = _dedupe_tier2_anomalies(merged_anoms)
            merged_cert_roots = _dedupe_root_strings(merged_cert_roots, dps=sw_work_dps)
            if base_zeros_found is not None:
                out_zeros = int(base_zeros_found)
            elif merged_cert_roots:
                out_zeros = len(merged_cert_roots)
            elif slice_results:
                out_zeros = sum(int(r.get("zeros_found") or 0) for r in slice_results)
            else:
                out_zeros = 0
            turing_ok = bool(slice_results) and all(
                bool(r.get("turing_verified")) for r in slice_results
            )
            elapsed_sw = time.perf_counter() - t0
            r_hash = _super_window_result_hash(
                t_start_str,
                t_end_str,
                out_zeros,
                turing_ok,
                merged_cert_roots,
            )
            return {
                "method": method_out,
                "zeros_found": int(out_zeros),
                "turing_verified": turing_ok,
                "telemetry": {
                    "max_abs_z": max_abs_z,
                    "max_abs_s": max_abs_s,
                    "min_gap_normalized": min_gap,
                    "spacing_histogram": None,
                    "pair_corr_histogram": None,
                    "fourier_cos": None,
                    "gram_block_hist": None,
                    "result_hash": r_hash,
                    "compute_seconds": round(elapsed_sw, 4),
                },
                "anomalies": merged_anoms,
                "certified_roots": merged_cert_roots,
            }

        # Recovery super-window
        merged_anomalies_sw: List[Dict[str, Any]] = []
        merged_recovered: List[str] = []
        max_abs_z_sw = 0.0
        max_abs_s_sw = 0.0
        min_gap_sw: Optional[float] = None
        method_sw = tier2_method
        fast_ok = False
        total_zeros_sw = 0
        all_verified_sw = True

        brackets_in = suspect_brackets or []
        if brackets_in and base_zeros_found is not None:
            slice_map_fast = _map_brackets_to_slices(
                t_start_d, t_end_d, slice_w, brackets_in
            )
            deltas: List[int] = []
            slice_verified: List[bool] = []
            for s_lo, s_hi in slice_map_fast:
                s_brackets = slice_map_fast[(s_lo, s_hi)]
                t1_slice = sweep_window_tier1(
                    s_lo,
                    s_hi,
                    prefer_gpu=prefer_gpu,
                    slice_width=slice_w,
                    lehmer_threshold=lehmer_threshold,
                    s_threshold=s_threshold,
                )
                slice_t1_zeros = int(t1_slice.get("zeros_found") or 0)
                tel1 = t1_slice.get("telemetry") or {}
                max_abs_z_sw = max(max_abs_z_sw, float(tel1.get("max_abs_z") or 0.0))
                if t1_slice.get("method"):
                    method_sw = str(t1_slice["method"])

                if bool(t1_slice.get("turing_verified")):
                    deltas.append(0)
                    slice_verified.append(True)
                    continue

                has_wide = False
                narrow_brackets: List[Any] = []
                for entry in s_brackets:
                    lo_bd, hi_bd = _bracket_bounds_decimal(entry)
                    if hi_bd - lo_bd > Decimal("10"):
                        has_wide = True
                    else:
                        narrow_brackets.append(entry)
                if has_wide:
                    brackets_for_t2 = t1_slice.get("suspect_brackets") or None
                else:
                    brackets_for_t2 = narrow_brackets or None

                t2_slice = inspect_window_tier2(
                    s_lo,
                    s_hi,
                    suspect_brackets=brackets_for_t2,
                    base_zeros_found=slice_t1_zeros,
                    prefer_gpu=prefer_gpu,
                    mode="recovery",
                    lehmer_threshold=lehmer_threshold,
                    s_threshold=s_threshold,
                )
                if t2_slice.get("method"):
                    method_sw = str(t2_slice["method"])
                delta_i = int(t2_slice.get("zeros_found") or 0) - slice_t1_zeros
                deltas.append(delta_i)
                slice_verified.append(bool(t2_slice.get("turing_verified")))
                merged_anomalies_sw.extend(t2_slice.get("anomalies") or [])
                merged_recovered.extend(t2_slice.get("recovered_roots") or [])
                tel2 = t2_slice.get("telemetry") or {}
                max_abs_z_sw = max(max_abs_z_sw, float(tel2.get("max_abs_z") or 0.0))
                max_abs_s_sw = max(max_abs_s_sw, float(tel2.get("max_abs_s") or 0.0))
                mg2 = tel2.get("min_gap_normalized")
                if mg2 is not None:
                    min_gap_sw = mg2 if min_gap_sw is None else min(min_gap_sw, float(mg2))

            if slice_map_fast and all(slice_verified) and sum(deltas) > 0:
                fast_ok = True
                total_zeros_sw = int(base_zeros_found) + sum(deltas)

        if not fast_ok:
            sw_work_dps = max(int(dps), 55, int(math.log10(max(10.0, t_end_f))) + 45)
            merged_anomalies_sw = []
            merged_recovered = []
            max_abs_z_sw = 0.0
            max_abs_s_sw = 0.0
            min_gap_sw = None
            all_verified_sw = True
            total_zeros_sw = 0
            for s_lo, s_hi in _partition_window_slices(t_start_d, t_end_d, slice_w):
                slice_res = sweep_window_tier1(
                    s_lo,
                    s_hi,
                    prefer_gpu=prefer_gpu,
                    slice_width=slice_w,
                    lehmer_threshold=lehmer_threshold,
                    s_threshold=s_threshold,
                )
                tel_s = slice_res.get("telemetry") or {}
                max_abs_z_sw = max(max_abs_z_sw, float(tel_s.get("max_abs_z") or 0.0))
                if slice_res.get("method"):
                    method_sw = str(slice_res["method"])
                if bool(slice_res.get("turing_verified")):
                    total_zeros_sw += int(slice_res.get("zeros_found") or 0)
                else:
                    slice_t2 = inspect_window_tier2(
                        s_lo,
                        s_hi,
                        suspect_brackets=slice_res.get("suspect_brackets"),
                        base_zeros_found=int(slice_res.get("zeros_found") or 0),
                        prefer_gpu=prefer_gpu,
                        mode="recovery",
                        lehmer_threshold=lehmer_threshold,
                        s_threshold=s_threshold,
                    )
                    total_zeros_sw += int(slice_t2.get("zeros_found") or 0)
                    merged_anomalies_sw.extend(slice_t2.get("anomalies") or [])
                    merged_recovered.extend(slice_t2.get("recovered_roots") or [])
                    all_verified_sw &= bool(slice_t2.get("turing_verified"))
                    tel2 = slice_t2.get("telemetry") or {}
                    max_abs_z_sw = max(max_abs_z_sw, float(tel2.get("max_abs_z") or 0.0))
                    max_abs_s_sw = max(max_abs_s_sw, float(tel2.get("max_abs_s") or 0.0))
                    mg2 = tel2.get("min_gap_normalized")
                    if mg2 is not None:
                        min_gap_sw = mg2 if min_gap_sw is None else min(min_gap_sw, float(mg2))
                    if slice_t2.get("method"):
                        method_sw = str(slice_t2["method"])

        merged_anomalies_sw = _dedupe_tier2_anomalies(merged_anomalies_sw)
        sw_work_dps = max(int(dps), 55, int(math.log10(max(10.0, t_end_f))) + 45)
        merged_recovered = _dedupe_root_strings(merged_recovered, dps=sw_work_dps)
        if fast_ok:
            turing_final = True
        else:
            turing_final = bool(all_verified_sw)
        elapsed_sw = time.perf_counter() - t0
        r_hash = _super_window_result_hash(
            t_start_str,
            t_end_str,
            total_zeros_sw,
            turing_final,
            merged_recovered,
        )
        out: Dict[str, Any] = {
            "method": method_sw,
            "zeros_found": int(total_zeros_sw),
            "turing_verified": turing_final,
            "telemetry": {
                "max_abs_z": max_abs_z_sw,
                "max_abs_s": max_abs_s_sw,
                "min_gap_normalized": min_gap_sw,
                "spacing_histogram": None,
                "pair_corr_histogram": None,
                "fourier_cos": None,
                "gram_block_hist": None,
                "result_hash": r_hash,
                "compute_seconds": round(elapsed_sw, 4),
            },
            "anomalies": merged_anomalies_sw,
        }
        if merged_recovered:
            out["recovered_roots"] = merged_recovered
        return out

    # --- Phase 0: Fast dense GPU/NumPy re-sweep (accurate for T < 1e10, recovery only) ---
    if t_end_f < 1e10 and not is_milestone_cert:
        dense = sweep_window_tier1(
            t_start_str,
            t_end_str,
            samples_per_mean_gap=48,
            batch_size=8192,
            prefer_gpu=prefer_gpu,
            lehmer_threshold=lehmer_threshold,
            s_threshold=s_threshold,
        )
        if dense["turing_verified"]:
            polish_dps = max(55, int(math.log10(max(10.0, t_end_f))) + 45)
            for item in dense["anomalies"]:
                if item.get("anomaly_type") in ("lehmer_pair", "lehmer_triple"):
                    polished = _tier2_polish_root(item["t_exact"], 1e-4, dps=polish_dps)
                    item["t_exact"] = _tier2_root_to_str(polished, dps=polish_dps)
            dense["telemetry"]["compute_seconds"] = round(time.perf_counter() - t0, 4)
            return dense
        expected_int, _ = _expected_zero_count(t_start_f, t_end_f)
        print(
            f"[tier2] Dense FP64 found {dense['zeros_found']} (expected ~{expected_int}); "
            "escalating to arbitrary-precision Arb/mpmath..."
        )

    # High-T precision sizing: >= 55 dps (57 at 3e12 -> 45+ sig digits, |Z(p)| < 1e-30)
    work_dps = max(int(dps), 55, int(math.log10(max(10.0, t_end_f))) + 45)
    mpmath.mp.dps = work_dps
    if HAS_FLINT:
        flint_ctx.dps = work_dps

    t_mid = max(14.0, 0.5 * (t_start_f + t_end_f))
    mean_spacing = TWO_PI / math.log(t_mid / TWO_PI)
    width_f = float(t_end_d - t_start_d)

    def _pair_triple_anomalies_from_roots(
        root_strs: List[str],
        force_pair: bool = False,
        force_triple: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Optional[float]]:
        out: List[Dict[str, Any]] = []
        min_gap_val: Optional[float] = None
        if len(root_strs) < 2:
            return out, min_gap_val
        with localcontext() as ctx:
            ctx.prec = max(64, work_dps + 16)
            decs = [Decimal(r) for r in root_strs]
            ms_d = Decimal.from_float(mean_spacing)
            pair_gaps = [float((decs[i + 1] - decs[i]) / ms_d) for i in range(len(decs) - 1)]
            pos_gaps = [g for g in pair_gaps if g > 0.0]
            min_gap_val = min(pos_gaps) if pos_gaps else None
            pair_hits = [
                (g, i)
                for i, g in enumerate(pair_gaps)
                if (force_pair and g > 0.0) or (0.0 < g < lehmer_threshold)
            ]
            pair_hits.sort(key=lambda x: x[0])
            for g, i in pair_hits[:20]:
                out.append(
                    {
                        "anomaly_type": "lehmer_pair",
                        "t_exact": root_strs[i],
                        "metric_value": f"{g:.8f}",
                    }
                )
            if len(decs) >= 3:
                triple_gaps = [float((decs[i + 2] - decs[i]) / ms_d) for i in range(len(decs) - 2)]
                t3_hits = [
                    (g, i)
                    for i, g in enumerate(triple_gaps)
                    if (force_triple and g > 0.0) or (0.0 < g < lehmer_threshold)
                ]
                t3_hits.sort(key=lambda x: x[0])
                for g, i in t3_hits[:20]:
                    out.append(
                        {
                            "anomaly_type": "lehmer_triple",
                            "t_exact": root_strs[i],
                            "metric_value": f"{g:.8f}",
                        }
                    )
        return out, min_gap_val

    def _hash_roots(root_strs: List[str]) -> str:
        h = hashlib.sha256()
        for r in root_strs:
            h.update(f"{r}\n".encode("ascii"))
        return h.hexdigest()

    # =========================================================================
    # Phase 1b: Milestone Certification Mode (NO double-counting, NO Phase 2)
    # =========================================================================
    if is_milestone_cert:
        brackets = list(suspect_brackets or [])
        certified_roots: List[str] = []
        cert_anomalies: List[Dict[str, Any]] = []
        z_samples: List[float] = []
        cert_min_gap: Optional[float] = None
        cert_max_s: Optional[float] = None
        all_certified = len(brackets) > 0
        cufft_cache = None

        for entry in brackets:
            lo_s, hi_s, b_type, meta = _parse_suspect_bracket(entry)
            m_type = (b_type or milestone_type or "lehmer_pair").strip().lower()

            if m_type == "rosser_violation":
                ok_r, anom_r, blk_roots, sub_z = _certify_rosser_block_arb(
                    lo_s, hi_s, dps=work_dps, surgical_steps=surgical_steps
                )
                z_samples.extend(sub_z)
                certified_roots.extend(blk_roots)
                if ok_r and anom_r is not None:
                    cert_anomalies.append(anom_r)
                else:
                    all_certified = False

            elif m_type == "extreme_s":
                roots_s, sub_z = _scan_bracket_arb(
                    lo_s, hi_s, dps=work_dps, surgical_steps=surgical_steps, min_roots_hint=1
                )
                z_samples.extend(sub_z)
                certified_roots.extend(roots_s)
                if not roots_s:
                    all_certified = False
                    continue

                t_peak_str = roots_s[len(roots_s) // 2]
                if can_use_cufft and t_end_f >= 1e10:
                    if cufft_cache is None:
                        cufft_cache = _cufft_padded_window_sweep(t_start_str, t_end_str)
                    dt_merged = _merge_arb_roots_into_dt(
                        cufft_cache["dt_all"], roots_s, t_start_str, dps=work_dps
                    )
                    gram_s = _verify_window_gram_turing_high_t(
                        t_start_str,
                        t_end_str,
                        dt_merged,
                        cufft_cache["z_all"],
                        cufft_cache["delta"],
                        use_gpu=use_gpu,
                        eval_dt_start=cufft_cache["eval_dt_start"],
                        eval_dt_end=cufft_cache["eval_dt_end"],
                        use_outer_anchors=cufft_cache["use_outer_anchors"],
                        s_threshold=s_threshold,
                    )
                    if gram_s["turing_verified"]:
                        with localcontext() as ctx:
                            ctx.prec = max(64, work_dps + 16)
                            peak_dt = float(Decimal(t_peak_str) - t_start_d)
                        idx_pk = int(np.argmin(np.abs(dt_merged - peak_dt)))
                        if HAS_FLINT:
                            flint_ctx.dps = work_dps
                            th_over_pi = _theta_arb(flint_arb(t_peak_str), dps=work_dps) / flint_arb.pi()
                            n_rel = int(gram_s["k_lo"]) + int(gram_s["offset"]) + idx_pk
                            s_m = float((flint_arb(n_rel) - th_over_pi).mid())
                            exact_s = max(abs(s_m), abs(s_m + 1.0))
                        else:
                            exact_s = float(gram_s["max_abs_s"])
                        cert_max_s = max(cert_max_s or 0.0, exact_s)
                        cert_anomalies.append(
                            {
                                "anomaly_type": "extreme_s",
                                "t_exact": t_peak_str,
                                "metric_value": f"{exact_s:.6f}",
                            }
                        )
                    else:
                        all_certified = False
                else:
                    # CPU-only worker: rigorously anchor via local Arb Turing walk (never guess offset)
                    ok_s, exact_s, sub_z2 = _certify_extreme_s_local_arb(
                        t_peak_str, dps=work_dps, s_threshold=s_threshold
                    )
                    z_samples.extend(sub_z2)
                    if ok_s and exact_s is not None:
                        cert_max_s = max(cert_max_s or 0.0, exact_s)
                        cert_anomalies.append(
                            {
                                "anomaly_type": "extreme_s",
                                "t_exact": t_peak_str,
                                "metric_value": f"{exact_s:.6f}",
                            }
                        )
                    else:
                        all_certified = False

            else:
                # lehmer_pair / lehmer_triple certification
                want_roots = 3 if m_type == "lehmer_triple" else 2
                roots_l, sub_z = _scan_bracket_arb(
                    lo_s, hi_s, dps=work_dps, surgical_steps=surgical_steps, min_roots_hint=want_roots
                )
                z_samples.extend(sub_z)
                certified_roots.extend(roots_l)
                if len(roots_l) < want_roots:
                    all_certified = False
                if len(roots_l) >= 2:
                    anoms_l, mg = _pair_triple_anomalies_from_roots(
                        roots_l,
                        force_pair=(m_type == "lehmer_pair"),
                        force_triple=(m_type == "lehmer_triple"),
                    )
                    cert_anomalies.extend(anoms_l)
                    if mg is not None:
                        cert_min_gap = mg if cert_min_gap is None else min(cert_min_gap, mg)

        certified_roots = _dedupe_root_strings(certified_roots, dps=work_dps)
        elapsed = time.perf_counter() - t0
        if base_zeros_found is not None:
            out_zeros_found = int(base_zeros_found)
        elif cufft_cache is not None:
            dt_all_c = cufft_cache["dt_all"]
            out_zeros_found = int(np.count_nonzero((dt_all_c >= 0.0) & (dt_all_c < width_f)))
        else:
            out_zeros_found = int(len(certified_roots))

        return {
            "method": tier2_method,
            "zeros_found": out_zeros_found,
            "turing_verified": bool(all_certified and len(cert_anomalies) > 0),
            "telemetry": {
                "max_abs_z": float(max((abs(v) for v in z_samples), default=0.0)),
                "max_abs_s": float(cert_max_s) if cert_max_s is not None else 0.0,
                "min_gap_normalized": cert_min_gap,
                "spacing_histogram": None,
                "pair_corr_histogram": None,
                "fourier_cos": None,
                "gram_block_hist": None,
                "result_hash": _hash_roots(certified_roots),
                "compute_seconds": round(elapsed, 4),
            },
            "anomalies": cert_anomalies,
            "certified_roots": certified_roots,
        }

    # =========================================================================
    # Phase 1a: Recovery Mode (unverified Tier 1 window with missing zeros)
    # =========================================================================
    recovered_roots: List[str] = []
    z_samples: List[float] = []
    cufft_info = None
    gram_turing = None

    if suspect_brackets:
        for entry in suspect_brackets:
            lo_s, hi_s, _, _ = _parse_suspect_bracket(entry)
            roots_b, sub_z = _scan_bracket_arb(
                lo_s, hi_s, dps=work_dps, surgical_steps=surgical_steps, min_roots_hint=2
            )
            z_samples.extend(sub_z)
            if roots_b:
                recovered_roots.extend(roots_b)
        recovered_roots = _dedupe_root_strings(recovered_roots, dps=work_dps)

    # High-T GPU recovery: padded cuFFT + deficit-block fast path (+ uncrossed-min backup).
    # Empty suspect_brackets still enter Phase 1a when prefer_gpu and CUDA are available.
    if t_end_f >= 1e10 and use_gpu and can_use_cufft:

        def _dt_to_str(dt_val: float) -> str:
            with localcontext() as ctx:
                ctx.prec = max(64, work_dps + 16)
                return f"{t_start_d + Decimal(f'{dt_val:.15f}'):.15f}"

        cufft_info = _cufft_padded_window_sweep(t_start_str, t_end_str)
        dt_merged = _merge_arb_roots_into_dt(
            cufft_info["dt_all"], recovered_roots, t_start_str, dps=work_dps
        )
        gram_turing = _verify_window_gram_turing_high_t(
            t_start_str,
            t_end_str,
            dt_merged,
            cufft_info["z_all"],
            cufft_info["delta"],
            use_gpu=use_gpu,
            eval_dt_start=cufft_info["eval_dt_start"],
            eval_dt_end=cufft_info["eval_dt_end"],
            use_outer_anchors=cufft_info["use_outer_anchors"],
            s_threshold=s_threshold,
        )

        # Deficit-block fast path BEFORE ever falling back to a full-window Phase 2 Arb sweep
        rh_anomalies: List[Dict[str, Any]] = []
        if not gram_turing["turing_verified"] and gram_turing.get("deficit_blocks"):
            for ga_dt, gb_dt, deficit in gram_turing["deficit_blocks"]:
                dt_base_arr = np.asarray(cufft_info["dt_all"], dtype=np.float64)
                existing_in_block = int(np.sum((dt_base_arr > float(ga_dt)) & (dt_base_arr < float(gb_dt))))
                expected_min = existing_in_block + max(1, int(deficit))
                blk_roots, sub_z = _recover_deficit_block_with_lagrange_arb(
                    cufft_info,
                    t_start_str,
                    t_start_d,
                    float(ga_dt),
                    float(gb_dt),
                    expected_min,
                    work_dps,
                    surgical_steps,
                )
                z_samples.extend(sub_z)
                if blk_roots:
                    recovered_roots = _dedupe_root_strings(recovered_roots + blk_roots, dps=work_dps)
                    replace_ranges = (
                        [(float(ga_dt), float(gb_dt))]
                        if len(blk_roots) >= existing_in_block
                        else None
                    )
                    dt_merged = _merge_arb_roots_into_dt(
                        cufft_info["dt_all"],
                        recovered_roots,
                        t_start_str,
                        dps=work_dps,
                        replace_ranges=replace_ranges,
                    )
                    gram_turing = _verify_window_gram_turing_high_t(
                        t_start_str,
                        t_end_str,
                        dt_merged,
                        cufft_info["z_all"],
                        cufft_info["delta"],
                        use_gpu=use_gpu,
                        eval_dt_start=cufft_info["eval_dt_start"],
                        eval_dt_end=cufft_info["eval_dt_end"],
                        use_outer_anchors=cufft_info["use_outer_anchors"],
                        s_threshold=s_threshold,
                    )
                    if gram_turing["turing_verified"]:
                        break

            # Still short after scanning deficit blocks -> classify on root-split sub-intervals
            if not gram_turing["turing_verified"] and gram_turing.get("deficit_blocks"):
                for ga_dt, gb_dt, _ in gram_turing["deficit_blocks"]:
                    known_dt = dt_merged[(dt_merged > float(ga_dt)) & (dt_merged < float(gb_dt))]
                    for sub_lo, sub_hi in _split_dt_interval_around_roots(
                        float(ga_dt), float(gb_dt), known_dt, margin=1e-5
                    ):
                        ga_s = _dt_to_str(sub_lo)
                        gb_s = _dt_to_str(sub_hi)
                        clf = _classify_rh_candidate_extremum(ga_s, gb_s, dps=work_dps)
                        if clf is None:
                            continue
                        if clf["classification"] == "real_pair":
                            new_r = [
                                _polish_root_arb_bracket(b_lo, b_hi, dps=work_dps)
                                for b_lo, b_hi in clf["brackets"]
                            ]
                            recovered_roots = _dedupe_root_strings(recovered_roots + new_r, dps=work_dps)
                            dt_merged = _merge_arb_roots_into_dt(
                                cufft_info["dt_all"], recovered_roots, t_start_str, dps=work_dps
                            )
                            gram_turing = _verify_window_gram_turing_high_t(
                                t_start_str,
                                t_end_str,
                                dt_merged,
                                cufft_info["z_all"],
                                cufft_info["delta"],
                                use_gpu=use_gpu,
                                eval_dt_start=cufft_info["eval_dt_start"],
                                eval_dt_end=cufft_info["eval_dt_end"],
                                use_outer_anchors=cufft_info["use_outer_anchors"],
                                s_threshold=s_threshold,
                            )
                            if gram_turing["turing_verified"]:
                                break
                        elif clf.get("anomaly") is not None:
                            rh_anomalies.append(clf["anomaly"])
                    if gram_turing["turing_verified"]:
                        break

        # Uncrossed local-minima backup when deficit_blocks missed wing / broad Rosser deficits
        if not gram_turing["turing_verified"]:
            uncrossed_brackets = _tier2_uncrossed_min_brackets_from_cufft(
                cufft_info, t_start_d, width_f, work_dps, max_brackets=8, half_grid_steps=2
            )
            batch_roots: List[str] = []
            for lo_s, hi_s in uncrossed_brackets:
                roots_b, sub_z = _scan_bracket_arb(
                    lo_s,
                    hi_s,
                    dps=work_dps,
                    surgical_steps=max(surgical_steps, 32),
                    min_roots_hint=2,
                )
                z_samples.extend(sub_z)
                if roots_b:
                    batch_roots.extend(roots_b)
            if batch_roots:
                recovered_roots = _dedupe_root_strings(recovered_roots + batch_roots, dps=work_dps)
                dt_merged = _merge_arb_roots_into_dt(
                    cufft_info["dt_all"], recovered_roots, t_start_str, dps=work_dps
                )
                gram_turing = _verify_window_gram_turing_high_t(
                    t_start_str,
                    t_end_str,
                    dt_merged,
                    cufft_info["z_all"],
                    cufft_info["delta"],
                    use_gpu=use_gpu,
                    eval_dt_start=cufft_info["eval_dt_start"],
                    eval_dt_end=cufft_info["eval_dt_end"],
                    use_outer_anchors=cufft_info["use_outer_anchors"],
                    s_threshold=s_threshold,
                )

            if not gram_turing["turing_verified"]:
                for lo_s, hi_s in uncrossed_brackets:
                    clf = _classify_rh_candidate_extremum(lo_s, hi_s, dps=work_dps)
                    if clf is None:
                        continue
                    if clf["classification"] == "real_pair":
                        new_r = [
                            _polish_root_arb_bracket(b_lo, b_hi, dps=work_dps)
                            for b_lo, b_hi in clf["brackets"]
                        ]
                        recovered_roots = _dedupe_root_strings(recovered_roots + new_r, dps=work_dps)
                        dt_merged = _merge_arb_roots_into_dt(
                            cufft_info["dt_all"], recovered_roots, t_start_str, dps=work_dps
                        )
                        gram_turing = _verify_window_gram_turing_high_t(
                            t_start_str,
                            t_end_str,
                            dt_merged,
                            cufft_info["z_all"],
                            cufft_info["delta"],
                            use_gpu=use_gpu,
                            eval_dt_start=cufft_info["eval_dt_start"],
                            eval_dt_end=cufft_info["eval_dt_end"],
                            use_outer_anchors=cufft_info["use_outer_anchors"],
                            s_threshold=s_threshold,
                        )
                        if gram_turing["turing_verified"]:
                            break
                    elif clf.get("anomaly") is not None:
                        rh_anomalies.append(clf["anomaly"])

        if gram_turing["turing_verified"]:
            elapsed = time.perf_counter() - t0
            dt_win = dt_merged[(dt_merged >= 0.0) & (dt_merged < width_f)]
            anoms_rec, min_g = _pair_triple_anomalies_from_roots(recovered_roots, force_pair=False)
            z_win = cufft_info["z_all"][
                cufft_info["pad_left_steps"] : cufft_info["pad_left_steps"] + cufft_info["num_points"]
            ]
            max_z = float(np.max(np.abs(z_win))) if len(z_win) else float(max((abs(v) for v in z_samples), default=0.0))
            return {
                "method": tier2_method,
                "zeros_found": int(len(dt_win)),
                "turing_verified": True,
                "telemetry": {
                    "max_abs_z": max_z,
                    "max_abs_s": float(gram_turing["max_abs_s"]),
                    "min_gap_normalized": min_g,
                    "spacing_histogram": None,
                    "pair_corr_histogram": None,
                    "fourier_cos": None,
                    "gram_block_hist": None,
                    "result_hash": _hash_roots(recovered_roots),
                    "compute_seconds": round(elapsed, 4),
                },
                "anomalies": anoms_rec,
                "recovered_roots": recovered_roots,
            }

        if rh_anomalies:
            elapsed = time.perf_counter() - t0
            dt_win = dt_merged[(dt_merged >= 0.0) & (dt_merged < width_f)]
            anoms_rec, min_g = _pair_triple_anomalies_from_roots(recovered_roots, force_pair=False)
            return {
                "method": tier2_method,
                "zeros_found": int(len(dt_win)),
                "turing_verified": False,
                "telemetry": {
                    "max_abs_z": float(max((abs(v) for v in z_samples), default=0.0)),
                    "max_abs_s": float(gram_turing["max_abs_s"]),
                    "min_gap_normalized": min_g,
                    "spacing_histogram": None,
                    "pair_corr_histogram": None,
                    "fourier_cos": None,
                    "gram_block_hist": None,
                    "result_hash": _hash_roots(recovered_roots),
                    "compute_seconds": round(elapsed, 4),
                },
                "anomalies": anoms_rec + rh_anomalies,
                "recovered_roots": recovered_roots,
            }

        # GPU Phase 1a exhausted: never fall through to full-window Phase 2 CPU Arb on this window.
        elapsed = time.perf_counter() - t0
        dt_win = dt_merged[(dt_merged >= 0.0) & (dt_merged < width_f)]
        anoms_rec, min_g = _pair_triple_anomalies_from_roots(recovered_roots, force_pair=False)
        z_win = cufft_info["z_all"][
            cufft_info["pad_left_steps"] : cufft_info["pad_left_steps"] + cufft_info["num_points"]
        ]
        max_z = float(np.max(np.abs(z_win))) if len(z_win) else float(max((abs(v) for v in z_samples), default=0.0))
        out_anoms = anoms_rec + rh_anomalies if rh_anomalies else anoms_rec
        return {
            "method": tier2_method,
            "zeros_found": int(len(dt_win)),
            "turing_verified": bool(gram_turing["turing_verified"]),
            "telemetry": {
                "max_abs_z": max_z,
                "max_abs_s": float(gram_turing["max_abs_s"]),
                "min_gap_normalized": min_g,
                "spacing_histogram": None,
                "pair_corr_histogram": None,
                "fourier_cos": None,
                "gram_block_hist": None,
                "result_hash": _hash_roots(recovered_roots),
                "compute_seconds": round(elapsed, 4),
            },
            "anomalies": out_anoms,
            "recovered_roots": recovered_roots,
        }

    elif suspect_brackets and base_zeros_found is not None and len(recovered_roots) > 0:
        # CPU-only surgical recovery verification: use exact Arb theta difference (no FP64 _expected_zero_count)
        if HAS_FLINT and t_end_f >= 1e10:
            flint_ctx.dps = work_dps
            pi_arb = flint_arb.pi()
            smooth_arb = float(((_theta_arb(t_end_str, dps=work_dps) - _theta_arb(t_start_str, dps=work_dps)) / pi_arb).mid())
            expected_hi = round(smooth_arb)
            # Also verify each bracket's enclosing good Gram block in Arb
            gram_blocks_ok = True
            for entry in suspect_brackets:
                lo_s, hi_s, _, _ = _parse_suspect_bracket(entry)
                ok_r, _, _, _ = _certify_rosser_block_arb(lo_s, hi_s, dps=work_dps, surgical_steps=surgical_steps)
                # If deficit >= 2 still remains inside the bracket's Gram block, not yet resolved
                if ok_r:
                    gram_blocks_ok = False
                    break
            total_zeros = int(base_zeros_found) + len(recovered_roots)
            if gram_blocks_ok and abs(total_zeros - expected_hi) <= 2:
                elapsed = time.perf_counter() - t0
                anoms_rec, min_g = _pair_triple_anomalies_from_roots(recovered_roots, force_pair=False)
                return {
                    "method": tier2_method,
                    "zeros_found": total_zeros,
                    "turing_verified": True,
                    "telemetry": {
                        "max_abs_z": float(max((abs(v) for v in z_samples), default=0.0)),
                        "max_abs_s": float(abs(total_zeros - smooth_arb)),
                        "min_gap_normalized": min_g,
                        "spacing_histogram": None,
                        "pair_corr_histogram": None,
                        "fourier_cos": None,
                        "gram_block_hist": None,
                        "result_hash": _hash_roots(recovered_roots),
                        "compute_seconds": round(elapsed, 4),
                    },
                    "anomalies": anoms_rec,
                    "recovered_roots": recovered_roots,
                }
        else:
            expected_int, smooth_count = _expected_zero_count(t_start_f, t_end_f)
            total_zeros = int(base_zeros_found) + len(recovered_roots)
            if abs(total_zeros - expected_int) <= 1:
                elapsed = time.perf_counter() - t0
                anoms_rec, min_g = _pair_triple_anomalies_from_roots(recovered_roots, force_pair=False)
                return {
                    "method": tier2_method,
                    "zeros_found": total_zeros,
                    "turing_verified": True,
                    "telemetry": {
                        "max_abs_z": float(max((abs(v) for v in z_samples), default=0.0)),
                        "max_abs_s": float(abs(total_zeros - smooth_count)),
                        "min_gap_normalized": min_g,
                        "spacing_histogram": None,
                        "pair_corr_histogram": None,
                        "fourier_cos": None,
                        "gram_block_hist": None,
                        "result_hash": _hash_roots(recovered_roots),
                        "compute_seconds": round(elapsed, 4),
                    },
                    "anomalies": anoms_rec,
                    "recovered_roots": recovered_roots,
                }

    # =========================================================================
    # Phase 2: Full-window arbitrary-precision Arb / mpmath fallback
    # =========================================================================
    if t_end_f >= 1e10 and width_f > 50:
        print(
            f"[tier2] REFUSING full-window Phase 2 Arb sweep for high-T super-wide window "
            f"{t_start_str}..{t_end_str} (width={width_f:.0f}); return turing_verified=False"
        )
        guard_roots = list(recovered_roots) if recovered_roots else []
        guard_zeros = int(base_zeros_found) if base_zeros_found is not None else len(guard_roots)
        guard_anom_list: List[Dict[str, Any]] = []
        if guard_roots:
            guard_anom_list, _ = _pair_triple_anomalies_from_roots(guard_roots, force_pair=False)
        guard_anoms = _dedupe_tier2_anomalies(guard_anom_list)
        elapsed_guard = time.perf_counter() - t0
        return {
            "method": tier2_method,
            "zeros_found": int(guard_zeros),
            "turing_verified": False,
            "telemetry": {
                "max_abs_z": float(max((abs(v) for v in z_samples), default=0.0)),
                "max_abs_s": 0.0,
                "min_gap_normalized": None,
                "spacing_histogram": None,
                "pair_corr_histogram": None,
                "fourier_cos": None,
                "gram_block_hist": None,
                "result_hash": _super_window_result_hash(
                    t_start_str,
                    t_end_str,
                    int(guard_zeros),
                    False,
                    guard_roots,
                ),
                "compute_seconds": round(elapsed_guard, 4),
            },
            "anomalies": guard_anoms,
            "recovered_roots": guard_roots,
        }

    t_ref = max(14.0, t_end_f)
    mean_gap = TWO_PI / math.log(t_ref / TWO_PI)
    total_steps = max(16, int(math.ceil(width_f / (mean_gap / float(samples_per_mean_gap)))))

    polished_roots, z_phase2 = _scan_bracket_arb(
        t_start_str, t_end_str, dps=work_dps, surgical_steps=total_steps
    )
    if recovered_roots:
        polished_roots = _dedupe_root_strings(polished_roots + recovered_roots, dps=work_dps)

    # High-T Phase 2: verify in offset/Decimal + Arb space (NEVER cast roots to float64!)
    if t_end_f >= 1e10:
        gram_p2 = _verify_window_gram_turing_arb_high_t(
            t_start_str, t_end_str, polished_roots, dps=work_dps, s_threshold=s_threshold
        )

        # If Phase 2 still comes up short, run RH candidate classifier on deficit Gram blocks
        rh_anomalies_p2: List[Dict[str, Any]] = []
        if not gram_p2["turing_verified"] and gram_p2["missing_count"] > 0:
            candidate_ranges: List[Tuple[str, str]] = []
            with localcontext() as ctx:
                ctx.prec = max(64, work_dps + 16)
                for ga_dt, gb_dt, _ in gram_p2.get("deficit_blocks", []):
                    candidate_ranges.append(
                        (
                            f"{t_start_d + Decimal(f'{ga_dt:.15f}'):.15f}",
                            f"{t_start_d + Decimal(f'{gb_dt:.15f}'):.15f}",
                        )
                    )
            if not candidate_ranges and suspect_brackets:
                for entry in suspect_brackets:
                    lo_s, hi_s, _, _ = _parse_suspect_bracket(entry)
                    candidate_ranges.append((lo_s, hi_s))

            for c_lo, c_hi in candidate_ranges:
                clf = _classify_rh_candidate_extremum(c_lo, c_hi, dps=work_dps)
                if clf is None:
                    continue
                if clf["classification"] == "real_pair":
                    new_r = [
                        _polish_root_arb_bracket(b_lo, b_hi, dps=work_dps)
                        for b_lo, b_hi in clf["brackets"]
                    ]
                    polished_roots = _dedupe_root_strings(polished_roots + new_r, dps=work_dps)
                    gram_p2 = _verify_window_gram_turing_arb_high_t(
                        t_start_str, t_end_str, polished_roots, dps=work_dps, s_threshold=s_threshold
                    )
                    if gram_p2["turing_verified"]:
                        break
                elif clf.get("anomaly") is not None:
                    rh_anomalies_p2.append(clf["anomaly"])

        elapsed = time.perf_counter() - t0
        with localcontext() as ctx:
            ctx.prec = max(64, work_dps + 16)
            dt_zeros_p2 = np.array([float(Decimal(r) - t_start_d) for r in polished_roots], dtype=np.float64)

        hist_counts = [0] * 40
        if len(dt_zeros_p2) >= 2:
            norm_gaps_p2 = np.diff(dt_zeros_p2) / mean_spacing
            counts_p2, _ = np.histogram(norm_gaps_p2, bins=40, range=(0.0, 4.0))
            hist_counts = counts_p2.tolist()

        anomalies_p2: List[Dict[str, Any]] = []
        # Reuse _collect_lehmer_anomalies in offset space, mapping t_exact to full 45+ digit strings
        dt_to_root = {float(dt_zeros_p2[i]): polished_roots[i] for i in range(len(polished_roots))}
        lehmer_p2, min_gap_p2 = _collect_lehmer_anomalies(
            dt_zeros_p2,
            np.empty(0, dtype=np.float64),
            mean_spacing,
            lambda v: dt_to_root.get(v, f"{t_start_d + Decimal(f'{v:.15f}'):.15f}"),
            lehmer_threshold=lehmer_threshold,
        )
        anomalies_p2.extend(lehmer_p2)

        turing_ok_p2 = gram_p2["turing_verified"]
        if not turing_ok_p2 and (gram_p2["missing_count"] > 0 or gram_p2["span_found"] != gram_p2["span_expected"]):
            anomalies_p2.append(
                {
                    "anomaly_type": "missing_zeros",
                    "t_exact": t_start_str,
                    "metric_value": f"found={gram_p2['span_found']},expected={gram_p2['span_expected']}",
                }
            )
        if turing_ok_p2:
            for pk_i, _, pk_s in gram_p2.get("extreme_s_excursions", []):
                anomalies_p2.append(
                    {
                        "anomaly_type": "extreme_s",
                        "t_exact": polished_roots[pk_i],
                        "metric_value": f"{pk_s:.6f}",
                    }
                )
        for g_dt, deficit in gram_p2.get("rosser_violations", []):
            if deficit >= 4:
                with localcontext() as ctx:
                    ctx.prec = max(64, work_dps + 16)
                    g_str = f"{t_start_d + Decimal(f'{g_dt:.15f}'):.15f}"
                anomalies_p2.append(
                    {
                        "anomaly_type": "rosser_violation",
                        "t_exact": g_str,
                        "metric_value": str(deficit),
                    }
                )
        anomalies_p2.extend(rh_anomalies_p2)

        return {
            "method": tier2_method,
            "zeros_found": len(polished_roots),
            "turing_verified": turing_ok_p2,
            "telemetry": {
                "max_abs_z": float(max((abs(v) for v in z_phase2), default=0.0)),
                "max_abs_s": float(gram_p2["max_abs_s"]),
                "min_gap_normalized": min_gap_p2,
                "spacing_histogram": hist_counts,
                "pair_corr_histogram": None,
                "fourier_cos": None,
                "gram_block_hist": None,
                "result_hash": _hash_roots(polished_roots),
                "compute_seconds": round(elapsed, 4),
            },
            "anomalies": anomalies_p2,
        }

    # Low-T (< 1e10) Phase 2 fallback
    zeros_low = np.array([float(r) for r in polished_roots], dtype=np.float64)
    elapsed = time.perf_counter() - t0
    telemetry, anomalies, turing_verified = _build_telemetry_and_anomalies(
        zeros_low,
        np.array(z_phase2, dtype=np.float64),
        t_start_f,
        t_end_f,
        elapsed,
        lehmer_threshold=lehmer_threshold,
        s_threshold=s_threshold,
        use_gpu=False,
        t_start_str=t_start_str,
        include_filtered_hists=False,
    )
    return {
        "method": tier2_method,
        "zeros_found": len(zeros_low),
        "turing_verified": turing_verified,
        "telemetry": telemetry,
        "anomalies": anomalies,
    }