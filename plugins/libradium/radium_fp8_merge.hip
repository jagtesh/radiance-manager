/* radium_fp8_merge.hip -- fused GPU MXFP4 -> block-scaled FP8 weight merge with exact
 * FP32 LoKr + LoRA accumulation, 128x128 block scaling (bf16_up), and unbiased stochastic
 * OCP E4M3FN rounding directly into libr4d's r4d.fp8.frag fragment layout.
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "rad_abi.h"
#include "rad_plugin.h"

namespace radium_fp8_merge {

__device__ __forceinline__ float bf2f(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

__device__ __forceinline__ float e2m1_mag(uint32_t m3) {
    if (m3 < 4u) return 0.5f * (float)m3;
    if (m3 == 4u) return 2.0f;
    if (m3 == 5u) return 3.0f;
    if (m3 == 6u) return 4.0f;
    return 6.0f;
}

__device__ __forceinline__ float e8m0_scale(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return __uint_as_float(0x00400000u); /* 2^-127 */
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                               uint32_t c3, uint32_t k0, uint32_t k1) {
    constexpr uint32_t kMul0  = 0xD2511F53u;
    constexpr uint32_t kMul1  = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t)kMul0 * c0;
        const uint64_t p1 = (uint64_t)kMul1 * c2;
        const uint32_t lo0 = (uint32_t)p0, hi0 = (uint32_t)(p0 >> 32);
        const uint32_t lo1 = (uint32_t)p1, hi1 = (uint32_t)(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ uint8_t nearest_e4m3fn(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint8_t s = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return (uint8_t)(s | 0x7fu);
    if (a >= 0x43e00000u) return (uint8_t)(s | 0x7eu);
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint8_t)(s | q);
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return (uint8_t)(s | 0x7eu);
    return (uint8_t)(s | ((uint32_t)ee << 3) | q);
}

__device__ __forceinline__ uint8_t stochastic_e4m3fn(float x, uint32_t u) {
    const uint32_t xb = __float_as_uint(x);
    const uint8_t sign = (uint8_t)((xb >> 24) & 0x80u);
    const uint32_t a = xb & 0x7fffffffu;
    if (a == 0u || a > 0x7f800000u) return sign;
    if (a >= 0x43e00000u) return (uint8_t)(sign | 0x7eu);
    const float ax = __uint_as_float(a);
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        const uint32_t lo = (uint32_t)scaled;
        const float frac = scaled - (float)lo;
        const float rnd = (float)(u >> 8) * (1.0f / 16777216.0f);
        const uint32_t code = lo + ((frac > 0.0f && rnd < frac) ? 1u : 0u);
        return (uint8_t)(sign | code);
    }
    const uint32_t e_fp8 = ((a >> 23) & 0xffu) - 120u;
    const uint32_t m3    = (a >> 20) & 7u;
    const uint32_t rem20 = a & 0xfffffu;
    const uint32_t code  = ((e_fp8 << 3) | m3) + ((u & 0xfffffu) < rem20 ? 1u : 0u);
    return (uint8_t)(sign | code);
}

template <bool FAST_LOKR>
__global__ __launch_bounds__(256)
void mxfp4_merge_fp8_kernel(const uint8_t* __restrict__ mx_codes,
                            const uint8_t* __restrict__ mx_scales,
                            const void* __restrict__ lora_b,
                            const void* __restrict__ lora_a,
                            const int64_t* __restrict__ lokr_desc,
                            const float* __restrict__ lokr_w1,
                            const uint16_t* __restrict__ lokr_w2,
                            uint8_t* __restrict__ out_w,
                            uint16_t* __restrict__ out_s,
                            int N, int K, int R, int n_lokr, int row_offset,
                            uint32_t seed_lo, uint32_t seed_hi,
                            int b_is_bf16, int a_is_bf16, int stochastic) {
    __shared__ float sA[16][128];
    __shared__ float sMax[8];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n0   = (int)blockIdx.y * 128;
    const int k0   = (int)blockIdx.x * 128;

    const int row      = n0 + warp * 16 + (lane & 15);
    const int row_abs  = row_offset + row;
    const int lh       = lane >> 4;
    const int rt       = (int)blockIdx.y * 8 + warp;
    const int ks_stride = K / 64;
    const int k_grp_base = (k0 + lh * 8) >> 3;

    float val[8][8];

    /* 1. Decode base OCP MXFP4 into 8 groups of 8 consecutive K elements. */
    {
        const uint8_t* crow = mx_codes + (int64_t)row * (K / 2);
        const uint8_t* srow = mx_scales + (int64_t)row * (K / 32);
        #pragma unroll
        for (int ks_loc = 0; ks_loc < 2; ++ks_loc) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int idx = ks_loc * 4 + t;
                const int kc = k0 + ks_loc * 64 + t * 16 + lh * 8;
                const uint32_t c4 = *(const uint32_t*)(crow + (kc >> 1));
                const float sc = e8m0_scale(srow[kc >> 5]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t nib = (c4 >> (4 * j)) & 0xfu;
                    const float m = e2m1_mag(nib & 7u) * sc;
                    val[idx][j] = (nib & 8u) ? -m : m;
                }
            }
        }
    }

    /* 2. Accumulate exact FP32 Kronecker products from full-factor LoKr adapters. */
    for (int li = 0; li < n_lokr; ++li) {
        const int64_t* desc = lokr_desc + (int64_t)li * 6;
        const int64_t A = desc[0], B = desc[1], C = desc[2], E = desc[3];
        const int64_t w1_off = desc[4], w2_off = desc[5];
        if (C <= 0 || E <= 0 || row_abs >= A * C) continue;
        const int64_t a_i = row_abs / C;
        const int64_t c_i = row_abs - a_i * C;
        const float*    w1_row = lokr_w1 + w1_off + a_i * B;
        const uint16_t* w2_row = lokr_w2 + w2_off + c_i * E;
        if constexpr (FAST_LOKR) {
            if ((E & 7) == 0 && (w2_off & 7) == 0) {
                #pragma unroll
                for (int ks_loc = 0; ks_loc < 2; ++ks_loc) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int idx = ks_loc * 4 + t;
                        const int kc = k0 + ks_loc * 64 + t * 16 + lh * 8;
                        const int64_t b_i = kc / E;
                        if (b_i >= B) continue;
                        const float w1_v = w1_row[b_i];
                        const uint4 u = *(const uint4*)(w2_row + (kc - b_i * E));
                        val[idx][0] += w1_v * bf2f((uint16_t)(u.x & 0xffffu));
                        val[idx][1] += w1_v * bf2f((uint16_t)(u.x >> 16));
                        val[idx][2] += w1_v * bf2f((uint16_t)(u.y & 0xffffu));
                        val[idx][3] += w1_v * bf2f((uint16_t)(u.y >> 16));
                        val[idx][4] += w1_v * bf2f((uint16_t)(u.z & 0xffffu));
                        val[idx][5] += w1_v * bf2f((uint16_t)(u.z >> 16));
                        val[idx][6] += w1_v * bf2f((uint16_t)(u.w & 0xffffu));
                        val[idx][7] += w1_v * bf2f((uint16_t)(u.w >> 16));
                    }
                }
                continue;
            }
        }
        #pragma unroll
        for (int ks_loc = 0; ks_loc < 2; ++ks_loc) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int idx = ks_loc * 4 + t;
                const int kc = k0 + ks_loc * 64 + t * 16 + lh * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int64_t kabs = kc + j;
                    const int64_t b_i = kabs / E;
                    if (b_i < B) val[idx][j] += w1_row[b_i] * bf2f(w2_row[kabs - b_i * E]);
                }
            }
        }
    }

    /* 3. Accumulate exact FP32 low-rank LoRA delta B @ A in 16-rank tiles. */
    if (R > 0) {
        const int ar_rr = tid >> 4;
        const int ar_kk = (tid & 15) * 8;
        const uint16_t* b_bf = b_is_bf16 ? (const uint16_t*)lora_b + (int64_t)row * R : nullptr;
        const float*    b_f  = b_is_bf16 ? nullptr : (const float*)lora_b + (int64_t)row * R;
        for (int r0 = 0; r0 < R; r0 += 16) {
            const int rem = (R - r0 < 16) ? (R - r0) : 16;
            if (ar_rr < rem) {
                const int64_t aoff = (int64_t)(r0 + ar_rr) * K + k0 + ar_kk;
                if (a_is_bf16) {
                    const uint4 u = *(const uint4*)((const uint16_t*)lora_a + aoff);
                    sA[ar_rr][ar_kk + 0] = bf2f((uint16_t)(u.x & 0xffffu));
                    sA[ar_rr][ar_kk + 1] = bf2f((uint16_t)(u.x >> 16));
                    sA[ar_rr][ar_kk + 2] = bf2f((uint16_t)(u.y & 0xffffu));
                    sA[ar_rr][ar_kk + 3] = bf2f((uint16_t)(u.y >> 16));
                    sA[ar_rr][ar_kk + 4] = bf2f((uint16_t)(u.z & 0xffffu));
                    sA[ar_rr][ar_kk + 5] = bf2f((uint16_t)(u.z >> 16));
                    sA[ar_rr][ar_kk + 6] = bf2f((uint16_t)(u.w & 0xffffu));
                    sA[ar_rr][ar_kk + 7] = bf2f((uint16_t)(u.w >> 16));
                } else {
                    const float4 f0 = *(const float4*)((const float*)lora_a + aoff);
                    const float4 f1 = *(const float4*)((const float*)lora_a + aoff + 4);
                    sA[ar_rr][ar_kk + 0] = f0.x; sA[ar_rr][ar_kk + 1] = f0.y;
                    sA[ar_rr][ar_kk + 2] = f0.z; sA[ar_rr][ar_kk + 3] = f0.w;
                    sA[ar_rr][ar_kk + 4] = f1.x; sA[ar_rr][ar_kk + 5] = f1.y;
                    sA[ar_rr][ar_kk + 6] = f1.z; sA[ar_rr][ar_kk + 7] = f1.w;
                }
            }
            float br[16];
            #pragma unroll
            for (int rr = 0; rr < 16; ++rr)
                br[rr] = (rr < rem) ? (b_is_bf16 ? bf2f(b_bf[r0 + rr]) : b_f[r0 + rr]) : 0.0f;
            lds_barrier();
            for (int rr = 0; rr < rem; ++rr) {
                const float bv = br[rr];
                #pragma unroll
                for (int ks_loc = 0; ks_loc < 2; ++ks_loc) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int idx = ks_loc * 4 + t;
                        const int kl = ks_loc * 64 + t * 16 + lh * 8;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) val[idx][j] += bv * sA[rr][kl + j];
                    }
                }
            }
            if (r0 + 16 < R) lds_barrier();
        }
    }

    /* 4. 128x128 block scale = bf16_up(max(|W|) / 448.0f). */
    float tmax = 0.0f;
    #pragma unroll
    for (int idx = 0; idx < 8; ++idx)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            tmax = fmaxf(tmax, fabsf(val[idx][j]));

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        tmax = fmaxf(tmax, __shfl_xor(tmax, off, 32));
    if (lane == 0) sMax[warp] = tmax;
    lds_barrier();
    if (tid == 0) {
        float amax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) amax = fmaxf(amax, sMax[w]);
        uint16_t s_bf16 = 0;
        float inv_scale = 0.0f;
        if (amax > 0.0f && isfinite(amax)) {
            uint32_t su = __float_as_uint(amax / 448.0f);
            if (su & 0xffffu) su += 0x10000u;
            uint32_t hi = su >> 16;
            if (hi == 0u) hi = 1u;
            if (hi > 0x7f7fu) hi = 0x7f7fu;
            s_bf16 = (uint16_t)hi;
            const float sf = __uint_as_float((uint32_t)s_bf16 << 16);
            inv_scale = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        }
        out_s[((int64_t)n0 / 128) * (K / 128) + (k0 / 128)] = s_bf16;
        sMax[0] = inv_scale;
    }
    lds_barrier();
    const float inv_scale = sMax[0];

    /* 5. Stochastic (or RTNE) OCP E4M3FN rounding directly into r4d.fp8.frag order. */
    #pragma unroll
    for (int ks_loc = 0; ks_loc < 2; ++ks_loc) {
        const uint64_t tile_base =
            ((uint64_t)rt * (uint64_t)ks_stride + (uint64_t)(blockIdx.x * 2 + ks_loc)) * 1024ULL
            + (uint64_t)lane * 32ULL;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int idx = ks_loc * 4 + t;
            uint32_t lo = 0, hi = 0;
            if (stochastic) {
                const uint32_t cg = (uint32_t)(k_grp_base + ks_loc * 8 + t * 2);
                const uint4 p0 = philox4x32_10((uint32_t)row_abs, cg * 2u,      0u, 0u, seed_lo, seed_hi);
                const uint4 p1 = philox4x32_10((uint32_t)row_abs, cg * 2u + 1u, 0u, 0u, seed_lo, seed_hi);
                lo  = (uint32_t)stochastic_e4m3fn(val[idx][0] * inv_scale, p0.x);
                lo |= (uint32_t)stochastic_e4m3fn(val[idx][1] * inv_scale, p0.y) << 8;
                lo |= (uint32_t)stochastic_e4m3fn(val[idx][2] * inv_scale, p0.z) << 16;
                lo |= (uint32_t)stochastic_e4m3fn(val[idx][3] * inv_scale, p0.w) << 24;
                hi  = (uint32_t)stochastic_e4m3fn(val[idx][4] * inv_scale, p1.x);
                hi |= (uint32_t)stochastic_e4m3fn(val[idx][5] * inv_scale, p1.y) << 8;
                hi |= (uint32_t)stochastic_e4m3fn(val[idx][6] * inv_scale, p1.z) << 16;
                hi |= (uint32_t)stochastic_e4m3fn(val[idx][7] * inv_scale, p1.w) << 24;
            } else {
                lo  = (uint32_t)nearest_e4m3fn(val[idx][0] * inv_scale);
                lo |= (uint32_t)nearest_e4m3fn(val[idx][1] * inv_scale) << 8;
                lo |= (uint32_t)nearest_e4m3fn(val[idx][2] * inv_scale) << 16;
                lo |= (uint32_t)nearest_e4m3fn(val[idx][3] * inv_scale) << 24;
                hi  = (uint32_t)nearest_e4m3fn(val[idx][4] * inv_scale);
                hi |= (uint32_t)nearest_e4m3fn(val[idx][5] * inv_scale) << 8;
                hi |= (uint32_t)nearest_e4m3fn(val[idx][6] * inv_scale) << 16;
                hi |= (uint32_t)nearest_e4m3fn(val[idx][7] * inv_scale) << 24;
            }
            *(uint2*)(out_w + tile_base + (uint64_t)t * 8ULL) = make_uint2(lo, hi);
        }
    }
}

static bool is_codes_dt(uint32_t dt) { return dt == RAD_U8 || dt == RAD_FP4E2M1; }
static bool is_scale_dt(uint32_t dt) { return dt == RAD_U8 || dt == RAD_E8M0; }
static bool is_fp8_dt(uint32_t dt)   { return dt == RAD_U8 || dt == RAD_F8E4M3; }
static bool is_flt_dt(uint32_t dt)   { return dt == RAD_F32 || dt == RAD_BF16; }

}  // namespace radium_fp8_merge

extern "C" int radium_mxfp4_merge_fp8(const RadArgs* a, RadStream stream) {
    using namespace radium_fp8_merge;
    const RadTensor* mx_codes  = rad_arg_in(a, 0);
    const RadTensor* mx_scales = rad_arg_in(a, 1);
    const RadTensor* lora_b    = rad_arg_in(a, 2);
    const RadTensor* lora_a    = rad_arg_in(a, 3);
    const RadTensor* lokr_desc = rad_arg_in(a, 4);
    const RadTensor* lokr_w1   = rad_arg_in(a, 5);
    const RadTensor* lokr_w2   = rad_arg_in(a, 6);
    const RadTensor* out_w     = rad_arg_in(a, 7);
    const RadTensor* out_s     = rad_arg_in(a, 8);
    if (!mx_codes || !mx_scales || !out_w || !out_s) return RAD_E_INVAL;

    const long long N          = rad_args_geti_or(a, "N", 0);
    const long long K          = rad_args_geti_or(a, "K", 0);
    const long long R          = rad_args_geti_or(a, "R", 0);
    const long long n_lokr     = rad_args_geti_or(a, "n_lokr", 0);
    const long long row_offset = rad_args_geti_or(a, "row_offset", 0);
    const uint32_t  seed_lo    = (uint32_t)rad_args_geti_or(a, "seed_lo", 0);
    const uint32_t  seed_hi    = (uint32_t)rad_args_geti_or(a, "seed_hi", 0);
    const int       stochastic = rad_args_geti_or(a, "stochastic", 1) != 0 ? 1 : 0;

    if (N <= 0 || K <= 0 || (N % 128) || (K % 128) || R < 0 || n_lokr < 0 || row_offset < 0 ||
        N > INT32_MAX || K > INT32_MAX || R > INT32_MAX || n_lokr > INT32_MAX ||
        row_offset > INT32_MAX - N)
        return RAD_E_SHAPE;

    if (!is_codes_dt(mx_codes->dtype) || !is_scale_dt(mx_scales->dtype) ||
        !is_fp8_dt(out_w->dtype) || out_s->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    if (!rad_tensor_is_contiguous(mx_codes) || !rad_tensor_is_contiguous(mx_scales) ||
        !rad_tensor_is_contiguous(out_w) || !rad_tensor_is_contiguous(out_s))
        return RAD_E_STRIDE;

    const long long expect_code_cols = (mx_codes->dtype == RAD_FP4E2M1) ? K : (K / 2);
    if (mx_codes->rank != 2 || mx_codes->shape[0] != N || mx_codes->shape[1] != expect_code_cols ||
        mx_scales->rank != 2 || mx_scales->shape[0] != N || mx_scales->shape[1] != K / 32 ||
        out_w->rank != 2 || out_w->shape[0] != N || out_w->shape[1] != K ||
        out_s->rank != 2 || out_s->shape[0] != N / 128 || out_s->shape[1] != K / 128)
        return RAD_E_SHAPE;

    if (!rad_ptr_aligned(mx_codes->data, 4) || !rad_ptr_aligned(out_w->data, 8) ||
        !rad_ptr_aligned(out_s->data, 2))
        return RAD_E_ALIGN;

    if (R > 0) {
        if (!lora_b || !lora_a) return RAD_E_INVAL;
        if (!is_flt_dt(lora_b->dtype) || !is_flt_dt(lora_a->dtype)) return RAD_E_DTYPE;
        if (!rad_tensor_is_contiguous(lora_b) || !rad_tensor_is_contiguous(lora_a)) return RAD_E_STRIDE;
        if (lora_b->rank != 2 || lora_b->shape[0] != N || lora_b->shape[1] != R ||
            lora_a->rank != 2 || lora_a->shape[0] != R || lora_a->shape[1] != K)
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(lora_a->data, 16) ||
            !rad_ptr_aligned(lora_b->data, lora_b->dtype == RAD_F32 ? 4 : 2))
            return RAD_E_ALIGN;
    }

    if (n_lokr > 0) {
        if (!lokr_desc || !lokr_w1 || !lokr_w2) return RAD_E_INVAL;
        if (lokr_desc->dtype != RAD_I64 || lokr_w1->dtype != RAD_F32 || lokr_w2->dtype != RAD_BF16)
            return RAD_E_DTYPE;
        if (!rad_tensor_is_contiguous(lokr_desc) || !rad_tensor_is_contiguous(lokr_w1) ||
            !rad_tensor_is_contiguous(lokr_w2))
            return RAD_E_STRIDE;
        if (lokr_desc->rank != 2 || lokr_desc->shape[0] != n_lokr || lokr_desc->shape[1] != 6)
            return RAD_E_SHAPE;
        if (!rad_ptr_aligned(lokr_desc->data, 8) || !rad_ptr_aligned(lokr_w1->data, 4) ||
            !rad_ptr_aligned(lokr_w2->data, 2))
            return RAD_E_ALIGN;
    }

    const int b_is_bf16 = (lora_b && lora_b->dtype == RAD_BF16) ? 1 : 0;
    const int a_is_bf16 = (lora_a && lora_a->dtype == RAD_BF16) ? 1 : 0;
    const bool fast_lokr = (n_lokr > 0 && lokr_w2 && rad_ptr_aligned(lokr_w2->data, 16));
    const dim3 grid((unsigned)(K / 128), (unsigned)(N / 128));
    if (fast_lokr) {
        mxfp4_merge_fp8_kernel<true><<<grid, dim3(256), 0, (hipStream_t)stream>>>(
            (const uint8_t*)mx_codes->data, (const uint8_t*)mx_scales->data,
            lora_b ? lora_b->data : nullptr, lora_a ? lora_a->data : nullptr,
            (const int64_t*)lokr_desc->data, (const float*)lokr_w1->data,
            (const uint16_t*)lokr_w2->data,
            (uint8_t*)out_w->data, (uint16_t*)out_s->data,
            (int)N, (int)K, (int)R, (int)n_lokr, (int)row_offset,
            seed_lo, seed_hi, b_is_bf16, a_is_bf16, stochastic);
    } else {
        mxfp4_merge_fp8_kernel<false><<<grid, dim3(256), 0, (hipStream_t)stream>>>(
            (const uint8_t*)mx_codes->data, (const uint8_t*)mx_scales->data,
            lora_b ? lora_b->data : nullptr, lora_a ? lora_a->data : nullptr,
            lokr_desc ? (const int64_t*)lokr_desc->data : nullptr,
            lokr_w1 ? (const float*)lokr_w1->data : nullptr,
            lokr_w2 ? (const uint16_t*)lokr_w2->data : nullptr,
            (uint8_t*)out_w->data, (uint16_t*)out_s->data,
            (int)N, (int)K, (int)R, (int)n_lokr, (int)row_offset,
            seed_lo, seed_hi, b_is_bf16, a_is_bf16, stochastic);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
