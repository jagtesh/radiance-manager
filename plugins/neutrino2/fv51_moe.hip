#include <rad_abi.h>
#include "fv51_common.h"

using namespace n2;

namespace {

/* Helper: RDNA4 packed FP16 dot2 -> FP32 accumulate (used for T==1 decode) */
using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_f16(f16x2_t a, f16x2_t b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, false);
}

__device__ __forceinline__ f16x2_t u32_to_f16x2(uint32_t u) {
    return *reinterpret_cast<const f16x2_t*>(&u);
}

__device__ __forceinline__ f16x2_t make_f16x2(float a, float b) {
    f16x2_t v;
    v[0] = (_Float16)a;
    v[1] = (_Float16)b;
    return v;
}

/* ================================================================== Static Graph-Safe Bucketing & Pre-Quant Buffers */
static constexpr int kMaxBucket = 512;
static constexpr int kDnChunkT  = 512;

__device__ int32_t g_exp_cnt[kE];
__device__ int32_t g_exp_tk[kE * kMaxBucket];
__device__ float   g_moe_dn_f32[kDnChunkT * kH];
/* Pre-quantized int8 activations for gu (512 * 2304 = 1.18 MB) or dn (512*8 * 1152 = 4.7 MB) */
__device__ int8_t  g_moe_xi8[kDnChunkT * 8 * kF];
__device__ float   g_moe_xsc[kDnChunkT * 8 * (kF / 64)]; /* max 512*8*18 = 73728 floats = 295 KB */

/* Pre-quantize [N, K] f16 -> [N, K] int8 + [N, K/64] f32 scale (1 wave32 per 64-col group). */
__global__ void k_n2_quant_f16_to_i8_g64(
    const uint16_t* __restrict__ src_f16,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int N, int K
) {
    int G = K >> 6;
    int idx = blockIdx.x * 4 + (threadIdx.x >> 5); /* 4 groups per 128-thread block */
    int lane = threadIdx.x & 31;
    if (idx >= N * G) return;
    int row = idx / G;
    int g   = idx - row * G;

    const uint16_t* xp = src_f16 + (size_t)row * K + g * 64 + lane * 2;
    float x0 = f16_to_f32(xp[0]);
    float x1 = f16_to_f32(xp[1]);
    float amax = wave32_max(fmaxf(fabsf(x0), fabsf(x1)));
    float sc  = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) dst_sc[idx] = sc;
    int8_t* dp = dst_i8 + (size_t)row * K + g * 64 + lane * 2;
    dp[0] = (int8_t)__float2int_rn(fminf(fmaxf(x0 * inv, -127.0f), 127.0f));
    dp[1] = (int8_t)__float2int_rn(fminf(fmaxf(x1 * inv, -127.0f), 127.0f));
}

__global__ void k_n2_moe_bucket(
    const int32_t* __restrict__ expert_ids, /* [T * 8] */
    int tk_start, int tk_count
) {
    int tid = threadIdx.x; /* 0..255 */
    if (tid < kE) g_exp_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < tk_count; i += 256) {
        int tk = tk_start + i;
        int e  = expert_ids[tk];
        int pos = atomicAdd(&g_exp_cnt[e], 1);
        if (pos < kMaxBucket) g_exp_tk[e * kMaxBucket + pos] = tk;
    }
}

__global__ void k_n2_zero_f32(float* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

__global__ void k_n2_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

/* ================================================================== 1. Router GEMM + Top-8 */
__global__ void k_n2_router_topk(
    const uint16_t* __restrict__ x_bf16,   /* [T, 2304] */
    const uint16_t* __restrict__ w_f16,    /* [128, 2304] */
    const float* __restrict__ bias_f32,    /* [128] */
    int32_t* __restrict__ out_ids,         /* [T, 8] */
    float* __restrict__ out_wts,           /* [T, 8] */
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; /* 0..127 */

    __shared__ f16x2_t s_x[kH / 2];
    const uint16_t* xp = x_bf16 + (size_t)t * kH;
    for (int i = tid; i < kH / 2; i += 128)
        s_x[i] = make_f16x2(bf16_to_f32(xp[i * 2]), bf16_to_f32(xp[i * 2 + 1]));
    __syncthreads();

    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_f16 + (size_t)tid * kH);
    float acc = 0.0f;
    for (int i = 0; i < kH / 2; ++i)
        acc = dot2_f16(s_x[i], u32_to_f16x2(wp[i]), acc);
    float sig = 1.0f / (1.0f + expf(-acc));
    float score = sig + bias_f32[tid];

    __shared__ float s_score[128];
    __shared__ float s_sig[128];
    s_score[tid] = score;
    s_sig[tid] = sig;
    __syncthreads();

    if (tid == 0) {
        int ids[8];
        float wts[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best = 0;
            float bv = -1e30f;
            for (int e = 0; e < 128; ++e) {
                if (s_score[e] > bv) { bv = s_score[e]; best = e; }
            }
            ids[k] = best;
            wts[k] = s_sig[best];
            sum += wts[k];
            s_score[best] = -1e30f;
        }
        float inv = (sum > 0.0f) ? (8.0f / sum) : 0.0f;
        for (int k = 0; k < 8; ++k) {
            out_ids[t * 8 + k] = ids[k];
            out_wts[t * 8 + k] = wts[k] * inv;
        }
    }
}

/* ================================================================== 2. Hybrid Trellis Helpers */
/* Decode 1 symbol (4 signed int8 weights) packed into a single uint32_t (4 bytes). */
__device__ __forceinline__ uint32_t hyb_sym_pack4_i8(uint16_t s, const int8_t* __restrict__ s_lut) {
    uint16_t x = (uint16_t)(s ^ (s >> 8));
    x = (uint16_t)(x * 34997u);
    x = (uint16_t)(x ^ (x >> 7));
    uint16_t h1 = (uint16_t)(x * 56109u);
    uint32_t idx10 = (uint32_t)((h1 ^ (h1 >> 9)) & 0x3FFu);
    uint32_t signs = (uint32_t)((h1 >> 10) & 0xFu);
    uint32_t rot   = (uint32_t)((h1 >> 14) & 0x3u);

    uint32_t packed = *reinterpret_cast<const uint32_t*>(s_lut + idx10 * 4);
    uint32_t rpack = (rot == 0) ? packed : ((packed >> (rot * 8)) | (packed << ((4 - rot) * 8)));
    int8_t b0 = (int8_t)(rpack & 0xFFu);
    int8_t b1 = (int8_t)((rpack >> 8) & 0xFFu);
    int8_t b2 = (int8_t)((rpack >> 16) & 0xFFu);
    int8_t b3 = (int8_t)((rpack >> 24) & 0xFFu);

    int8_t w0 = (signs & 1u) ? (int8_t)(-b0) : b0;
    int8_t w1 = (signs & 2u) ? (int8_t)(-b1) : b1;
    int8_t w2 = (signs & 4u) ? (int8_t)(-b2) : b2;
    int8_t w3 = (signs & 8u) ? (int8_t)(-b3) : b3;
    return ((uint32_t)(uint8_t)w0) |
           ((uint32_t)(uint8_t)w1 << 8) |
           ((uint32_t)(uint8_t)w2 << 16) |
           ((uint32_t)(uint8_t)w3 << 24);
}

/* T==1 dot helper */
__device__ __forceinline__ float hyb_sym_dot(
    uint16_t s,
    const int8_t* __restrict__ s_lut,
    const f16x2_t* __restrict__ x2,
    float acc
) {
    uint32_t w4 = hyb_sym_pack4_i8(s, s_lut);
    float v0 = (float)(int8_t)(w4 & 0xFFu);
    float v1 = (float)(int8_t)((w4 >> 8) & 0xFFu);
    float v2 = (float)(int8_t)((w4 >> 16) & 0xFFu);
    float v3 = (float)(int8_t)((w4 >> 24) & 0xFFu);
    acc = dot2_f16(make_f16x2(v0, v1), x2[0], acc);
    acc = dot2_f16(make_f16x2(v2, v3), x2[1], acc);
    return acc;
}

template <int R>
__device__ __forceinline__ uint32_t hyb_init_sr(const uint8_t* __restrict__ blk, int lane) {
    constexpr size_t grp_bytes = (size_t)64 * R;
    const uint8_t* gp8 = blk + 8 * grp_bytes;
    if constexpr (R == 4) {
        uint2 v01 = *reinterpret_cast<const uint2*>(gp8 + lane * 8);
        return v01.y & 0xFFFFu;
    } else if constexpr (R == 5) {
        return (uint32_t)(*reinterpret_cast<const uint16_t*>(gp8 + 256 + lane * 2));
    } else if constexpr (R == 6) {
        return (*reinterpret_cast<const uint32_t*>(gp8 + 256 + lane * 4)) & 0xFFFFu;
    } else if constexpr (R == 7) {
        return (uint32_t)(*reinterpret_cast<const uint16_t*>(gp8 + 384 + lane * 2));
    } else {
        uint4 v = *reinterpret_cast<const uint4*>(gp8 + lane * 16);
        return v.w & 0xFFFFu;
    }
}

/* Extract all 16 symbols of group g into sym[0..15] (registers only, zero scratch). */
template <int R>
__device__ __forceinline__ void hyb_load_group_syms(
    const uint8_t* __restrict__ gp, int lane, uint32_t& sr, uint16_t st[16]
) {
    if constexpr (R == 4) {
        uint2 v = *reinterpret_cast<const uint2*>(gp + lane * 8);
        const uint32_t ws[2] = { v.x, v.y };
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            uint32_t cur = ws[wi];
            #pragma unroll
            for (int si = 0; si < 8; ++si) {
                sr = (sr << 4) | ((cur >> (28 - si * 4)) & 0xFu);
                st[wi * 8 + si] = (uint16_t)sr;
            }
        }
    } else if constexpr (R == 5) {
        uint2 v = *reinterpret_cast<const uint2*>(gp + lane * 8);
        uint32_t w2 = (uint32_t)(*reinterpret_cast<const uint16_t*>(gp + 256 + lane * 2));
        uint64_t hi64 = ((uint64_t)v.x << 32) | (uint64_t)v.y;
        #pragma unroll
        for (int si = 0; si < 12; ++si) {
            sr = (sr << 5) | (uint32_t)((hi64 >> (59 - si * 5)) & 0x1Fu);
            st[si] = (uint16_t)sr;
        }
        uint32_t tail20 = (((uint32_t)hi64 & 0xFu) << 16) | w2;
        #pragma unroll
        for (int si = 0; si < 4; ++si) {
            sr = (sr << 5) | ((tail20 >> (15 - si * 5)) & 0x1Fu);
            st[12 + si] = (uint16_t)sr;
        }
    } else if constexpr (R == 6) {
        uint2 v = *reinterpret_cast<const uint2*>(gp + lane * 8);
        uint32_t w2 = *reinterpret_cast<const uint32_t*>(gp + 256 + lane * 4);
        uint64_t hi64 = ((uint64_t)v.x << 32) | (uint64_t)v.y;
        #pragma unroll
        for (int si = 0; si < 10; ++si) {
            sr = (sr << 6) | (uint32_t)((hi64 >> (58 - si * 6)) & 0x3Fu);
            st[si] = (uint16_t)sr;
        }
        uint64_t tail36 = ((hi64 & 0xFu) << 32) | (uint64_t)w2;
        #pragma unroll
        for (int si = 0; si < 6; ++si) {
            sr = (sr << 6) | (uint32_t)((tail36 >> (30 - si * 6)) & 0x3Fu);
            st[10 + si] = (uint16_t)sr;
        }
    } else if constexpr (R == 7) {
        uint2 v = *reinterpret_cast<const uint2*>(gp + lane * 8);
        uint32_t w2 = *reinterpret_cast<const uint32_t*>(gp + 256 + lane * 4);
        uint32_t w3 = (uint32_t)(*reinterpret_cast<const uint16_t*>(gp + 384 + lane * 2));
        uint64_t hi64 = ((uint64_t)v.x << 32) | (uint64_t)v.y;
        #pragma unroll
        for (int si = 0; si < 9; ++si) {
            sr = (sr << 7) | (uint32_t)((hi64 >> (57 - si * 7)) & 0x7Fu);
            st[si] = (uint16_t)sr;
        }
        uint64_t tail49 = ((hi64 & 1ull) << 48) | ((uint64_t)w2 << 16) | (uint64_t)w3;
        #pragma unroll
        for (int si = 0; si < 7; ++si) {
            sr = (sr << 7) | (uint32_t)((tail49 >> (42 - si * 7)) & 0x7Fu);
            st[9 + si] = (uint16_t)sr;
        }
    } else { /* R == 8 */
        uint4 v = *reinterpret_cast<const uint4*>(gp + lane * 16);
        const uint32_t ws[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t cur = ws[wi];
            #pragma unroll
            for (int si = 0; si < 4; ++si) {
                sr = (sr << 8) | ((cur >> (24 - si * 8)) & 0xFFu);
                st[wi * 4 + si] = (uint16_t)sr;
            }
        }
    }
}

template <int R>
__device__ __forceinline__ float hyb_chunk_dot_r(
    const uint8_t* __restrict__ blk,
    const int8_t* __restrict__ s_lut,
    const f16x2_t* __restrict__ xc2,
    int lane
) {
    constexpr size_t grp_bytes = (size_t)64 * R;
    uint32_t sr = hyb_init_sr<R>(blk, lane);
    float acc = 0.0f;
    for (int g = 0; g < 9; ++g) {
        uint16_t st[16];
        hyb_load_group_syms<R>(blk + (size_t)g * grp_bytes, lane, sr, st);
        const f16x2_t* xg = xc2 + g * 32;
        #pragma unroll
        for (int si = 0; si < 16; ++si)
            acc = hyb_sym_dot(st[si], s_lut, xg + si * 2, acc);
    }
    return acc;
}

__device__ __forceinline__ float hyb_chunk_dot(
    const uint8_t* __restrict__ blk,
    const int8_t* __restrict__ s_lut,
    const f16x2_t* __restrict__ xc2,
    int lane, int r
) {
    switch (r) {
        case 4: return hyb_chunk_dot_r<4>(blk, s_lut, xc2, lane);
        case 5: return hyb_chunk_dot_r<5>(blk, s_lut, xc2, lane);
        case 6: return hyb_chunk_dot_r<6>(blk, s_lut, xc2, lane);
        case 7: return hyb_chunk_dot_r<7>(blk, s_lut, xc2, lane);
        default: return hyb_chunk_dot_r<8>(blk, s_lut, xc2, lane);
    }
}

/* ================================================================== 3. Expert-Grouped INT8 WMMA Chunk Helper */
/* Reads pre-quantized int8 activations directly from L1/L2-cached `x_i8` + `x_sc` (ZERO per-block quantization!). */
template <int R>
__device__ __forceinline__ void hyb_chunk_wmma_i8_r(
    const uint8_t* __restrict__ blk,
    const int8_t* __restrict__ s_lut,
    const int8_t* __restrict__ x_i8,    /* [?, stride_x] pre-quantized int8 */
    const float* __restrict__ x_sc,     /* [?, stride_x / 64] group scales */
    int stride_x, int ch_col_off, int g_base,
    const int32_t* __restrict__ s_tok,  /* [16] local row indices */
    int nt, int lane,
    uint32_t s_w[32][4],
    f8v& acc0, f8v& acc1
) {
    constexpr size_t grp_bytes = (size_t)64 * R;
    uint32_t sr = hyb_init_sr<R>(blk, lane);
    int c = lane & 15;
    int h = lane >> 4;
    int G_tot = stride_x >> 6;
    int tok_c = (c < nt) ? s_tok[c] : -1;

    for (int g = 0; g < 9; ++g) {
        uint16_t st[16];
        hyb_load_group_syms<R>(blk + (size_t)g * grp_bytes, lane, sr, st);

        i8v gacc0 = i8v_zero();
        i8v gacc1 = i8v_zero();
        const int8_t* xp_c = (tok_c >= 0) ? (x_i8 + (size_t)tok_c * stride_x + ch_col_off + g * 64 + h * 8) : nullptr;

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            s_w[lane][0] = hyb_sym_pack4_i8(st[step * 4 + 0], s_lut);
            s_w[lane][1] = hyb_sym_pack4_i8(st[step * 4 + 1], s_lut);
            s_w[lane][2] = hyb_sym_pack4_i8(st[step * 4 + 2], s_lut);
            s_w[lane][3] = hyb_sym_pack4_i8(st[step * 4 + 3], s_lut);

            i2v a = { 0, 0 };
            if (xp_c) a = *reinterpret_cast<const i2v*>(xp_c + step * 16);
            i2v b0 = *reinterpret_cast<const i2v*>(&s_w[c][h * 2]);
            i2v b1 = *reinterpret_cast<const i2v*>(&s_w[16 + c][h * 2]);
            gacc0 = wmma_i8(a, b0, gacc0);
            gacc1 = wmma_i8(a, b1, gacc1);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h * 8 + j;
            if (m < nt) {
                float xsc = x_sc[(size_t)s_tok[m] * G_tot + g_base + g];
                acc0[j] = fmaf((float)gacc0[j], xsc, acc0[j]);
                acc1[j] = fmaf((float)gacc1[j], xsc, acc1[j]);
            }
        }
    }
}

__device__ __forceinline__ void hyb_chunk_wmma_i8(
    const uint8_t* __restrict__ blk,
    const int8_t* __restrict__ s_lut,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    int stride_x, int ch_col_off, int g_base,
    const int32_t* __restrict__ s_tok,
    int nt, int lane, int r,
    uint32_t s_w[32][4],
    f8v& acc0, f8v& acc1
) {
    switch (r) {
        case 4: hyb_chunk_wmma_i8_r<4>(blk, s_lut, x_i8, x_sc, stride_x, ch_col_off, g_base, s_tok, nt, lane, s_w, acc0, acc1); break;
        case 5: hyb_chunk_wmma_i8_r<5>(blk, s_lut, x_i8, x_sc, stride_x, ch_col_off, g_base, s_tok, nt, lane, s_w, acc0, acc1); break;
        case 6: hyb_chunk_wmma_i8_r<6>(blk, s_lut, x_i8, x_sc, stride_x, ch_col_off, g_base, s_tok, nt, lane, s_w, acc0, acc1); break;
        case 7: hyb_chunk_wmma_i8_r<7>(blk, s_lut, x_i8, x_sc, stride_x, ch_col_off, g_base, s_tok, nt, lane, s_w, acc0, acc1); break;
        default: hyb_chunk_wmma_i8_r<8>(blk, s_lut, x_i8, x_sc, stride_x, ch_col_off, g_base, s_tok, nt, lane, s_w, acc0, acc1); break;
    }
}

/* ================================================================== 4. MoE Gate+Up (T==1 direct & T>=2 Expert-Grouped INT8 WMMA) */
__global__ void k_n2_moe_gu_hyb_t1(
    const uint16_t* __restrict__ x_rot_f16,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ gu_pay,
    const uint16_t* __restrict__ gu_al,
    const uint32_t* __restrict__ moe_meta,
    const int8_t* __restrict__ exp_lut,
    float* __restrict__ gu_out,
    int T
) {
    int rb = blockIdx.x;
    int tk = blockIdx.y;
    if (rb >= 72 || tk >= T * 8) return;

    int t = tk >> 3;
    int e = expert_ids[tk];
    int lane = threadIdx.x & 31;
    int ch   = threadIdx.x >> 5;

    __shared__ f16x2_t s_x[kH / 2];
    __shared__ int8_t s_lut[4096];
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_rot_f16 + (size_t)t * kH);
    for (int i = threadIdx.x; i < kH / 2; i += 128) s_x[i] = u32_to_f16x2(xp[i]);
    const uint32_t* lp = reinterpret_cast<const uint32_t*>(exp_lut);
    uint32_t* slp = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = threadIdx.x; i < 1024; i += 128) slp[i] = lp[i];
    __syncthreads();

    uint32_t r_gu   = moe_meta[e * 4 + 0];
    uint32_t off_gu = moe_meta[e * 4 + 2];
    size_t blk_bytes = (size_t)576 * r_gu;
    const uint8_t* blk = gu_pay + off_gu + ((size_t)rb * 4 + ch) * blk_bytes;

    float acc = hyb_chunk_dot(blk, s_lut, s_x + ch * 288, lane, (int)r_gu);

    __shared__ float s_part[4][32];
    s_part[ch][lane] = acc;
    __syncthreads();
    if (ch == 0) {
        int row = rb * 32 + lane;
        float sc = f16_to_f32(gu_al[(size_t)e * kH + row]) * (1.0f / 36.0f);
        float sum = (s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane]) * sc;
        gu_out[(size_t)tk * kH + row] = sum;
    }
}

/* Grid: (72 row-blocks, 128 experts), Block: (128 = 4 chunks x 32 lanes). */
__global__ void k_n2_moe_gu_wmma(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ gu_pay,
    const uint16_t* __restrict__ gu_al,
    const uint32_t* __restrict__ moe_meta,
    const int8_t* __restrict__ exp_lut,
    float* __restrict__ gu_out,
    int t_base
) {
    int rb = blockIdx.x; /* 0..71 */
    int e  = blockIdx.y; /* 0..127 */
    int cnt = g_exp_cnt[e];
    if (cnt <= 0) return;
    if (cnt > kMaxBucket) cnt = kMaxBucket;

    int lane = threadIdx.x & 31;
    int ch   = threadIdx.x >> 5; /* 0..3 */
    int c    = lane & 15;
    int h    = lane >> 4;

    __shared__ int8_t   s_lut[4096];
    __shared__ uint32_t s_w[4][32][4];
    __shared__ float    s_part[4][16][16];
    __shared__ int32_t  s_tk[16];
    __shared__ int32_t  s_tok[16];

    const uint32_t* lp = reinterpret_cast<const uint32_t*>(exp_lut);
    uint32_t* slp = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = threadIdx.x; i < 1024; i += 128) slp[i] = lp[i];
    __syncthreads();

    uint32_t r_gu   = moe_meta[e * 4 + 0];
    uint32_t off_gu = moe_meta[e * 4 + 2];
    size_t blk_bytes = (size_t)576 * r_gu;
    const uint8_t* blk = gu_pay + off_gu + ((size_t)rb * 4 + ch) * blk_bytes;

    for (int b0 = 0; b0 < cnt; b0 += 16) {
        int nt = (cnt - b0 < 16) ? (cnt - b0) : 16;
        if (threadIdx.x < nt) {
            int tk = g_exp_tk[e * kMaxBucket + b0 + threadIdx.x];
            s_tk[threadIdx.x]  = tk;
            s_tok[threadIdx.x] = (tk >> 3) - t_base;
        }
        __syncthreads();

        f8v acc0 = f8v_zero();
        f8v acc1 = f8v_zero();
        hyb_chunk_wmma_i8(blk, s_lut, x_i8, x_sc, kH, ch * 576, ch * 9, s_tok, nt, lane, (int)r_gu,
                          s_w[ch], acc0, acc1);

        /* Reduce sub=0 (rows 0..15) across 4 chunks */
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_part[ch][h * 8 + j][c] = acc0[j];
        __syncthreads();
        if (ch == 0) {
            int row = rb * 32 + c;
            float sc = f16_to_f32(gu_al[(size_t)e * kH + row]) * (1.0f / 36.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int m = h * 8 + j;
                if (m < nt) {
                    float sum = (s_part[0][m][c] + s_part[1][m][c] + s_part[2][m][c] + s_part[3][m][c]) * sc;
                    gu_out[(size_t)s_tk[m] * kH + row] = sum;
                }
            }
        }
        __syncthreads();

        /* Reduce sub=1 (rows 16..31) across 4 chunks */
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_part[ch][h * 8 + j][c] = acc1[j];
        __syncthreads();
        if (ch == 0) {
            int row = rb * 32 + 16 + c;
            float sc = f16_to_f32(gu_al[(size_t)e * kH + row]) * (1.0f / 36.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int m = h * 8 + j;
                if (m < nt) {
                    float sum = (s_part[0][m][c] + s_part[1][m][c] + s_part[2][m][c] + s_part[3][m][c]) * sc;
                    gu_out[(size_t)s_tk[m] * kH + row] = sum;
                }
            }
        }
        __syncthreads();
    }
}

/* ================================================================== 5. Fused SiTU + R51_dn (B=9, D=128) */
__global__ void k_n2_situ_r51_dn(
    const float* __restrict__ gu_in,
    const float* __restrict__ sg_dn,
    const float* __restrict__ Q_dn,
    uint16_t* __restrict__ dn_rot_f16,
    int TK
) {
    int b  = blockIdx.x;
    int tk = blockIdx.y;
    if (b >= 9 || tk >= TK) return;
    int tid = threadIdx.x;

    const float* gp = gu_in + (size_t)tk * kH;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int idx = k * 128 + tid;
        float gate = gp[idx];
        float up   = gp[idx + kF];
        float act = (100.0f * tanhf(gate * 0.25f) * tanhf(up * 0.04f)) / (1.0f + expf(-gate));
        acc = fmaf(Q_dn[b * 9 + k], act * sg_dn[idx], acc);
    }

    int lane = tid & 31;
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float peer = __shfl_xor(acc, stride, 32);
        acc = ((lane & stride) ? -acc : acc) + peer;
    }
    __shared__ float s_buf[128];
    s_buf[tid] = acc;
    __syncthreads();
    #pragma unroll
    for (int stride = 32; stride < 128; stride <<= 1) {
        float a = s_buf[tid];
        float c = s_buf[tid ^ stride];
        __syncthreads();
        s_buf[tid] = ((tid & stride) ? -a : a) + c;
        __syncthreads();
    }
    dn_rot_f16[(size_t)tk * kF + b * 128 + tid] = f32_to_f16(s_buf[tid] * 0.08838834764831845f);
}

/* ================================================================== 6. MoE Down (T==1 direct & T>=2 Expert-Grouped INT8 WMMA) */
__global__ void k_n2_moe_dn_hyb_reduce_t1(
    const uint16_t* __restrict__ dn_rot_f16,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    const uint8_t* __restrict__ dn_pay,
    const uint16_t* __restrict__ dn_al,
    const uint32_t* __restrict__ moe_meta,
    const int8_t* __restrict__ exp_lut,
    uint16_t* __restrict__ out_bf16,
    int T
) {
    int rb = blockIdx.x;
    int t  = blockIdx.y;
    if (rb >= 72 || t >= T) return;
    int lane = threadIdx.x & 31;
    int ch   = threadIdx.x >> 5;
    int row  = rb * 32 + lane;

    __shared__ int8_t s_lut[4096];
    __shared__ f16x2_t s_x[kF / 2];
    __shared__ float s_part[2][32];
    const uint32_t* lp = reinterpret_cast<const uint32_t*>(exp_lut);
    uint32_t* slp = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = threadIdx.x; i < 1024; i += 64) slp[i] = lp[i];
    __syncthreads();

    float total = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int tk = t * 8 + k;
        int e  = expert_ids[tk];
        float wt = expert_wts[tk];
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(dn_rot_f16 + (size_t)tk * kF);
        for (int i = threadIdx.x; i < kF / 2; i += 64) s_x[i] = u32_to_f16x2(xp[i]);
        __syncthreads();

        uint32_t r_dn   = moe_meta[e * 4 + 1];
        uint32_t off_dn = moe_meta[e * 4 + 3];
        size_t blk_bytes = (size_t)576 * r_dn;
        const uint8_t* blk = dn_pay + off_dn + ((size_t)rb * 2 + ch) * blk_bytes;

        float acc = hyb_chunk_dot(blk, s_lut, s_x + ch * 288, lane, (int)r_dn);
        s_part[ch][lane] = acc;
        __syncthreads();
        if (ch == 0) {
            float sc = f16_to_f32(dn_al[(size_t)e * kH + row]) * (1.0f / 36.0f);
            total = fmaf((s_part[0][lane] + s_part[1][lane]) * sc, wt, total);
        }
        __syncthreads();
    }

    if (ch == 0) out_bf16[(size_t)t * kH + row] = f32_to_bf16(total);
}

/* Grid: (72 row-blocks, 128 experts), Block: (64 = 2 chunks x 32 lanes). */
__global__ void k_n2_moe_dn_wmma_accum(
    const int8_t* __restrict__ dn_i8,
    const float* __restrict__ dn_sc,
    const float* __restrict__ expert_wts,
    const uint8_t* __restrict__ dn_pay,
    const uint16_t* __restrict__ dn_al,
    const uint32_t* __restrict__ moe_meta,
    const int8_t* __restrict__ exp_lut,
    float* __restrict__ out_f32, /* [chunk_T, 2304] */
    int t_base
) {
    int rb = blockIdx.x;
    int e  = blockIdx.y;
    int cnt = g_exp_cnt[e];
    if (cnt <= 0) return;
    if (cnt > kMaxBucket) cnt = kMaxBucket;

    int lane = threadIdx.x & 31;
    int ch   = threadIdx.x >> 5; /* 0..1 */
    int c    = lane & 15;
    int h    = lane >> 4;

    __shared__ int8_t   s_lut[4096];
    __shared__ uint32_t s_w[2][32][4];
    __shared__ float    s_part[2][16][16];
    __shared__ int32_t  s_tk[16];
    __shared__ int32_t  s_tk_loc[16];
    __shared__ float    s_wt[16];

    const uint32_t* lp = reinterpret_cast<const uint32_t*>(exp_lut);
    uint32_t* slp = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = threadIdx.x; i < 1024; i += 64) slp[i] = lp[i];
    __syncthreads();

    uint32_t r_dn   = moe_meta[e * 4 + 1];
    uint32_t off_dn = moe_meta[e * 4 + 3];
    size_t blk_bytes = (size_t)576 * r_dn;
    const uint8_t* blk = dn_pay + off_dn + ((size_t)rb * 2 + ch) * blk_bytes;

    for (int b0 = 0; b0 < cnt; b0 += 16) {
        int nt = (cnt - b0 < 16) ? (cnt - b0) : 16;
        if (threadIdx.x < nt) {
            int tk = g_exp_tk[e * kMaxBucket + b0 + threadIdx.x];
            s_tk[threadIdx.x]     = tk;
            s_tk_loc[threadIdx.x] = tk - t_base * 8;
            s_wt[threadIdx.x]     = expert_wts[tk];
        }
        __syncthreads();

        f8v acc0 = f8v_zero();
        f8v acc1 = f8v_zero();
        hyb_chunk_wmma_i8(blk, s_lut, dn_i8, dn_sc, kF, ch * 576, ch * 9, s_tk_loc, nt, lane, (int)r_dn,
                          s_w[ch], acc0, acc1);

        #pragma unroll
        for (int j = 0; j < 8; ++j) s_part[ch][h * 8 + j][c] = acc0[j];
        __syncthreads();
        if (ch == 0) {
            int row = rb * 32 + c;
            float sc = f16_to_f32(dn_al[(size_t)e * kH + row]) * (1.0f / 36.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int m = h * 8 + j;
                if (m < nt) {
                    int tok_local = (s_tk[m] >> 3) - t_base;
                    float val = (s_part[0][m][c] + s_part[1][m][c]) * sc * s_wt[m];
                    atomicAdd(&out_f32[(size_t)tok_local * kH + row], val);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) s_part[ch][h * 8 + j][c] = acc1[j];
        __syncthreads();
        if (ch == 0) {
            int row = rb * 32 + 16 + c;
            float sc = f16_to_f32(dn_al[(size_t)e * kH + row]) * (1.0f / 36.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int m = h * 8 + j;
                if (m < nt) {
                    int tok_local = (s_tk[m] >> 3) - t_base;
                    float val = (s_part[0][m][c] + s_part[1][m][c]) * sc * s_wt[m];
                    atomicAdd(&out_f32[(size_t)tok_local * kH + row], val);
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

extern "C" {

int n2_router_topk(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_router_topk<<<dim3(T), dim3(128), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[1].data),
        static_cast<const float*>(a->t[2].data),
        static_cast<int32_t*>(a->t[3].data),
        static_cast<float*>(a->t[4].data),
        T);
    return RAD_OK;
}

int n2_moe_gu_hyb(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    if (T == 1) {
        k_n2_moe_gu_hyb_t1<<<dim3(72, 8), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const int32_t*>(a->t[1].data),
            static_cast<const uint8_t*>(a->t[2].data),
            static_cast<const uint16_t*>(a->t[3].data),
            static_cast<const uint32_t*>(a->t[4].data),
            static_cast<const int8_t*>(a->t[5].data),
            static_cast<float*>(a->t[6].data),
            T);
    } else {
        int8_t* d_xi8 = nullptr;
        float*  d_xsc = nullptr;
        (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_xi8), HIP_SYMBOL(g_moe_xi8));
        (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_xsc), HIP_SYMBOL(g_moe_xsc));
        for (int t0 = 0; t0 < T; t0 += kDnChunkT) {
            int ct = (T - t0 < kDnChunkT) ? (T - t0) : kDnChunkT;
            int n_grps = ct * (kH / 64);
            k_n2_quant_f16_to_i8_g64<<<(n_grps + 3) / 4, 128, 0, st>>>(
                static_cast<const uint16_t*>(a->t[0].data) + (size_t)t0 * kH,
                d_xi8, d_xsc, ct, kH);
            k_n2_moe_bucket<<<1, 256, 0, st>>>(
                static_cast<const int32_t*>(a->t[1].data), t0 * 8, ct * 8);
            k_n2_moe_gu_wmma<<<dim3(72, kE), dim3(128), 0, st>>>(
                d_xi8, d_xsc,
                static_cast<const uint8_t*>(a->t[2].data),
                static_cast<const uint16_t*>(a->t[3].data),
                static_cast<const uint32_t*>(a->t[4].data),
                static_cast<const int8_t*>(a->t[5].data),
                static_cast<float*>(a->t[6].data),
                t0);
        }
    }
    return RAD_OK;
}

int n2_situ_r51_dn(const RadArgs* a, RadStream s) {
    int TK = (int)a->t[0].shape[0];
    if (TK <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_situ_r51_dn<<<dim3(9, TK), dim3(128), 0, st>>>(
        static_cast<const float*>(a->t[0].data),
        static_cast<const float*>(a->t[1].data),
        static_cast<const float*>(a->t[2].data),
        static_cast<uint16_t*>(a->t[3].data),
        TK);
    return RAD_OK;
}

int n2_moe_dn_hyb_reduce(const RadArgs* a, RadStream s) {
    int T = (int)a->t[1].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    if (T == 1) {
        k_n2_moe_dn_hyb_reduce_t1<<<dim3(72, 1), dim3(64), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const int32_t*>(a->t[1].data),
            static_cast<const float*>(a->t[2].data),
            static_cast<const uint8_t*>(a->t[3].data),
            static_cast<const uint16_t*>(a->t[4].data),
            static_cast<const uint32_t*>(a->t[5].data),
            static_cast<const int8_t*>(a->t[6].data),
            static_cast<uint16_t*>(a->t[7].data),
            T);
    } else {
        float*  d_tmp = nullptr;
        int8_t* d_xi8 = nullptr;
        float*  d_xsc = nullptr;
        (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_tmp), HIP_SYMBOL(g_moe_dn_f32));
        (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_xi8), HIP_SYMBOL(g_moe_xi8));
        (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_xsc), HIP_SYMBOL(g_moe_xsc));
        for (int t0 = 0; t0 < T; t0 += kDnChunkT) {
            int ct = (T - t0 < kDnChunkT) ? (T - t0) : kDnChunkT;
            int64_t n_el = (int64_t)ct * kH;
            int n_grps = (ct * 8) * (kF / 64);
            k_n2_quant_f16_to_i8_g64<<<(n_grps + 3) / 4, 128, 0, st>>>(
                static_cast<const uint16_t*>(a->t[0].data) + (size_t)(t0 * 8) * kF,
                d_xi8, d_xsc, ct * 8, kF);
            k_n2_zero_f32<<<(n_el + 255) / 256, 256, 0, st>>>(d_tmp, n_el);
            k_n2_moe_bucket<<<1, 256, 0, st>>>(
                static_cast<const int32_t*>(a->t[1].data), t0 * 8, ct * 8);
            k_n2_moe_dn_wmma_accum<<<dim3(72, kE), dim3(64), 0, st>>>(
                d_xi8, d_xsc,
                static_cast<const float*>(a->t[2].data),
                static_cast<const uint8_t*>(a->t[3].data),
                static_cast<const uint16_t*>(a->t[4].data),
                static_cast<const uint32_t*>(a->t[5].data),
                static_cast<const int8_t*>(a->t[6].data),
                d_tmp, t0);
            k_n2_f32_to_bf16<<<(n_el + 255) / 256, 256, 0, st>>>(
                d_tmp, static_cast<uint16_t*>(a->t[7].data) + (size_t)t0 * kH, n_el);
        }
    }
    return RAD_OK;
}

} // extern "C"
