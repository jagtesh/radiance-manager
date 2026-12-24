#include <rad_abi.h>
#include <rad_plugin.h>
#include "fv51_common.h"
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using namespace n2;

namespace {

/* ================================================================== 1. 4-tier Embed + R51_inv + embed_norm */
/* Grid: (T, 1, 1), Block: (256, 1, 1). Each block decodes one token's 2304-dim embedding. */
__global__ void k_n2_embed(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ tier_of_tok,
    const uint32_t* __restrict__ row_of_tok,
    const float* __restrict__ t0_w,       /* [58, 2304] */
    const uint8_t* __restrict__ q4_q,     /* [16384, 1152] */
    const uint16_t* __restrict__ q4_sc,   /* [16384, 18] fp16 */
    const uint8_t* __restrict__ q3_q,     /* [32768, 864] */
    const uint16_t* __restrict__ q3_sc,   /* [32768, 18] fp16 */
    const uint8_t* __restrict__ tail_p,   /* [150848, 4, 126] */
    const uint16_t* __restrict__ tail_al, /* [150848] fp16 */
    const int8_t* __restrict__ vocab_lut, /* [1024, 4] */
    const float* __restrict__ emb_Q,      /* [9, 9] */
    const float* __restrict__ emb_sg,     /* [2304] */
    const float* __restrict__ emb_norm_w, /* [2304] */
    uint16_t* __restrict__ out_bf16,      /* [T, 2304] */
    int T
) {
    int tok_idx = blockIdx.x;
    if (tok_idx >= T) return;
    int tid = threadIdx.x; /* 0..255 */

    __shared__ float s_w[kH];
    __shared__ float s_Q[81];
    __shared__ float s_red[8];
    if (tid < 81) s_Q[tid] = emb_Q[tid];
    __syncthreads();

    int32_t tok = token_ids[tok_idx];
    if (tok < 0 || tok >= kVReal) {
        for (int i = tid; i < kH; i += 256) out_bf16[(size_t)tok_idx * kH + i] = 0;
        return;
    }

    uint8_t tier = tier_of_tok[tok];
    uint32_t row = row_of_tok[tok];

    if (tier == 3) {
        /* Unrotated FP32 directly */
        const float* src = t0_w + (size_t)row * kH;
        for (int i = tid; i < kH; i += 256) s_w[i] = src[i];
    } else if (tier == 0) {
        /* Plain row-major NF4 g128 */
        const uint8_t* pq = q4_q + (size_t)row * 1152;
        const uint16_t* ps = q4_sc + (size_t)row * 18;
        for (int i = tid; i < 1152; i += 256) {
            uint8_t b = pq[i];
            float sc = f16_to_f32(ps[i >> 6]);
            s_w[i * 2]     = kE3_NF4_F[b & 0xFu] * sc;
            s_w[i * 2 + 1] = kE3_NF4_F[b >> 4]   * sc;
        }
    } else if (tier == 1) {
        /* Plain row-major NF3 g128 (864 = 18*48 B/row, 3 bytes per 8 weights) */
        const uint8_t* pq = q3_q + (size_t)row * 864;
        const uint16_t* ps = q3_sc + (size_t)row * 18;
        for (int blk8 = tid; blk8 < 288; blk8 += 256) {
            int g = blk8 >> 4;
            int sub = blk8 & 15;
            const uint8_t* p = pq + g * 48 + sub * 3;
            uint32_t u24 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            float sc = f16_to_f32(ps[g]);
            int base = blk8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                s_w[base + j] = kE3_NF3_F[(u24 >> (j * 3)) & 7u] * sc;
        }
    } else {
        /* Tier 2: tail_p [n_rows, 4, 126], r=7 */
        float sc = f16_to_f32(tail_al[row]);
        __shared__ uint8_t s_sym[4][144];
        /* 72 groups of 7 bytes total (4 chunks * 18 groups) */
        if (tid < 72) {
            int ch = tid / 18;
            int g  = tid % 18;
            const uint8_t* gp = tail_p + ((size_t)row * 4 + ch) * 126 + g * 7;
            uint64_t v = ((uint64_t)gp[0] << 48) | ((uint64_t)gp[1] << 40) |
                         ((uint64_t)gp[2] << 32) | ((uint64_t)gp[3] << 24) |
                         ((uint64_t)gp[4] << 16) | ((uint64_t)gp[5] <<  8) |
                         ((uint64_t)gp[6]);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                s_sym[ch][g * 8 + j] = (uint8_t)((v >> ((7 - j) * 7)) & 0x7Fu);
        }
        __syncthreads();
        for (int idx = tid; idx < 576; idx += 256) {
            int ch = idx / 144;
            int t  = idx % 144;
            uint32_t s2 = s_sym[ch][(t + 142) % 144];
            uint32_t s1 = s_sym[ch][(t + 143) % 144];
            uint32_t s0 = s_sym[ch][t];
            uint16_t st = (uint16_t)(((s2 << 14) | (s1 << 7) | s0) & 0xFFFFu);
            float v4[4];
            decode_hyb_vec4_lut(st, vocab_lut, v4);
            int base = ch * 576 + t * 4;
            s_w[base + 0] = v4[0] * sc;
            s_w[base + 1] = v4[1] * sc;
            s_w[base + 2] = v4[2] * sc;
            s_w[base + 3] = v4[3] * sc;
        }
    }
    __syncthreads();

    /* Unrotate R51_inv if tier != 3: B=9, D=256 */
    if (tier != 3) {
        float u[9];
        /* 1. Q^T across B=9 for column tid in 0..255 */
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 9; ++k) acc += s_Q[k * 9 + b] * s_w[k * 256 + tid];
            u[b] = acc;
        }
        __syncthreads();
        /* 2. FWHT-256 for each block b=0..8 */
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            s_w[b * 256 + tid] = u[b];
        }
        __syncthreads();
        for (int b = 0; b < 9; ++b) {
            float* rowp = s_w + b * 256;
            float val = rowp[tid];
            /* First 5 stages via wave32 shuffle */
            int lane = tid & 31;
            #pragma unroll
            for (int stride = 1; stride < 32; stride <<= 1) {
                float peer = __shfl_xor(val, stride, 32);
                val = ((lane & stride) ? -val : val) + peer;
            }
            rowp[tid] = val;
            __syncthreads();
            /* Remaining 3 stages (32, 64, 128) in shared memory */
            #pragma unroll
            for (int stride = 32; stride < 256; stride <<= 1) {
                float a = rowp[tid];
                float c = rowp[tid ^ stride];
                __syncthreads();
                rowp[tid] = ((tid & stride) ? -a : a) + c;
                __syncthreads();
            }
            /* Scale 1/16 and multiply by sg */
            rowp[tid] = rowp[tid] * 0.0625f * emb_sg[b * 256 + tid];
        }
        __syncthreads();
    }

    /* Apply embed_norm (RMSNorm with eps=1e-6) and write BF16 */
    float ss = 0.0f;
    for (int i = tid; i < kH; i += 256) {
        float v = s_w[i];
        ss += v * v;
    }
    ss = wave32_sum(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = s_red[tid];
    tot = wave32_sum(tot);
    if (tid == 0) s_red[0] = rsqrtf(tot / (float)kH + 1e-6f);
    __syncthreads();
    float inv_rms = s_red[0];

    uint16_t* dst = out_bf16 + (size_t)tok_idx * kH;
    for (int i = tid; i < kH; i += 256) {
        dst[i] = f32_to_bf16(s_w[i] * inv_rms * emb_norm_w[i]);
    }
}

/* ================================================================== 2. Fused RMSNorm + R51 Rotation */
/* Supports K=2304 (B=9, D=256). Writes x_norm (BF16) and x_rot (F16). Grid: (T, 1, 1), Block: (256). */
__global__ void k_n2_rmsnorm_r51_2304(
    const uint16_t* __restrict__ x_bf16, /* [T, 2304] */
    const float* __restrict__ norm_w,    /* [2304] */
    const float* __restrict__ sg,        /* [2304] */
    const float* __restrict__ Q,         /* [9, 9] */
    uint16_t* __restrict__ out_norm_bf16,/* [T, 2304] (may be null) */
    uint16_t* __restrict__ out_rot_f16,  /* [T, 2304] */
    int T
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    __shared__ float s_x[kH];
    __shared__ float s_Q[81];
    __shared__ float s_red[8];
    if (tid < 81) s_Q[tid] = Q[tid];

    const uint16_t* src = x_bf16 + (size_t)row * kH;
    float ss = 0.0f;
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        float v = bf16_to_f32(src[b * 256 + tid]);
        s_x[b * 256 + tid] = v;
        ss += v * v;
    }
    ss = wave32_sum(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    float tot = (tid < 8) ? s_red[tid] : 0.0f;
    tot = wave32_sum(tot);
    if (tid == 0) s_red[0] = rsqrtf(tot / (float)kH + 1e-6f);
    __syncthreads();
    float inv_rms = s_red[0];

    /* Apply norm_w (write unrotated x_norm if requested) and sg */
    float xn[9];
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        int idx = b * 256 + tid;
        float v = s_x[idx] * inv_rms * norm_w[idx];
        if (out_norm_bf16) out_norm_bf16[(size_t)row * kH + idx] = f32_to_bf16(v);
        xn[b] = v * sg[idx];
    }
    __syncthreads();

    /* Apply Q (forward: out[b] = sum_k Q[b, k] * xn[k]) */
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc += s_Q[b * 9 + k] * xn[k];
        s_x[b * 256 + tid] = acc;
    }
    __syncthreads();

    /* Apply normalized FWHT-256 per block b=0..8 */
    uint16_t* dst = out_rot_f16 + (size_t)row * kH;
    int lane = tid & 31;
    for (int b = 0; b < 9; ++b) {
        float* rp = s_x + b * 256;
        float val = rp[tid];
        #pragma unroll
        for (int stride = 1; stride < 32; stride <<= 1) {
            float peer = __shfl_xor(val, stride, 32);
            val = ((lane & stride) ? -val : val) + peer;
        }
        rp[tid] = val;
        __syncthreads();
        #pragma unroll
        for (int stride = 32; stride < 256; stride <<= 1) {
            float a = rp[tid];
            float c = rp[tid ^ stride];
            __syncthreads();
            rp[tid] = ((tid & stride) ? -a : a) + c;
            __syncthreads();
        }
        dst[b * 256 + tid] = f32_to_f16(rp[tid] * 0.0625f);
    }
}

/* ================================================================== 3. Output Gate + R51_o (K=3072, B=3, D=1024) */
/* Grid: (T, 1, 1), Block: (256, 1, 1). Each thread handles 4 elements per 1024-block. */
__global__ void k_n2_gate_r51_o(
    const uint16_t* __restrict__ attn_bf16,  /* [T, 3072] */
    const uint16_t* __restrict__ ogate_bf16, /* [T, 3072] */
    const float* __restrict__ sg_o,          /* [3072] */
    const float* __restrict__ Q_o,           /* [3, 3] */
    uint16_t* __restrict__ out_unrot_bf16,   /* [T, 3072] */
    uint16_t* __restrict__ out_rot_f16,      /* [T, 3072] */
    int T
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x; /* 0..255 */
    __shared__ float s_buf[1024];
    __shared__ float s_Q[9];
    if (tid < 9) s_Q[tid] = Q_o[tid];
    __syncthreads();

    const uint16_t* pa = attn_bf16 + (size_t)row * 3072;
    const uint16_t* pg = ogate_bf16 + (size_t)row * 3072;
    uint16_t* pu = out_unrot_bf16 + (size_t)row * 3072;
    uint16_t* pr = out_rot_f16 + (size_t)row * 3072;

    /* Compute gated output and sg_o-multiplied values for all 3 blocks */
    float x0[4], x1[4], x2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = tid * 4 + j;
        auto gate_one = [&](int idx) {
            float a = bf16_to_f32(pa[idx]);
            float g = bf16_to_f32(pg[idx]);
            float y = a / (1.0f + expf(-g));
            pu[idx] = f32_to_bf16(y);
            return y * sg_o[idx];
        };
        x0[j] = gate_one(c);
        x1[j] = gate_one(1024 + c);
        x2[j] = gate_one(2048 + c);
    }

    /* For each output block b=0..2: mix with Q_o[b, :], then FWHT-1024 */
    for (int b = 0; b < 3; ++b) {
        float q0 = s_Q[b * 3 + 0], q1 = s_Q[b * 3 + 1], q2 = s_Q[b * 3 + 2];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            s_buf[tid * 4 + j] = q0 * x0[j] + q1 * x1[j] + q2 * x2[j];
        __syncthreads();
        /* 10 stages of FWHT-1024 */
        for (int stride = 1; stride < 1024; stride <<= 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int i = tid + j * 256;
                if ((i & stride) == 0) {
                    float a = s_buf[i];
                    float c = s_buf[i + stride];
                    s_buf[i] = a + c;
                    s_buf[i + stride] = a - c;
                }
            }
            __syncthreads();
        }
        const float sc = 0.03125f; /* 1 / sqrt(1024) */
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            pr[b * 1024 + tid * 4 + j] = f32_to_f16(s_buf[tid * 4 + j] * sc);
        __syncthreads();
    }
}

/* RDNA4 packed FP16 helpers */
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

/* ================================================================== 4. NF4 g128 GEMM (Target + EAGLE-3) */
/* Iteration 2: 256-entry half2 byte LUT in LDS + v_dot2_f32_f16 + TN=8 multi-token weight reuse.
 * Per-group s_x[4][8][64] (8 KB LDS total, works for any K up to 9216+ with high occupancy!).
 * Grid: (M/32, (T + 7) / 8, 1), Block: (128, 1, 1). */
template <int TN>
__global__ void k_n2_nf4_gemm_t(
    const uint16_t* __restrict__ x,       /* [T, K] f16 or bf16 */
    const uint8_t* __restrict__ pay,      /* [M/32, G, 4, 32, 16] */
    const uint16_t* __restrict__ sc,      /* [M/32, G, 32] f16 */
    const uint16_t* __restrict__ resid,   /* optional [T, M] bf16 */
    void* __restrict__ out,               /* [T, M] bf16 or f32 */
    int T, int M, int K,
    int x_is_bf16, int use_e3_centroids, int y_is_f32
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * TN;
    if (rb * 32 >= M || t0 >= T) return;
    int nt = (T - t0 < TN) ? (T - t0) : TN;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5; /* 0..3: splits G groups across 4 waves */
    int G = K >> 7;
    const float* lut = use_e3_centroids ? kE3_NF4_F : kNF4_H;

    /* 1 KB pre-expanded byte->half2 LUT */
    __shared__ f16x2_t s_lut2[256];
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_lut2[i] = make_f16x2(lut[i & 0xFu], lut[(i >> 4) & 0xFu]);
    }
    /* Per-wave input tile: 4 waves x TN tokens x 64 f16x2 (128 halfs) */
    __shared__ f16x2_t s_x[4][TN][64];
    __syncthreads();

    float acc[TN];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) acc[tt] = 0.0f;

    for (int g = wid; g < G; g += 4) {
        /* Wave cooperatively loads group g (128 halfs = 64 f16x2) for nt tokens into s_x[wid] */
        for (int tt = 0; tt < nt; ++tt) {
            const uint16_t* xp = x + (size_t)(t0 + tt) * K + g * 128;
            if (x_is_bf16) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int idx = lane + j * 32;
                    s_x[wid][tt][idx] = make_f16x2(bf16_to_f32(xp[idx * 2]), bf16_to_f32(xp[idx * 2 + 1]));
                }
            } else {
                const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(xp);
                s_x[wid][tt][lane]      = u32_to_f16x2(xp32[lane]);
                s_x[wid][tt][lane + 32] = u32_to_f16x2(xp32[lane + 32]);
            }
        }
        /* All 32 lanes of this wave are lockstep on RDNA4 wave32; __syncwarp-equivalent fence not needed,
         * but wave-local LDS read is safe within wave32. */

        float scale = f16_to_f32(sc[((size_t)rb * G + g) * 32 + lane]);
        float gacc[TN];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) gacc[tt] = 0.0f;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            size_t off = ((((size_t)rb * G + g) * 4 + c) * 32 + lane) * 16;
            uint4 v = *reinterpret_cast<const uint4*>(pay + off);
            const uint32_t words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t u = words[w];
                f16x2_t w0 = s_lut2[u & 0xFFu];
                f16x2_t w1 = s_lut2[(u >> 8) & 0xFFu];
                f16x2_t w2 = s_lut2[(u >> 16) & 0xFFu];
                f16x2_t w3 = s_lut2[(u >> 24) & 0xFFu];
                int base = c * 16 + w * 4;
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    if (tt < nt) {
                        gacc[tt] = dot2_f16(w0, s_x[wid][tt][base + 0], gacc[tt]);
                        gacc[tt] = dot2_f16(w1, s_x[wid][tt][base + 1], gacc[tt]);
                        gacc[tt] = dot2_f16(w2, s_x[wid][tt][base + 2], gacc[tt]);
                        gacc[tt] = dot2_f16(w3, s_x[wid][tt][base + 3], gacc[tt]);
                    }
                }
            }
        }
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            if (tt < nt) acc[tt] = fmaf(gacc[tt], scale, acc[tt]);
        }
    }

    __shared__ float s_part[4][TN][32];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) s_part[wid][tt][lane] = acc[tt];
    __syncthreads();
    if (wid == 0) {
        int row = rb * 32 + lane;
        for (int tt = 0; tt < nt; ++tt) {
            float sum = s_part[0][tt][lane] + s_part[1][tt][lane] + s_part[2][tt][lane] + s_part[3][tt][lane];
            size_t oidx = (size_t)(t0 + tt) * M + row;
            if (resid) sum += bf16_to_f32(resid[oidx]);
            if (y_is_f32)
                static_cast<float*>(out)[oidx] = sum;
            else
                static_cast<uint16_t*>(out)[oidx] = f32_to_bf16(sum);
        }
    }
}

/* ================================================================== 4b. NF4 g128 FP8 WMMA GEMM (T >= 2, TN = 16) */
/* Pre-quantize x ONCE per call into static 2.35 MB buffer (100% HIP-graph safe), eliminating
 * 96x redundant quantization and all __syncthreads() inside the G loop! */
static constexpr int kCoreFp8Cap = 256 * 9216; /* 2.35 MB: holds 1024x2304, 768x3072, or 256x9216 */
__device__ uint8_t g_core_xfp8[kCoreFp8Cap];
__device__ float   g_core_xsc[kCoreFp8Cap / 128];

__global__ void k_n2_quant_to_fp8_g128(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_sc,
    int N, int K, int x_is_bf16
) {
    int G = K >> 7;
    int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (idx >= N * G) return;
    int row = idx / G;
    int g   = idx - row * G;

    const uint16_t* xp = x + (size_t)row * K + g * 128 + lane * 4;
    float v0 = x_is_bf16 ? bf16_to_f32(xp[0]) : f16_to_f32(xp[0]);
    float v1 = x_is_bf16 ? bf16_to_f32(xp[1]) : f16_to_f32(xp[1]);
    float v2 = x_is_bf16 ? bf16_to_f32(xp[2]) : f16_to_f32(xp[2]);
    float v3 = x_is_bf16 ? bf16_to_f32(xp[3]) : f16_to_f32(xp[3]);
    float amax = wave32_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float xsc  = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    float inv  = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) dst_sc[idx] = xsc;
    *reinterpret_cast<uint32_t*>(dst_fp8 + (size_t)row * K + g * 128 + lane * 4) =
        pack4_fp8(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
}

__global__ void k_n2_nf4_gemm_wmma(
    const uint8_t* __restrict__ x_fp8,    /* [ct, K] pre-quantized fp8 */
    const float* __restrict__ x_sc,       /* [ct, G] */
    const uint8_t* __restrict__ pay,      /* [M/32, G, 4, 32, 16] */
    const uint16_t* __restrict__ sc,      /* [M/32, G, 32] f16 */
    const uint16_t* __restrict__ resid,   /* optional [T, M] bf16 (offset by t_base) */
    void* __restrict__ out,               /* [T, M] bf16 or f32 (offset by t_base) */
    int ct, int M, int K,
    int use_e3_centroids, int y_is_f32
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (rb * 32 >= M || t0 >= ct) return;
    int nt = (ct - t0 < 16) ? (ct - t0) : 16;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int sub  = wid & 1;
    int gw   = wid >> 1;
    int c_l  = lane & 15;
    int h_l  = lane >> 4;
    int G    = K >> 7;
    const float* lut = use_e3_centroids ? kE3_NF4_F : kNF4_H;

    __shared__ uint16_t s_lut_fp8[256];
    for (int i = threadIdx.x; i < 256; i += 128)
        s_lut_fp8[i] = pack2_fp8(lut[i & 0xFu], lut[(i >> 4) & 0xFu]);
    __syncthreads();

    f8v acc = f8v_zero();
    const uint8_t* xp_c = (c_l < nt) ? (x_fp8 + (size_t)(t0 + c_l) * K + h_l * 8) : nullptr;

    for (int g = gw; g < G; g += 2) {
        float wsc = f16_to_f32(sc[((size_t)rb * G + g) * 32 + sub * 16 + c_l]);
        f8v gacc = f8v_zero();
        const uint8_t* xg_c = xp_c ? (xp_c + g * 128) : nullptr;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            size_t row_off = ((((size_t)rb * G + g) * 4 + c) * 32 + (sub * 16 + c_l)) * 16;
            uint32_t u0 = *reinterpret_cast<const uint32_t*>(pay + row_off + h_l * 4);
            uint32_t u1 = *reinterpret_cast<const uint32_t*>(pay + row_off + 8 + h_l * 4);

            i2v b0;
            b0[0] = (int)((uint32_t)s_lut_fp8[u0 & 0xFFu] | ((uint32_t)s_lut_fp8[(u0 >> 8) & 0xFFu] << 16));
            b0[1] = (int)((uint32_t)s_lut_fp8[(u0 >> 16) & 0xFFu] | ((uint32_t)s_lut_fp8[(u0 >> 24) & 0xFFu] << 16));
            i2v a0 = { 0, 0 };
            if (xg_c) a0 = *reinterpret_cast<const i2v*>(xg_c + c * 32);
            gacc = wmma_fp8(a0, b0, gacc);

            i2v b1;
            b1[0] = (int)((uint32_t)s_lut_fp8[u1 & 0xFFu] | ((uint32_t)s_lut_fp8[(u1 >> 8) & 0xFFu] << 16));
            b1[1] = (int)((uint32_t)s_lut_fp8[(u1 >> 16) & 0xFFu] | ((uint32_t)s_lut_fp8[(u1 >> 24) & 0xFFu] << 16));
            i2v a1 = { 0, 0 };
            if (xg_c) a1 = *reinterpret_cast<const i2v*>(xg_c + c * 32 + 16);
            gacc = wmma_fp8(a1, b1, gacc);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h_l * 8 + j;
            if (m < nt) acc[j] = fmaf(gacc[j], wsc * x_sc[(size_t)(t0 + m) * G + g], acc[j]);
        }
    }

    __shared__ float s_part[2][2][16][16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_part[gw][sub][h_l * 8 + j][c_l] = acc[j];
    __syncthreads();

    if (gw == 0) {
        int row = rb * 32 + sub * 16 + c_l;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h_l * 8 + j;
            if (m < nt) {
                float sum = s_part[0][sub][m][c_l] + s_part[1][sub][m][c_l];
                size_t oidx = (size_t)(t0 + m) * M + row;
                if (resid) sum += bf16_to_f32(resid[oidx]);
                if (y_is_f32)
                    static_cast<float*>(out)[oidx] = sum;
                else
                    static_cast<uint16_t*>(out)[oidx] = f32_to_bf16(sum);
            }
        }
    }
}

/* ================================================================== 5. EoRA Add: y += A @ (B @ x_unrot) */
__global__ void k_n2_eora_b(
    const uint16_t* __restrict__ x_bf16, /* [T, K] */
    const uint16_t* __restrict__ B_f16,  /* [32, K] */
    float* __restrict__ u_f32,           /* [T, 32] */
    int T, int K
) {
    int r = blockIdx.x; /* 0..31 */
    int t = blockIdx.y;
    if (r >= 32 || t >= T) return;
    int tid = threadIdx.x; /* 0..127 */
    const uint16_t* xp = x_bf16 + (size_t)t * K;
    const uint16_t* bp = B_f16 + (size_t)r * K;
    float acc = 0.0f;
    for (int i = tid; i < K; i += 128)
        acc = fmaf(bf16_to_f32(xp[i]), f16_to_f32(bp[i]), acc);
    acc = wave32_sum(acc);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) u_f32[(size_t)t * 32 + r] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

__global__ void k_n2_eora_a_add(
    const float* __restrict__ u_f32,     /* [T, 32] */
    const uint16_t* __restrict__ A_f16,  /* [M, 32] */
    uint16_t* __restrict__ y_bf16,       /* [T, M] */
    int T, int M
) {
    int m = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (m >= M || t >= T) return;
    const float* up = u_f32 + (size_t)t * 32;
    const uint16_t* ap = A_f16 + (size_t)m * 32;
    float acc = bf16_to_f32(y_bf16[(size_t)t * M + m]);
    #pragma unroll
    for (int r = 0; r < 32; ++r) acc = fmaf(f16_to_f32(ap[r]), up[r], acc);
    y_bf16[(size_t)t * M + m] = f32_to_bf16(acc);
}

/* ================================================================== 6. NF5 g64 GEMM (Core K and V) */
/* Iteration 2: TN=8 multi-token weight reuse + v_dot2_f32_f16. */
template <int TN>
__global__ void k_n2_nf5_gemm_t(
    const uint16_t* __restrict__ x_f16,  /* [T, K] */
    const uint8_t* __restrict__ pay,     /* [M/32, G, 1280] */
    const uint16_t* __restrict__ sc,     /* [M/32, G, 32] */
    uint16_t* __restrict__ out_bf16,     /* [T, M] */
    int T, int M, int K
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * TN;
    if (rb * 32 >= M || t0 >= T) return;
    int nt = (T - t0 < TN) ? (T - t0) : TN;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int G = K >> 6; /* 36 for K=2304 */

    __shared__ f16x2_t s_x[4][TN][32]; /* 4 waves x TN x 64 halfs */

    float acc[TN];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) acc[tt] = 0.0f;

    for (int g = wid; g < G; g += 4) {
        for (int tt = 0; tt < nt; ++tt) {
            const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_f16 + (size_t)(t0 + tt) * K + g * 64);
            s_x[wid][tt][lane] = u32_to_f16x2(xp32[lane]);
        }

        float scale = f16_to_f32(sc[((size_t)rb * G + g) * 32 + lane]);
        const uint8_t* tile = pay + ((size_t)rb * G + g) * 1280;
        uint4 lo0 = *reinterpret_cast<const uint4*>(tile + lane * 16);
        uint4 lo1 = *reinterpret_cast<const uint4*>(tile + 512 + lane * 16);
        uint2 hi  = *reinterpret_cast<const uint2*>(tile + 1024 + lane * 8);
        const uint32_t lo[8] = { lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w };
        const uint32_t hiw[2] = { hi.x, hi.y };

        float gacc[TN];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) gacc[tt] = 0.0f;

        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t lw = lo[w];
            uint32_t hb = (hiw[w >> 2] >> ((w & 3) * 8)) & 0xFFu;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t i0 = ((lw >> (p * 8))     & 0xFu) | (((hb >> (p * 2))     & 1u) << 4);
                uint32_t i1 = ((lw >> (p * 8 + 4)) & 0xFu) | (((hb >> (p * 2 + 1)) & 1u) << 4);
                f16x2_t w2 = make_f16x2(kNF5_H[i0], kNF5_H[i1]);
                int xidx = w * 4 + p;
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    if (tt < nt) gacc[tt] = dot2_f16(w2, s_x[wid][tt][xidx], gacc[tt]);
                }
            }
        }
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            if (tt < nt) acc[tt] = fmaf(gacc[tt], scale, acc[tt]);
        }
    }

    __shared__ float s_part[4][TN][32];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) s_part[wid][tt][lane] = acc[tt];
    __syncthreads();
    if (wid == 0) {
        int row = rb * 32 + lane;
        for (int tt = 0; tt < nt; ++tt) {
            float sum = s_part[0][tt][lane] + s_part[1][tt][lane] + s_part[2][tt][lane] + s_part[3][tt][lane];
            out_bf16[(size_t)(t0 + tt) * M + row] = f32_to_bf16(sum);
        }
    }
}

/* ================================================================== 6b. NF5 g64 FP8 WMMA GEMM (T >= 2, TN = 16) */
__global__ void k_n2_nf5_gemm_wmma(
    const uint16_t* __restrict__ x_f16,  /* [T, K] */
    const uint8_t* __restrict__ pay,     /* [M/32, G, 1280] */
    const uint16_t* __restrict__ sc,     /* [M/32, G, 32] */
    uint16_t* __restrict__ out_bf16,     /* [T, M] */
    int T, int M, int K
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (rb * 32 >= M || t0 >= T) return;
    int nt = (T - t0 < 16) ? (T - t0) : 16;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int sub  = wid & 1;
    int gw   = wid >> 1;
    int c_l  = lane & 15;
    int h_l  = lane >> 4;
    int G    = K >> 6; /* 36 for K=2304 (even) */

    __shared__ uint8_t s_nf5_fp8[32];
    if (threadIdx.x < 32) {
        s_nf5_fp8[threadIdx.x] = (uint8_t)(pack2_fp8(kNF5_H[threadIdx.x], 0.0f) & 0xFFu);
    }
    __shared__ uint8_t s_xfp8[2][16][64]; /* 2 KB */
    __shared__ float   s_xsc[2][16];
    __syncthreads();

    f8v acc = f8v_zero();

    for (int g = gw; g < G; g += 2) {
        for (int i = sub; i < 16; i += 2) {
            if (i < nt) {
                const uint16_t* xp = x_f16 + (size_t)(t0 + i) * K + g * 64 + lane * 2;
                float v0 = f16_to_f32(xp[0]);
                float v1 = f16_to_f32(xp[1]);
                float amax = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
                float xsc  = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                float inv  = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                if (lane == 0) s_xsc[gw][i] = xsc;
                *reinterpret_cast<uint16_t*>(&s_xfp8[gw][i][lane * 2]) = pack2_fp8(v0 * inv, v1 * inv);
            } else {
                if (lane == 0) s_xsc[gw][i] = 0.0f;
                *reinterpret_cast<uint16_t*>(&s_xfp8[gw][i][lane * 2]) = 0u;
            }
        }
        __syncthreads();

        int row_in_rb = sub * 16 + c_l;
        float wsc = f16_to_f32(sc[((size_t)rb * G + g) * 32 + row_in_rb]);
        const uint8_t* tile = pay + ((size_t)rb * G + g) * 1280;
        uint4 lo0 = *reinterpret_cast<const uint4*>(tile + row_in_rb * 16);
        uint4 lo1 = *reinterpret_cast<const uint4*>(tile + 512 + row_in_rb * 16);
        uint2 hi  = *reinterpret_cast<const uint2*>(tile + 1024 + row_in_rb * 8);
        const uint32_t lo[8] = { lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w };
        const uint32_t hiw[2] = { hi.x, hi.y };

        f8v gacc = f8v_zero();
        /* 64 cols = 4 k=16 WMMA steps; each step uses lo[step*2 + h_l] (8 weights) + 8 bits of hi! */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int w = step * 2 + h_l;
            uint32_t lw = lo[w];
            uint32_t hb = (hiw[w >> 2] >> ((w & 3) * 8)) & 0xFFu;
            uint32_t b0 = 0, b1 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t idx0 = ((lw >> (i * 4)) & 0xFu) | (((hb >> i) & 1u) << 4);
                uint32_t idx1 = ((lw >> ((i + 4) * 4)) & 0xFu) | (((hb >> (i + 4)) & 1u) << 4);
                b0 |= ((uint32_t)s_nf5_fp8[idx0] << (i * 8));
                b1 |= ((uint32_t)s_nf5_fp8[idx1] << (i * 8));
            }
            i2v b = { (int)b0, (int)b1 };
            i2v a = *reinterpret_cast<const i2v*>(&s_xfp8[gw][c_l][step * 16 + h_l * 8]);
            gacc = wmma_fp8(a, b, gacc);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = fmaf(gacc[j], wsc * s_xsc[gw][h_l * 8 + j], acc[j]);
        __syncthreads();
    }

    __shared__ float s_part[2][2][16][16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_part[gw][sub][h_l * 8 + j][c_l] = acc[j];
    __syncthreads();
    if (gw == 0) {
        int row = rb * 32 + sub * 16 + c_l;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h_l * 8 + j;
            if (m < nt) {
                float sum = s_part[0][sub][m][c_l] + s_part[1][sub][m][c_l];
                out_bf16[(size_t)(t0 + m) * M + row] = f32_to_bf16(sum);
            }
        }
    }
}

/* ================================================================== 7. 4-tier LM Head (Full + Sub-vocab) */
__device__ __forceinline__ float softcap30(float v) {
    return 30.0f * tanhf(v * (1.0f / 30.0f));
}

__global__ void k_n2_fill_neg_inf(float* __restrict__ logits, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) logits[i] = -1e30f;
}

/* Tier 1 (NF4 g128, 32768 rows): TN=8 multi-token + 256-entry half2 LUT + fdot2 */
template <int TN>
__global__ void k_n2_lmhead_t1_t(
    const uint16_t* __restrict__ x_rot_f16, /* [T, 2304] */
    const uint8_t* __restrict__ t1_pay,
    const uint16_t* __restrict__ t1_sc,
    const uint32_t* __restrict__ fwd_perm,
    float* __restrict__ logits,             /* [T, 201024] */
    int T, int n4
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * TN;
    if (rb * 32 >= n4 || t0 >= T) return;
    int nt = (T - t0 < TN) ? (T - t0) : TN;
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    const int G = 18;

    __shared__ f16x2_t s_lut2[256];
    for (int i = threadIdx.x; i < 256; i += 128)
        s_lut2[i] = make_f16x2(kNF4_H[i & 0xFu], kNF4_H[(i >> 4) & 0xFu]);
    __shared__ f16x2_t s_x[4][TN][64];
    __syncthreads();

    float acc[TN];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) acc[tt] = 0.0f;

    for (int g = wid; g < G; g += 4) {
        for (int tt = 0; tt < nt; ++tt) {
            const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_rot_f16 + (size_t)(t0 + tt) * kH + g * 128);
            s_x[wid][tt][lane]      = u32_to_f16x2(xp32[lane]);
            s_x[wid][tt][lane + 32] = u32_to_f16x2(xp32[lane + 32]);
        }
        float scale = f16_to_f32(t1_sc[((size_t)rb * G + g) * 32 + lane]);
        float gacc[TN];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) gacc[tt] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            size_t off = ((((size_t)rb * G + g) * 4 + c) * 32 + lane) * 16;
            uint4 v = *reinterpret_cast<const uint4*>(t1_pay + off);
            const uint32_t words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t u = words[w];
                f16x2_t w0 = s_lut2[u & 0xFFu];
                f16x2_t w1 = s_lut2[(u >> 8) & 0xFFu];
                f16x2_t w2 = s_lut2[(u >> 16) & 0xFFu];
                f16x2_t w3 = s_lut2[(u >> 24) & 0xFFu];
                int base = c * 16 + w * 4;
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    if (tt < nt) {
                        gacc[tt] = dot2_f16(w0, s_x[wid][tt][base + 0], gacc[tt]);
                        gacc[tt] = dot2_f16(w1, s_x[wid][tt][base + 1], gacc[tt]);
                        gacc[tt] = dot2_f16(w2, s_x[wid][tt][base + 2], gacc[tt]);
                        gacc[tt] = dot2_f16(w3, s_x[wid][tt][base + 3], gacc[tt]);
                    }
                }
            }
        }
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt)
            if (tt < nt) acc[tt] = fmaf(gacc[tt], scale, acc[tt]);
    }

    __shared__ float s_part[4][TN][32];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) s_part[wid][tt][lane] = acc[tt];
    __syncthreads();
    if (wid == 0) {
        uint32_t orig_tok = fwd_perm[rb * 32 + lane];
        for (int tt = 0; tt < nt; ++tt) {
            float sum = s_part[0][tt][lane] + s_part[1][tt][lane] + s_part[2][tt][lane] + s_part[3][tt][lane];
            logits[(size_t)(t0 + tt) * kVPad + orig_tok] = softcap30(sum);
        }
    }
}

/* Tier 2 (NF3 g128 tiled, 65536 rows): TN=8 multi-token + fdot2 */
template <int TN>
__global__ void k_n2_lmhead_t2_t(
    const uint16_t* __restrict__ x_rot_f16,
    const uint8_t* __restrict__ t2_pay,
    const uint16_t* __restrict__ t2_sc,
    const uint32_t* __restrict__ fwd_perm,
    float* __restrict__ logits,
    int T, int n4, int n3
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * TN;
    if (rb * 32 >= n3 || t0 >= T) return;
    int nt = (T - t0 < TN) ? (T - t0) : TN;
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    const int G = 18;

    __shared__ f16x2_t s_x[4][TN][64];

    float acc[TN];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) acc[tt] = 0.0f;

    for (int g = wid; g < G; g += 4) {
        for (int tt = 0; tt < nt; ++tt) {
            const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_rot_f16 + (size_t)(t0 + tt) * kH + g * 128);
            s_x[wid][tt][lane]      = u32_to_f16x2(xp32[lane]);
            s_x[wid][tt][lane + 32] = u32_to_f16x2(xp32[lane + 32]);
        }
        float scale = f16_to_f32(t2_sc[((size_t)rb * G + g) * 32 + lane]);
        const uint8_t* tile = t2_pay + ((size_t)rb * G + g) * 1536;
        uint4 lo0 = *reinterpret_cast<const uint4*>(tile + lane * 16);
        uint4 lo1 = *reinterpret_cast<const uint4*>(tile + 512 + lane * 16);
        uint4 hi  = *reinterpret_cast<const uint4*>(tile + 1024 + lane * 16);
        const uint32_t lo[8] = { lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w };
        const uint32_t hiw[4] = { hi.x, hi.y, hi.z, hi.w };

        float gacc[TN];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) gacc[tt] = 0.0f;

        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t lw = lo[w];
            uint32_t hw = hiw[w >> 1] >> ((w & 1) * 16);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t i0 = ((lw >> (p * 4))     & 3u) | (((hw >> (p * 2))     & 1u) << 2);
                uint32_t i1 = ((lw >> (p * 4 + 2)) & 3u) | (((hw >> (p * 2 + 1)) & 1u) << 2);
                f16x2_t w2 = make_f16x2(kNF3_H[i0], kNF3_H[i1]);
                int xidx = w * 8 + p;
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    if (tt < nt) gacc[tt] = dot2_f16(w2, s_x[wid][tt][xidx], gacc[tt]);
                }
            }
        }
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt)
            if (tt < nt) acc[tt] = fmaf(gacc[tt], scale, acc[tt]);
    }

    __shared__ float s_part[4][TN][32];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) s_part[wid][tt][lane] = acc[tt];
    __syncthreads();
    if (wid == 0) {
        uint32_t orig_tok = fwd_perm[n4 + rb * 32 + lane];
        for (int tt = 0; tt < nt; ++tt) {
            float sum = s_part[0][tt][lane] + s_part[1][tt][lane] + s_part[2][tt][lane] + s_part[3][tt][lane];
            logits[(size_t)(t0 + tt) * kVPad + orig_tok] = softcap30(sum);
        }
    }
}

/* Tier 3 (hyb r=8, 101696 rows): TN=8 multi-token + fdot2 + hoisted 1/36 */
template <int TN>
__global__ void k_n2_lmhead_t3_t(
    const uint16_t* __restrict__ x_rot_f16,
    const uint8_t* __restrict__ t3_pay,
    const uint16_t* __restrict__ t3_al,
    const int8_t* __restrict__ vocab_lut,
    const uint32_t* __restrict__ fwd_perm,
    float* __restrict__ logits,
    int T, int n43, int nt_rows
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * TN;
    if (rb * 32 >= nt_rows || t0 >= T) return;
    int nt = (T - t0 < TN) ? (T - t0) : TN;
    int lane = threadIdx.x & 31;
    int ch   = threadIdx.x >> 5; /* 0..3: one wave per chunk of 144 vec4s */

    __shared__ int8_t s_lut[4096];
    const uint32_t* lp = reinterpret_cast<const uint32_t*>(vocab_lut);
    uint32_t* slp = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = threadIdx.x; i < 1024; i += 128) slp[i] = lp[i];
    /* Per-wave group buffer: 4 waves x TN tokens x 32 f16x2 (64 halfs = 16 symbols) */
    __shared__ f16x2_t s_xg[4][TN][32];
    __syncthreads();

    const uint8_t* blk = t3_pay + ((size_t)rb * 4 + ch) * 4608;
    const uint4* u4p = reinterpret_cast<const uint4*>(blk);
    uint32_t prev = u4p[8 * 32 + lane].w;

    float acc[TN];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) acc[tt] = 0.0f;

    for (int g = 0; g < 9; ++g) {
        /* Load 64 halfs (32 f16x2) for this group g and chunk ch across nt tokens */
        for (int tt = 0; tt < nt; ++tt) {
            const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(
                x_rot_f16 + (size_t)(t0 + tt) * kH + ch * 576 + g * 64);
            s_xg[ch][tt][lane] = u32_to_f16x2(xp32[lane]);
        }

        uint4 v = u4p[g * 32 + lane];
        const uint32_t ws[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t cur = ws[wi];
            uint16_t sts[4] = {
                (uint16_t)(((prev & 0xFFu) << 8) | ((cur >> 24) & 0xFFu)),
                (uint16_t)((cur >> 16) & 0xFFFFu),
                (uint16_t)((cur >>  8) & 0xFFFFu),
                (uint16_t)(cur & 0xFFFFu)
            };
            prev = cur;
            #pragma unroll
            for (int si = 0; si < 4; ++si) {
                uint16_t s = sts[si];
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

                f16x2_t w01 = make_f16x2((signs & 1u) ? (float)(-b0) : (float)b0,
                                         (signs & 2u) ? (float)(-b1) : (float)b1);
                f16x2_t w23 = make_f16x2((signs & 4u) ? (float)(-b2) : (float)b2,
                                         (signs & 8u) ? (float)(-b3) : (float)b3);
                int xidx = (wi * 4 + si) * 2;
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    if (tt < nt) {
                        acc[tt] = dot2_f16(w01, s_xg[ch][tt][xidx + 0], acc[tt]);
                        acc[tt] = dot2_f16(w23, s_xg[ch][tt][xidx + 1], acc[tt]);
                    }
                }
            }
        }
    }

    __shared__ float s_part[4][TN][32];
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) s_part[ch][tt][lane] = acc[tt];
    __syncthreads();
    if (ch == 0) {
        int row = rb * 32 + lane;
        float sc = f16_to_f32(t3_al[row]) * (1.0f / 36.0f);
        uint32_t orig_tok = fwd_perm[n43 + row];
        for (int tt = 0; tt < nt; ++tt) {
            float sum = (s_part[0][tt][lane] + s_part[1][tt][lane] + s_part[2][tt][lane] + s_part[3][tt][lane]) * sc;
            logits[(size_t)(t0 + tt) * kVPad + orig_tok] = softcap30(sum);
        }
    }
}

/* ================================================================== 7b. LM Head WMMA Kernels (T >= 2, TN = 16) */
__global__ void k_n2_lmhead_t1_wmma(
    const uint16_t* __restrict__ x_rot_f16,
    const uint8_t* __restrict__ t1_pay,
    const uint16_t* __restrict__ t1_sc,
    const uint32_t* __restrict__ fwd_perm,
    float* __restrict__ logits,
    int T, int n4
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (rb * 32 >= n4 || t0 >= T) return;
    int nt = (T - t0 < 16) ? (T - t0) : 16;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int sub  = wid & 1;
    int gw   = wid >> 1;
    int c_l  = lane & 15;
    int h_l  = lane >> 4;
    const int G = 18;

    __shared__ uint16_t s_lut_fp8[256];
    for (int i = threadIdx.x; i < 256; i += 128)
        s_lut_fp8[i] = pack2_fp8(kNF4_H[i & 0xFu], kNF4_H[(i >> 4) & 0xFu]);
    __shared__ uint8_t s_xfp8[2][16][128];
    __shared__ float   s_xsc[2][16];
    __syncthreads();

    f8v acc = f8v_zero();

    for (int g = gw; g < G; g += 2) {
        for (int i = sub; i < 16; i += 2) {
            if (i < nt) {
                const uint16_t* xp = x_rot_f16 + (size_t)(t0 + i) * kH + g * 128 + lane * 4;
                float v0 = f16_to_f32(xp[0]), v1 = f16_to_f32(xp[1]);
                float v2 = f16_to_f32(xp[2]), v3 = f16_to_f32(xp[3]);
                float amax = wave32_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                float xsc  = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                float inv  = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                if (lane == 0) s_xsc[gw][i] = xsc;
                *reinterpret_cast<uint32_t*>(&s_xfp8[gw][i][lane * 4]) = pack4_fp8(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
            } else {
                if (lane == 0) s_xsc[gw][i] = 0.0f;
                *reinterpret_cast<uint32_t*>(&s_xfp8[gw][i][lane * 4]) = 0u;
            }
        }
        __syncthreads();

        float wsc = f16_to_f32(t1_sc[((size_t)rb * G + g) * 32 + sub * 16 + c_l]);
        f8v gacc = f8v_zero();
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            size_t row_off = ((((size_t)rb * G + g) * 4 + c) * 32 + (sub * 16 + c_l)) * 16;
            uint32_t u0 = *reinterpret_cast<const uint32_t*>(t1_pay + row_off + h_l * 4);
            uint32_t u1 = *reinterpret_cast<const uint32_t*>(t1_pay + row_off + 8 + h_l * 4);

            i2v b0;
            b0[0] = (int)((uint32_t)s_lut_fp8[u0 & 0xFFu] | ((uint32_t)s_lut_fp8[(u0 >> 8) & 0xFFu] << 16));
            b0[1] = (int)((uint32_t)s_lut_fp8[(u0 >> 16) & 0xFFu] | ((uint32_t)s_lut_fp8[(u0 >> 24) & 0xFFu] << 16));
            i2v a0 = *reinterpret_cast<const i2v*>(&s_xfp8[gw][c_l][c * 32 + h_l * 8]);
            gacc = wmma_fp8(a0, b0, gacc);

            i2v b1;
            b1[0] = (int)((uint32_t)s_lut_fp8[u1 & 0xFFu] | ((uint32_t)s_lut_fp8[(u1 >> 8) & 0xFFu] << 16));
            b1[1] = (int)((uint32_t)s_lut_fp8[(u1 >> 16) & 0xFFu] | ((uint32_t)s_lut_fp8[(u1 >> 24) & 0xFFu] << 16));
            i2v a1 = *reinterpret_cast<const i2v*>(&s_xfp8[gw][c_l][c * 32 + 16 + h_l * 8]);
            gacc = wmma_fp8(a1, b1, gacc);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = fmaf(gacc[j], wsc * s_xsc[gw][h_l * 8 + j], acc[j]);
        __syncthreads();
    }

    __shared__ float s_part[2][2][16][16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_part[gw][sub][h_l * 8 + j][c_l] = acc[j];
    __syncthreads();
    if (gw == 0) {
        uint32_t orig_tok = fwd_perm[rb * 32 + sub * 16 + c_l];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h_l * 8 + j;
            if (m < nt) {
                float sum = s_part[0][sub][m][c_l] + s_part[1][sub][m][c_l];
                logits[(size_t)(t0 + m) * kVPad + orig_tok] = softcap30(sum);
            }
        }
    }
}

__global__ void k_n2_lmhead_t2_wmma(
    const uint16_t* __restrict__ x_rot_f16,
    const uint8_t* __restrict__ t2_pay,
    const uint16_t* __restrict__ t2_sc,
    const uint32_t* __restrict__ fwd_perm,
    float* __restrict__ logits,
    int T, int n4, int n3
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (rb * 32 >= n3 || t0 >= T) return;
    int nt = (T - t0 < 16) ? (T - t0) : 16;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int sub  = wid & 1;
    int gw   = wid >> 1;
    int c_l  = lane & 15;
    int h_l  = lane >> 4;
    const int G = 18;

    __shared__ uint8_t s_nf3_fp8[8];
    if (threadIdx.x < 8) s_nf3_fp8[threadIdx.x] = (uint8_t)(pack2_fp8(kNF3_H[threadIdx.x], 0.0f) & 0xFFu);
    __shared__ uint8_t s_xfp8[2][16][128];
    __shared__ float   s_xsc[2][16];
    __syncthreads();

    f8v acc = f8v_zero();

    for (int g = gw; g < G; g += 2) {
        for (int i = sub; i < 16; i += 2) {
            if (i < nt) {
                const uint16_t* xp = x_rot_f16 + (size_t)(t0 + i) * kH + g * 128 + lane * 4;
                float v0 = f16_to_f32(xp[0]), v1 = f16_to_f32(xp[1]);
                float v2 = f16_to_f32(xp[2]), v3 = f16_to_f32(xp[3]);
                float amax = wave32_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                float xsc  = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                float inv  = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                if (lane == 0) s_xsc[gw][i] = xsc;
                *reinterpret_cast<uint32_t*>(&s_xfp8[gw][i][lane * 4]) = pack4_fp8(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
            } else {
                if (lane == 0) s_xsc[gw][i] = 0.0f;
                *reinterpret_cast<uint32_t*>(&s_xfp8[gw][i][lane * 4]) = 0u;
            }
        }
        __syncthreads();

        int row_in_rb = sub * 16 + c_l;
        float wsc = f16_to_f32(t2_sc[((size_t)rb * G + g) * 32 + row_in_rb]);
        const uint8_t* tile = t2_pay + ((size_t)rb * G + g) * 1536;
        uint4 lo0 = *reinterpret_cast<const uint4*>(tile + row_in_rb * 16);
        uint4 lo1 = *reinterpret_cast<const uint4*>(tile + 512 + row_in_rb * 16);
        uint4 hi  = *reinterpret_cast<const uint4*>(tile + 1024 + row_in_rb * 16);
        const uint32_t lo[8]  = { lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w };
        const uint32_t hiw[4] = { hi.x, hi.y, hi.z, hi.w };

        f8v gacc = f8v_zero();
        /* 128 cols = 8 k=16 WMMA steps; each lo[w] has 16 weights = 1 k=16 step! */
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t lw = lo[w] >> (h_l * 16); /* 8 weights (16 bits) */
            uint32_t hw = (hiw[w >> 1] >> ((w & 1) * 16 + h_l * 8)) & 0xFFu;
            uint32_t b0 = 0, b1 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t i0 = ((lw >> (i * 2)) & 3u) | (((hw >> i) & 1u) << 2);
                uint32_t i1 = ((lw >> ((i + 4) * 2)) & 3u) | (((hw >> (i + 4)) & 1u) << 2);
                b0 |= ((uint32_t)s_nf3_fp8[i0] << (i * 8));
                b1 |= ((uint32_t)s_nf3_fp8[i1] << (i * 8));
            }
            i2v b = { (int)b0, (int)b1 };
            i2v a = *reinterpret_cast<const i2v*>(&s_xfp8[gw][c_l][w * 16 + h_l * 8]);
            gacc = wmma_fp8(a, b, gacc);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = fmaf(gacc[j], wsc * s_xsc[gw][h_l * 8 + j], acc[j]);
        __syncthreads();
    }

    __shared__ float s_part[2][2][16][16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_part[gw][sub][h_l * 8 + j][c_l] = acc[j];
    __syncthreads();
    if (gw == 0) {
        uint32_t orig_tok = fwd_perm[n4 + rb * 32 + sub * 16 + c_l];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h_l * 8 + j;
            if (m < nt) {
                float sum = s_part[0][sub][m][c_l] + s_part[1][sub][m][c_l];
                logits[(size_t)(t0 + m) * kVPad + orig_tok] = softcap30(sum);
            }
        }
    }
}

__device__ __forceinline__ uint32_t lm_hyb_pack4_i8(uint16_t s, const int8_t* __restrict__ s_lut) {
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
    return ((uint32_t)(uint8_t)w0) | ((uint32_t)(uint8_t)w1 << 8) |
           ((uint32_t)(uint8_t)w2 << 16) | ((uint32_t)(uint8_t)w3 << 24);
}

/* Tier 3 (hyb r=8, 101696 rows): INT8 WMMA (TN=16, exact int8 codebook!) */
__global__ void k_n2_lmhead_t3_wmma(
    const uint16_t* __restrict__ x_rot_f16,
    const uint8_t* __restrict__ t3_pay,
    const uint16_t* __restrict__ t3_al,
    const int8_t* __restrict__ vocab_lut,
    const uint32_t* __restrict__ fwd_perm,
    float* __restrict__ logits,
    int T, int n43, int nt_rows
) {
    int rb = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (rb * 32 >= nt_rows || t0 >= T) return;
    int nt = (T - t0 < 16) ? (T - t0) : 16;

    int lane = threadIdx.x & 31;
    int ch   = threadIdx.x >> 5; /* 0..3 */
    int c_l  = lane & 15;
    int h_l  = lane >> 4;

    __shared__ int8_t   s_lut[4096];
    __shared__ int8_t   s_xi8[4][16][64];
    __shared__ float    s_xsc[4][16];
    __shared__ uint32_t s_w[4][32][4];
    __shared__ float    s_part[4][16][16];

    const uint32_t* lp = reinterpret_cast<const uint32_t*>(vocab_lut);
    uint32_t* slp = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = threadIdx.x; i < 1024; i += 128) slp[i] = lp[i];
    __syncthreads();

    const uint8_t* blk = t3_pay + ((size_t)rb * 4 + ch) * 4608;
    const uint4* u4p = reinterpret_cast<const uint4*>(blk);
    uint32_t prev = u4p[8 * 32 + lane].w;

    f8v acc0 = f8v_zero();
    f8v acc1 = f8v_zero();

    for (int g = 0; g < 9; ++g) {
        for (int i = 0; i < nt; ++i) {
            const uint16_t* xp = x_rot_f16 + (size_t)(t0 + i) * kH + ch * 576 + g * 64 + lane * 2;
            float x0 = f16_to_f32(xp[0]), x1 = f16_to_f32(xp[1]);
            float amax = wave32_max(fmaxf(fabsf(x0), fabsf(x1)));
            float xsc  = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float inv  = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) s_xsc[ch][i] = xsc;
            s_xi8[ch][i][lane * 2 + 0] = (int8_t)__float2int_rn(fminf(fmaxf(x0 * inv, -127.0f), 127.0f));
            s_xi8[ch][i][lane * 2 + 1] = (int8_t)__float2int_rn(fminf(fmaxf(x1 * inv, -127.0f), 127.0f));
        }
        for (int i = nt; i < 16; ++i) {
            if (lane == 0) s_xsc[ch][i] = 0.0f;
            s_xi8[ch][i][lane * 2 + 0] = 0;
            s_xi8[ch][i][lane * 2 + 1] = 0;
        }

        uint4 v = u4p[g * 32 + lane];
        const uint32_t ws[4] = { v.x, v.y, v.z, v.w };
        i8v gacc0 = i8v_zero();
        i8v gacc1 = i8v_zero();

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t cur = ws[wi];
            uint16_t st0 = (uint16_t)(((prev & 0xFFu) << 8) | ((cur >> 24) & 0xFFu));
            uint16_t st1 = (uint16_t)((cur >> 16) & 0xFFFFu);
            uint16_t st2 = (uint16_t)((cur >>  8) & 0xFFFFu);
            uint16_t st3 = (uint16_t)(cur & 0xFFFFu);
            prev = cur;

            s_w[ch][lane][0] = lm_hyb_pack4_i8(st0, s_lut);
            s_w[ch][lane][1] = lm_hyb_pack4_i8(st1, s_lut);
            s_w[ch][lane][2] = lm_hyb_pack4_i8(st2, s_lut);
            s_w[ch][lane][3] = lm_hyb_pack4_i8(st3, s_lut);

            i2v a  = *reinterpret_cast<const i2v*>(&s_xi8[ch][c_l][wi * 16 + h_l * 8]);
            i2v b0 = *reinterpret_cast<const i2v*>(&s_w[ch][c_l][h_l * 2]);
            i2v b1 = *reinterpret_cast<const i2v*>(&s_w[ch][16 + c_l][h_l * 2]);
            gacc0 = wmma_i8(a, b0, gacc0);
            gacc1 = wmma_i8(a, b1, gacc1);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xsc = s_xsc[ch][h_l * 8 + j];
            acc0[j] = fmaf((float)gacc0[j], xsc, acc0[j]);
            acc1[j] = fmaf((float)gacc1[j], xsc, acc1[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) s_part[ch][h_l * 8 + j][c_l] = acc0[j];
    __syncthreads();
    if (ch == 0) {
        int row = rb * 32 + c_l;
        float sc = f16_to_f32(t3_al[row]) * (1.0f / 36.0f);
        uint32_t orig_tok = fwd_perm[n43 + row];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h_l * 8 + j;
            if (m < nt) {
                float sum = (s_part[0][m][c_l] + s_part[1][m][c_l] + s_part[2][m][c_l] + s_part[3][m][c_l]) * sc;
                logits[(size_t)(t0 + m) * kVPad + orig_tok] = softcap30(sum);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) s_part[ch][h_l * 8 + j][c_l] = acc1[j];
    __syncthreads();
    if (ch == 0) {
        int row = rb * 32 + 16 + c_l;
        float sc = f16_to_f32(t3_al[row]) * (1.0f / 36.0f);
        uint32_t orig_tok = fwd_perm[n43 + row];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = h_l * 8 + j;
            if (m < nt) {
                float sum = (s_part[0][m][c_l] + s_part[1][m][c_l] + s_part[2][m][c_l] + s_part[3][m][c_l]) * sc;
                logits[(size_t)(t0 + m) * kVPad + orig_tok] = softcap30(sum);
            }
        }
    }
}

/* Tier 0 (unrotated FP16, 58 control rows) */
__global__ void k_n2_lmhead_t0(
    const uint16_t* __restrict__ x_norm_bf16, /* [T, 2304] unrotated */
    const uint16_t* __restrict__ t0_w_f16,    /* [58, 2304] */
    const uint32_t* __restrict__ fwd_perm,
    float* __restrict__ logits,
    int T, int n43t, int n0
) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= n0 || t >= T) return;
    int tid = threadIdx.x; /* 0..127 */
    const uint16_t* xp = x_norm_bf16 + (size_t)t * kH;
    const uint16_t* wp = t0_w_f16 + (size_t)r * kH;
    float acc = 0.0f;
    for (int i = tid; i < kH; i += 128)
        acc = fmaf(bf16_to_f32(xp[i]), f16_to_f32(wp[i]), acc);
    acc = wave32_sum(acc);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        uint32_t orig_tok = fwd_perm[n43t + r];
        logits[(size_t)t * kVPad + orig_tok] = softcap30(sum);
    }
}

__global__ void k_n2_invert_perm(const uint32_t* __restrict__ inv_perm, uint32_t* __restrict__ fwd_perm, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) fwd_perm[inv_perm[i]] = (uint32_t)i;
}

} // namespace

/* ================================================================== C ABI Entrypoints */

extern "C" {

int n2_embed(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_embed<<<dim3(T), dim3(256), 0, st>>>(
        static_cast<const int32_t*>(a->t[0].data),
        static_cast<const uint8_t*>(a->t[1].data),
        static_cast<const uint32_t*>(a->t[2].data),
        static_cast<const float*>(a->t[3].data),
        static_cast<const uint8_t*>(a->t[4].data),
        static_cast<const uint16_t*>(a->t[5].data),
        static_cast<const uint8_t*>(a->t[6].data),
        static_cast<const uint16_t*>(a->t[7].data),
        static_cast<const uint8_t*>(a->t[8].data),
        static_cast<const uint16_t*>(a->t[9].data),
        static_cast<const int8_t*>(a->t[10].data),
        static_cast<const float*>(a->t[11].data),
        static_cast<const float*>(a->t[12].data),
        static_cast<const float*>(a->t[13].data),
        static_cast<uint16_t*>(a->t[14].data),
        T);
    return RAD_OK;
}

int n2_rmsnorm_r51(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_rmsnorm_r51_2304<<<dim3(T), dim3(256), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const float*>(a->t[1].data),
        static_cast<const float*>(a->t[2].data),
        static_cast<const float*>(a->t[3].data),
        static_cast<uint16_t*>(a->t[4].data),
        static_cast<uint16_t*>(a->t[5].data),
        T);
    return RAD_OK;
}

int n2_gate_r51_o(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_gate_r51_o<<<dim3(T), dim3(256), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[1].data),
        static_cast<const float*>(a->t[2].data),
        static_cast<const float*>(a->t[3].data),
        static_cast<uint16_t*>(a->t[4].data),
        static_cast<uint16_t*>(a->t[5].data),
        T);
    return RAD_OK;
}

int n2_nf4_gemm(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    int K = (int)a->t[0].shape[1];
    int M = (int)a->t[6].shape[1];
    if (T <= 0) return RAD_OK;
    int x_is_bf16 = (a->t[0].dtype == RAD_BF16) ? 1 : 0;
    int y_is_f32  = (a->t[6].dtype == RAD_F32) ? 1 : 0;
    int use_e3    = x_is_bf16;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    if (T == 1) {
        k_n2_nf4_gemm_t<1><<<dim3(M / 32, 1), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const uint8_t*>(a->t[1].data),
            static_cast<const uint16_t*>(a->t[2].data),
            static_cast<const uint16_t*>(a->t[3].data),
            a->t[6].data, T, M, K, x_is_bf16, use_e3, y_is_f32);
    } else if ((K & 255) == 0) {
        uint8_t* d_xfp8 = nullptr;
        float*   d_xsc  = nullptr;
        (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_xfp8), HIP_SYMBOL(g_core_xfp8));
        (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_xsc),  HIP_SYMBOL(g_core_xsc));
        int max_ct = kCoreFp8Cap / K;
        if (max_ct < 16) max_ct = 16;
        int G = K >> 7;
        const uint16_t* resid_base = static_cast<const uint16_t*>(a->t[3].data);
        for (int t0 = 0; t0 < T; t0 += max_ct) {
            int ct = (T - t0 < max_ct) ? (T - t0) : max_ct;
            int n_grps = ct * G;
            k_n2_quant_to_fp8_g128<<<(n_grps + 3) / 4, 128, 0, st>>>(
                static_cast<const uint16_t*>(a->t[0].data) + (size_t)t0 * K,
                d_xfp8, d_xsc, ct, K, x_is_bf16);
            void* out_p = y_is_f32
                ? static_cast<void*>(static_cast<float*>(a->t[6].data) + (size_t)t0 * M)
                : static_cast<void*>(static_cast<uint16_t*>(a->t[6].data) + (size_t)t0 * M);
            const uint16_t* res_p = resid_base ? (resid_base + (size_t)t0 * M) : nullptr;
            k_n2_nf4_gemm_wmma<<<dim3(M / 32, (ct + 15) / 16), dim3(128), 0, st>>>(
                d_xfp8, d_xsc,
                static_cast<const uint8_t*>(a->t[1].data),
                static_cast<const uint16_t*>(a->t[2].data),
                res_p, out_p, ct, M, K, use_e3, y_is_f32);
        }
    } else {
        k_n2_nf4_gemm_t<8><<<dim3(M / 32, (T + 7) / 8), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const uint8_t*>(a->t[1].data),
            static_cast<const uint16_t*>(a->t[2].data),
            static_cast<const uint16_t*>(a->t[3].data),
            a->t[6].data, T, M, K, x_is_bf16, use_e3, y_is_f32);
    }
    if (a->t[4].data && a->t[5].data && a->t[7].data && a->t[8].data && !y_is_f32) {
        k_n2_eora_b<<<dim3(32, T), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[7].data),
            static_cast<const uint16_t*>(a->t[5].data),
            static_cast<float*>(a->t[8].data), T, K);
        k_n2_eora_a_add<<<dim3((M + 255) / 256, T), dim3(256), 0, st>>>(
            static_cast<const float*>(a->t[8].data),
            static_cast<const uint16_t*>(a->t[4].data),
            static_cast<uint16_t*>(a->t[6].data), T, M);
    }
    return RAD_OK;
}

int n2_nf5_gemm(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    int K = (int)a->t[0].shape[1];
    int M = (int)a->t[3].shape[1];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    if (T == 1) {
        k_n2_nf5_gemm_t<1><<<dim3(M / 32, 1), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const uint8_t*>(a->t[1].data),
            static_cast<const uint16_t*>(a->t[2].data),
            static_cast<uint16_t*>(a->t[3].data), T, M, K);
    } else if ((K & 127) == 0) {
        k_n2_nf5_gemm_wmma<<<dim3(M / 32, (T + 15) / 16), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const uint8_t*>(a->t[1].data),
            static_cast<const uint16_t*>(a->t[2].data),
            static_cast<uint16_t*>(a->t[3].data), T, M, K);
    } else {
        k_n2_nf5_gemm_t<8><<<dim3(M / 32, (T + 7) / 8), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const uint8_t*>(a->t[1].data),
            static_cast<const uint16_t*>(a->t[2].data),
            static_cast<uint16_t*>(a->t[3].data), T, M, K);
    }
    return RAD_OK;
}

int n2_lmhead(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    const int n4 = 32768, n3 = 65536, nt = 101696, n0 = 58;
    uint32_t* fwd_perm = static_cast<uint32_t*>(a->t[11].data);
    float* logits = static_cast<float*>(a->t[12].data);

    k_n2_invert_perm<<<(kVReal + 255) / 256, 256, 0, st>>>(
        static_cast<const uint32_t*>(a->t[10].data), fwd_perm, kVReal);

    int64_t tot_log = (int64_t)T * kVPad;
    k_n2_fill_neg_inf<<<(tot_log + 255) / 256, 256, 0, st>>>(logits, tot_log);

    if (T == 1) {
        k_n2_lmhead_t1_t<1><<<dim3(n4 / 32, 1), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[1].data),
            static_cast<const uint8_t*>(a->t[2].data),
            static_cast<const uint16_t*>(a->t[3].data),
            fwd_perm, logits, T, n4);
        if (a->t[4].data) {
            k_n2_lmhead_t2_t<1><<<dim3(n3 / 32, 1), dim3(128), 0, st>>>(
                static_cast<const uint16_t*>(a->t[1].data),
                static_cast<const uint8_t*>(a->t[4].data),
                static_cast<const uint16_t*>(a->t[5].data),
                fwd_perm, logits, T, n4, n3);
            k_n2_lmhead_t3_t<1><<<dim3(nt / 32, 1), dim3(128), 0, st>>>(
                static_cast<const uint16_t*>(a->t[1].data),
                static_cast<const uint8_t*>(a->t[6].data),
                static_cast<const uint16_t*>(a->t[7].data),
                static_cast<const int8_t*>(a->t[9].data),
                fwd_perm, logits, T, n4 + n3, nt);
        }
    } else {
        int gy = (T + 15) / 16;
        k_n2_lmhead_t1_wmma<<<dim3(n4 / 32, gy), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[1].data),
            static_cast<const uint8_t*>(a->t[2].data),
            static_cast<const uint16_t*>(a->t[3].data),
            fwd_perm, logits, T, n4);
        if (a->t[4].data) {
            k_n2_lmhead_t2_wmma<<<dim3(n3 / 32, gy), dim3(128), 0, st>>>(
                static_cast<const uint16_t*>(a->t[1].data),
                static_cast<const uint8_t*>(a->t[4].data),
                static_cast<const uint16_t*>(a->t[5].data),
                fwd_perm, logits, T, n4, n3);
            k_n2_lmhead_t3_wmma<<<dim3(nt / 32, gy), dim3(128), 0, st>>>(
                static_cast<const uint16_t*>(a->t[1].data),
                static_cast<const uint8_t*>(a->t[6].data),
                static_cast<const uint16_t*>(a->t[7].data),
                static_cast<const int8_t*>(a->t[9].data),
                fwd_perm, logits, T, n4 + n3, nt);
        }
    }

    k_n2_lmhead_t0<<<dim3(n0, T), dim3(128), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[8].data),
        fwd_perm, logits, T, n4 + n3 + nt, n0);
    return RAD_OK;
}

__global__ void k_n2_copy_plane(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t src_off, int64_t dst_off, int64_t src_stride, int64_t dst_stride,
    int T, int cols
) {
    int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    int64_t tot = (int64_t)T * cols;
    if (idx >= tot) return;
    int t = (int)(idx / cols);
    int c = (int)(idx - (int64_t)t * cols);
    dst[dst_off + (int64_t)t * dst_stride + c] = src[src_off + (int64_t)t * src_stride + c];
}

int n2_copy_plane(const RadArgs* a, RadStream s) {
    int T = (int)n2_param_i(a, "M", 0);
    if (T <= 0) T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    int64_t src_off    = n2_param_i(a, "src_off", 0);
    int64_t dst_off    = n2_param_i(a, "dst_off", 0);
    int64_t src_stride = n2_param_i(a, "src_stride", kH);
    int64_t dst_stride = n2_param_i(a, "dst_stride", kH);
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    int64_t tot = (int64_t)T * kH;
    k_n2_copy_plane<<<(tot + 255) / 256, 256, 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<uint16_t*>(a->t[1].data),
        src_off, dst_off, src_stride, dst_stride, T, kH);
    return RAD_OK;
}

/* ================================================================== 8. Combined N2LORA01 Adapter */
struct N2LoraEntry {
    uint32_t layer, proj, rank, M, K, pad;
    uint64_t off_A, off_B;
};

struct N2LoraSlot {
    const uint16_t* d_A; /* [rank, K] fp16 */
    const uint16_t* d_B; /* [M, rank] fp16 */
    int rank, M, K, is_lmhead;
};

struct N2LoraBank {
    uint8_t* d_blob = nullptr;
    size_t   bytes  = 0;
    std::vector<N2LoraEntry> entries;
};

static std::mutex g_lora_mu;
static std::unordered_map<std::string, N2LoraBank> g_lora_banks;

static constexpr int kLoraChunkT = 512;
static constexpr int kLoraMaxR   = 128;
__device__ float g_lora_u[kLoraChunkT * kLoraMaxR]; /* 256 KB */

__global__ void k_n2_lora_a(
    const uint16_t* __restrict__ x_bf16, /* [ct, K] */
    const uint16_t* __restrict__ A_f16,  /* [R, K] */
    float* __restrict__ u_f32,           /* [ct, R] */
    int ct, int R, int K
) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    if (r >= R || t >= ct) return;
    int tid = threadIdx.x; /* 0..127 */
    const uint16_t* xp = x_bf16 + (size_t)t * K;
    const uint16_t* ap = A_f16  + (size_t)r * K;
    float acc = 0.0f;
    for (int i = tid; i < K; i += 128)
        acc = fmaf(bf16_to_f32(xp[i]), f16_to_f32(ap[i]), acc);
    acc = wave32_sum(acc);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) u_f32[(size_t)t * R + r] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

__global__ void k_n2_lora_b_add_bf16(
    const float* __restrict__ u_f32,     /* [ct, R] */
    const uint16_t* __restrict__ B_f16,  /* [M, R] */
    uint16_t* __restrict__ y_bf16,       /* [ct, M] */
    int ct, int M, int R
) {
    int m = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (m >= M || t >= ct) return;
    const float* up = u_f32 + (size_t)t * R;
    const uint16_t* bp = B_f16 + (size_t)m * R;
    float delta = 0.0f;
    for (int r = 0; r < R; ++r) delta = fmaf(f16_to_f32(bp[r]), up[r], delta);
    size_t idx = (size_t)t * M + m;
    y_bf16[idx] = f32_to_bf16(bf16_to_f32(y_bf16[idx]) + delta);
}

__global__ void k_n2_lora_b_add_logits(
    const float* __restrict__ u_f32,     /* [ct, R] */
    const uint16_t* __restrict__ B_f16,  /* [M, R] */
    float* __restrict__ logits,          /* [ct, M] softcapped by 30 */
    int ct, int M, int R
) {
    int m = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (m >= M || t >= ct) return;
    size_t idx = (size_t)t * M + m;
    float y0 = logits[idx];
    if (y0 <= -1e20f) return;
    const float* up = u_f32 + (size_t)t * R;
    const uint16_t* bp = B_f16 + (size_t)m * R;
    float delta = 0.0f;
    for (int r = 0; r < R; ++r) delta = fmaf(f16_to_f32(bp[r]), up[r], delta);
    float raw = 30.0f * atanhf(fminf(fmaxf(y0 * (1.0f / 30.0f), -0.999999f), 0.999999f));
    logits[idx] = softcap30(raw + delta);
}

static const char* n2_p_gets(const RadParam* p, int n_p, const char* key) {
    return rad_param_gets(p, n_p, key, "");
}

static int64_t n2_p_geti(const RadParam* p, int n_p, const char* key, int64_t def) {
    return (int64_t)rad_param_geti(p, n_p, key, (long long)def);
}

int n2_lora_init(const RadParam* p, int n_p, int, int, void** out_instance) {
    const char* path = n2_p_gets(p, n_p, "path");
    int layer = (int)n2_p_geti(p, n_p, "layer", 0);
    int proj  = (int)n2_p_geti(p, n_p, "proj", 0);
    if (!path || !*path) { *out_instance = nullptr; return RAD_OK; }

    std::lock_guard<std::mutex> lk(g_lora_mu);
    auto it = g_lora_banks.find(path);
    if (it == g_lora_banks.end()) {
        FILE* f = std::fopen(path, "rb");
        if (!f) {
            std::fprintf(stderr, "radiance: neutrino2: cannot open lora file %s\n", path);
            return RAD_E_IO;
        }
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> buf((size_t)sz);
        if (std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
            std::fclose(f);
            return RAD_E_IO;
        }
        std::fclose(f);
        if (sz < 16 || std::memcmp(buf.data(), "N2LORA01", 8) != 0) {
            std::fprintf(stderr, "radiance: neutrino2: invalid N2LORA01 magic in %s\n", path);
            return RAD_E_FORMAT;
        }
        uint32_t n_ent = 0;
        std::memcpy(&n_ent, buf.data() + 8, 4);
        N2LoraBank bank;
        bank.bytes = (size_t)sz;
        bank.entries.resize(n_ent);
        std::memcpy(bank.entries.data(), buf.data() + 16, n_ent * sizeof(N2LoraEntry));
        if (hipMalloc(&bank.d_blob, bank.bytes) != hipSuccess ||
            hipMemcpy(bank.d_blob, buf.data(), bank.bytes, hipMemcpyHostToDevice) != hipSuccess) {
            if (bank.d_blob) (void)hipFree(bank.d_blob);
            return RAD_E_NOMEM;
        }
        it = g_lora_banks.emplace(path, std::move(bank)).first;
    }

    const N2LoraBank& bank = it->second;
    for (const auto& e : bank.entries) {
        if ((int)e.layer == layer && (int)e.proj == proj) {
            auto* slot = new N2LoraSlot{
                reinterpret_cast<const uint16_t*>(bank.d_blob + e.off_A),
                reinterpret_cast<const uint16_t*>(bank.d_blob + e.off_B),
                (int)e.rank, (int)e.M, (int)e.K, (proj == 5) ? 1 : 0
            };
            *out_instance = slot;
            return RAD_OK;
        }
    }
    *out_instance = nullptr;
    return RAD_OK;
}

void n2_lora_fini(void* instance) {
    delete static_cast<N2LoraSlot*>(instance);
}

int n2_lora_add(const RadArgs* a, RadStream s) {
    const auto* slot = static_cast<const N2LoraSlot*>(a->instance);
    if (!slot || slot->rank <= 0) return RAD_OK;
    int T = (int)a->t[0].shape[0];
    if (T <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    float* d_u = nullptr;
    (void)hipGetSymbolAddress(reinterpret_cast<void**>(&d_u), HIP_SYMBOL(g_lora_u));

    for (int t0 = 0; t0 < T; t0 += kLoraChunkT) {
        int ct = (T - t0 < kLoraChunkT) ? (T - t0) : kLoraChunkT;
        k_n2_lora_a<<<dim3(slot->rank, ct), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data) + (size_t)t0 * slot->K,
            slot->d_A, d_u, ct, slot->rank, slot->K);
        if (slot->is_lmhead) {
            k_n2_lora_b_add_logits<<<dim3((slot->M + 255) / 256, ct), dim3(256), 0, st>>>(
                d_u, slot->d_B,
                static_cast<float*>(a->t[1].data) + (size_t)t0 * slot->M,
                ct, slot->M, slot->rank);
        } else {
            k_n2_lora_b_add_bf16<<<dim3((slot->M + 255) / 256, ct), dim3(256), 0, st>>>(
                d_u, slot->d_B,
                static_cast<uint16_t*>(a->t[1].data) + (size_t)t0 * slot->M,
                ct, slot->M, slot->rank);
        }
    }
    return RAD_OK;
}

} // extern "C"
