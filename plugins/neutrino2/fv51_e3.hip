#include <rad_abi.h>
#include "fv51_common.h"

using namespace n2;

namespace {

static constexpr int kE3Win[3] = { 1024, 8192, 1024 };
static constexpr int kE3MaxSelf = 16;

/* ================================================================== 1. Per-channel Tap Fusion */
/* Reads b_taps[src_ids[i], 0..3, 2304] (or row i directly if src_ids == null),
 * normalizes each tap with tap_norm.{0..3}, combines with fuse_ch_weight[slot, 0..3, d],
 * normalizes with out_norm_w -> out_bf16 [T, 2304]. Grid: (T), Block: (256). */
__global__ void k_n2_e3_fuse_tap(
    const uint16_t* __restrict__ taps_bf16, /* [max_tok, 4, 2304] */
    const int32_t* __restrict__ src_ids,    /* optional [T] */
    const float* __restrict__ tn0,
    const float* __restrict__ tn1,
    const float* __restrict__ tn2,
    const float* __restrict__ tn3,
    const float* __restrict__ fuse_ch_w,    /* [4, 4, 2304] */
    const float* __restrict__ out_norm_w,   /* [2304] */
    uint16_t* __restrict__ out_bf16,        /* [T, 2304] */
    int T, int slot
) {
    int i = blockIdx.x;
    if (i >= T) return;
    int tid = threadIdx.x;
    int src_row = src_ids ? src_ids[i] : i;

    __shared__ float s_acc[kH];
    __shared__ float s_red[8];
    for (int d = tid; d < kH; d += 256) s_acc[d] = 0.0f;
    __syncthreads();

    const float* tns[4] = { tn0, tn1, tn2, tn3 };
    for (int ti = 0; ti < 4; ++ti) {
        const uint16_t* tp = taps_bf16 + ((size_t)src_row * 4 + ti) * kH;
        float ss = 0.0f;
        for (int d = tid; d < kH; d += 256) {
            float v = bf16_to_f32(tp[d]);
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

        const float* fc = fuse_ch_w + ((size_t)slot * 4 + ti) * kH;
        const float* tnw = tns[ti];
        for (int d = tid; d < kH; d += 256) {
            float v = bf16_to_f32(tp[d]) * inv_rms * tnw[d];
            s_acc[d] = fmaf(fc[d], v, s_acc[d]);
        }
        __syncthreads();
    }

    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) ss += s_acc[d] * s_acc[d];
    ss = wave32_sum(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    float tot = (tid < 8) ? s_red[tid] : 0.0f;
    tot = wave32_sum(tot);
    if (tid == 0) s_red[0] = rsqrtf(tot / (float)kH + 1e-6f);
    __syncthreads();
    float inv_rms = s_red[0];

    uint16_t* dst = out_bf16 + (size_t)i * kH;
    for (int d = tid; d < kH; d += 256)
        dst[d] = f32_to_bf16(s_acc[d] * inv_rms * out_norm_w[d]);
}

/* ================================================================== 2. Context KV Store (k_norm_ctx + NeoX RoPE) */
/* Grid: (8 heads, T), Block: (64) — each thread handles pair (j, j+64) of head_dim=128! */
__global__ void k_n2_e3_ctx_kv_store(
    const uint16_t* __restrict__ k_raw,     /* [T, 1024] bf16 */
    const uint16_t* __restrict__ v_raw,     /* [T, 1024] bf16 */
    const float* __restrict__ k_norm_w,     /* [128] f32 */
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_idx,
    uint16_t* __restrict__ ctx_k,           /* [S, win, 8, 128] f16 */
    uint16_t* __restrict__ ctx_v,           /* [S, win, 8, 128] f16 */
    int win, int n_seq, int T
) {
    int h   = blockIdx.x; /* 0..7 */
    int tok = blockIdx.y; /* 0..T-1 */
    if (h >= 8 || tok >= T) return;
    int j = threadIdx.x; /* 0..63 */

    int seq = 0;
    while (seq + 1 < n_seq && tok >= cu_seqlens[seq + 1]) ++seq;
    int s = state_idx[seq];
    int pos = positions[tok];
    int slot = pos % win;

    const uint16_t* kp = k_raw + (size_t)tok * 1024 + h * 128;
    const uint16_t* vp = v_raw + (size_t)tok * 1024 + h * 128;
    float k0 = bf16_to_f32(kp[j]);
    float k1 = bf16_to_f32(kp[j + 64]);

    /* Head RMSNorm over 128 dims */
    float ss = k0 * k0 + k1 * k1;
    __shared__ float s_red[2];
    ss = wave32_sum(ss);
    if ((j & 31) == 0) s_red[j >> 5] = ss;
    __syncthreads();
    float inv_rms = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 128.0f) + 1e-6f);
    k0 *= inv_rms * k_norm_w[j];
    k1 *= inv_rms * k_norm_w[j + 64];

    /* NeoX RoPE with theta = 1e6 */
    float freq = powf(1000000.0f, -((float)(2 * j) / 128.0f));
    float ang  = (float)pos * freq;
    float cs = cosf(ang), sn = sinf(ang);
    float rk0 = k0 * cs - k1 * sn;
    float rk1 = k1 * cs + k0 * sn;

    size_t off = (((size_t)s * win + slot) * 8 + h) * 128;
    ctx_k[off + j]      = f32_to_f16(rk0);
    ctx_k[off + j + 64] = f32_to_f16(rk1);
    ctx_v[off + j]      = f32_to_f16(bf16_to_f32(vp[j]));
    ctx_v[off + j + 64] = f32_to_f16(bf16_to_f32(vp[j + 64]));
}

/* ================================================================== 3. Step-0 / Step-k Input Builder */
/* Step 0 (is_step0=1): h_cur = emb + step_bias + gate_tgt * c_in (c_in already normed by input_dflare_norm)
 * Step k (is_step0=0): h_cur = emb + step_bias + gate_rec * RMSNorm(h_prev, rec_norm)
 * Grid: (S), Block: (256). */
__global__ void k_n2_e3_step_in(
    const uint16_t* __restrict__ emb_bf16,  /* [S, 2304] */
    const uint16_t* __restrict__ aux_bf16,  /* [S, 2304]: c_in (step0) or h_prev (stepk) */
    const float* __restrict__ step_bias,    /* [2304] */
    const float* __restrict__ gate_w,       /* [2304]: gate_tgt or gate_rec */
    const float* __restrict__ rec_norm_w,   /* optional [2304] (null if step0) */
    uint16_t* __restrict__ h_out_bf16,      /* [S, 2304] */
    int S
) {
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x;
    __shared__ float s_red[8];

    const uint16_t* ep = emb_bf16 + (size_t)s * kH;
    const uint16_t* ap = aux_bf16 + (size_t)s * kH;
    float inv_rms = 1.0f;
    if (rec_norm_w) {
        float ss = 0.0f;
        for (int d = tid; d < kH; d += 256) {
            float v = bf16_to_f32(ap[d]);
            ss += v * v;
        }
        ss = wave32_sum(ss);
        if ((tid & 31) == 0) s_red[tid >> 5] = ss;
        __syncthreads();
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        tot = wave32_sum(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / (float)kH + 1e-6f);
        __syncthreads();
        inv_rms = s_red[0];
    }

    uint16_t* dst = h_out_bf16 + (size_t)s * kH;
    for (int d = tid; d < kH; d += 256) {
        float a = bf16_to_f32(ap[d]);
        if (rec_norm_w) a *= inv_rms * rec_norm_w[d];
        float y = bf16_to_f32(ep[d]) + step_bias[d] + gate_w[d] * a;
        dst[d] = f32_to_bf16(y);
    }
}

/* ================================================================== 4. Plain RMSNorm (BF16 -> BF16, F32 weight) */
__global__ void k_n2_e3_rmsnorm(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ w_f32,
    uint16_t* __restrict__ y_bf16,
    int S
) {
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x;
    __shared__ float s_red[8];
    const uint16_t* xp = x_bf16 + (size_t)s * kH;
    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) {
        float v = bf16_to_f32(xp[d]);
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
    uint16_t* yp = y_bf16 + (size_t)s * kH;
    for (int d = tid; d < kH; d += 256)
        yp[d] = f32_to_bf16(bf16_to_f32(xp[d]) * inv_rms * w_f32[d]);
}

/* ================================================================== 5. QK-Norm + RoPE + Self-KV + Unified GQA Attention */
/* 8-wave parallel (256 threads = 8 wave32s per KV head):
 *   - Each lane in 0..31 owns 2 RoPE pairs: (j0, j0+64) and (j1, j1+64) where j0=lane, j1=lane+32.
 *   - ZERO __syncthreads() inside the context loop (uses wave32_sum)!
 *   - 8 waves split [p_start, ctx_len) by stride 8 -> ~20x faster at ctx_len >= 8192! */
__global__ void k_n2_e3_attn(
    const uint16_t* __restrict__ q_raw,     /* [S, 3072] bf16 */
    const uint16_t* __restrict__ k_raw,     /* [S, 1024] bf16 */
    const uint16_t* __restrict__ v_raw,     /* [S, 1024] bf16 */
    const float* __restrict__ q_norm_w,     /* [128] f32 */
    const float* __restrict__ k_norm_w,     /* [128] f32 */
    const int32_t* __restrict__ positions,  /* [S] */
    const int32_t* __restrict__ state_idx,  /* [S] */
    const uint16_t* __restrict__ ctx_k,     /* [max_seqs, win, 8, 128] f16 */
    const uint16_t* __restrict__ ctx_v,     /* [max_seqs, win, 8, 128] f16 */
    uint16_t* __restrict__ self_k,          /* [max_seqs, 16, 8, 128] f16 */
    uint16_t* __restrict__ self_v,          /* [max_seqs, 16, 8, 128] f16 */
    uint16_t* __restrict__ out_bf16,        /* [S, 3072] */
    int win, int step_k, int S
) {
    int kv_h = blockIdx.x; /* 0..7 */
    int row  = blockIdx.y; /* 0..S-1 */
    if (kv_h >= 8 || row >= S) return;
    int lane = threadIdx.x & 31; /* 0..31 */
    int wid  = threadIdx.x >> 5; /* 0..7 */

    int st_slot  = state_idx[row];
    int rope_pos = positions[row] + 1;
    int ctx_len  = rope_pos - step_k;

    int j0 = lane;
    int j1 = lane + 32;
    float ang0 = (float)rope_pos * powf(1000000.0f, -((float)(2 * j0) / 128.0f));
    float ang1 = (float)rope_pos * powf(1000000.0f, -((float)(2 * j1) / 128.0f));
    float cs0 = cosf(ang0), sn0 = sinf(ang0);
    float cs1 = cosf(ang1), sn1 = sinf(ang1);

    auto head_norm_rope4 = [&](const uint16_t* src, const float* nw, float o[4]) {
        float x0 = bf16_to_f32(src[j0]);
        float x1 = bf16_to_f32(src[j0 + 64]);
        float x2 = bf16_to_f32(src[j1]);
        float x3 = bf16_to_f32(src[j1 + 64]);
        float ss = wave32_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + 1e-6f);
        x0 *= inv_rms * nw[j0];      x1 *= inv_rms * nw[j0 + 64];
        x2 *= inv_rms * nw[j1];      x3 *= inv_rms * nw[j1 + 64];
        o[0] = x0 * cs0 - x1 * sn0;  o[1] = x1 * cs0 + x0 * sn0;
        o[2] = x2 * cs1 - x3 * sn1;  o[3] = x3 * cs1 + x2 * sn1;
    };

    if (wid == 0) {
        float ks[4];
        head_norm_rope4(k_raw + (size_t)row * 1024 + kv_h * 128, k_norm_w, ks);
        const uint16_t* vp = v_raw + (size_t)row * 1024 + kv_h * 128;
        size_t soff = (((size_t)st_slot * kE3MaxSelf + step_k) * 8 + kv_h) * 128;
        self_k[soff + j0]      = f32_to_f16(ks[0]);
        self_k[soff + j0 + 64] = f32_to_f16(ks[1]);
        self_k[soff + j1]      = f32_to_f16(ks[2]);
        self_k[soff + j1 + 64] = f32_to_f16(ks[3]);
        self_v[soff + j0]      = f32_to_f16(bf16_to_f32(vp[j0]));
        self_v[soff + j0 + 64] = f32_to_f16(bf16_to_f32(vp[j0 + 64]));
        self_v[soff + j1]      = f32_to_f16(bf16_to_f32(vp[j1]));
        self_v[soff + j1 + 64] = f32_to_f16(bf16_to_f32(vp[j1 + 64]));
    }

    float q[3][4];
    float m_g[3] = {-1e30f, -1e30f, -1e30f};
    float l_g[3] = {0.0f, 0.0f, 0.0f};
    float o_g[3][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kv_h * 3 + g;
        head_norm_rope4(q_raw + (size_t)row * 3072 + qh * 128, q_norm_w, q[g]);
    }
    __syncthreads();

    const float scale = 0.08838834764831845f;

    auto attend_one = [&](const uint16_t* kp, const uint16_t* vp_cur) {
        float k0 = f16_to_f32(kp[j0]),      k1 = f16_to_f32(kp[j0 + 64]);
        float k2 = f16_to_f32(kp[j1]),      k3 = f16_to_f32(kp[j1 + 64]);
        float v0 = f16_to_f32(vp_cur[j0]),  v1 = f16_to_f32(vp_cur[j0 + 64]);
        float v2 = f16_to_f32(vp_cur[j1]),  v3 = f16_to_f32(vp_cur[j1 + 64]);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float d = q[g][0]*k0 + q[g][1]*k1 + q[g][2]*k2 + q[g][3]*k3;
            float sc = wave32_sum(d) * scale;
            float mn = fmaxf(m_g[g], sc);
            float eo = expf(m_g[g] - mn);
            float ec = expf(sc - mn);
            l_g[g] = l_g[g] * eo + ec;
            o_g[g][0] = o_g[g][0] * eo + ec * v0;
            o_g[g][1] = o_g[g][1] * eo + ec * v1;
            o_g[g][2] = o_g[g][2] * eo + ec * v2;
            o_g[g][3] = o_g[g][3] * eo + ec * v3;
            m_g[g] = mn;
        }
    };

    int p_start = (ctx_len > win) ? (ctx_len - win) : 0;
    for (int p = p_start + wid; p < ctx_len; p += 8) {
        int cslot = p % win;
        size_t coff = (((size_t)st_slot * win + cslot) * 8 + kv_h) * 128;
        attend_one(ctx_k + coff, ctx_v + coff);
    }

    if (wid == 0) {
        for (int k = 0; k <= step_k; ++k) {
            size_t koff = (((size_t)st_slot * kE3MaxSelf + k) * 8 + kv_h) * 128;
            attend_one(self_k + koff, self_v + koff);
        }
    }

    __shared__ float s_m[8][3];
    __shared__ float s_l[8][3];
    __shared__ float s_o[8][3][128];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) { s_m[wid][g] = m_g[g]; s_l[wid][g] = l_g[g]; }
    }
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        s_o[wid][g][j0]      = o_g[g][0];
        s_o[wid][g][j0 + 64] = o_g[g][1];
        s_o[wid][g][j1]      = o_g[g][2];
        s_o[wid][g][j1 + 64] = o_g[g][3];
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float m_tot = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) m_tot = fmaxf(m_tot, s_m[w][g]);
            float l_tot = 0.0f;
            float ot0 = 0.0f, ot1 = 0.0f, ot2 = 0.0f, ot3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w][g] > 0.0f) {
                    float ew = expf(s_m[w][g] - m_tot);
                    l_tot += s_l[w][g] * ew;
                    ot0 = fmaf(s_o[w][g][j0],      ew, ot0);
                    ot1 = fmaf(s_o[w][g][j0 + 64], ew, ot1);
                    ot2 = fmaf(s_o[w][g][j1],      ew, ot2);
                    ot3 = fmaf(s_o[w][g][j1 + 64], ew, ot3);
                }
            }
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            int qh = kv_h * 3 + g;
            uint16_t* op = out_bf16 + (size_t)row * 3072 + qh * 128;
            op[j0]      = f32_to_bf16(ot0 * inv_l);
            op[j0 + 64] = f32_to_bf16(ot1 * inv_l);
            op[j1]      = f32_to_bf16(ot2 * inv_l);
            op[j1 + 64] = f32_to_bf16(ot3 * inv_l);
        }
    }
}

/* ================================================================== 6. SwiGLU (gate, up -> out) */
__global__ void k_n2_e3_swiglu(
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ up_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float g = bf16_to_f32(gate_bf16[i]);
    float u = bf16_to_f32(up_bf16[i]);
    out_bf16[i] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
}

/* ================================================================== 7. Gather rows by index (for draft_out_ids) */
__global__ void k_n2_gather_i32(
    const int32_t* __restrict__ src,
    const int32_t* __restrict__ idx,
    int32_t* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = src[idx[i]];
}

} // namespace

extern "C" {

int n2_e3_fuse_tap(const RadArgs* a, RadStream s) {
    int T = (int)a->t[8].shape[0];
    if (T <= 0) return RAD_OK;
    int slot = (int)n2_param_i(a, "slot", 0);
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_e3_fuse_tap<<<dim3(T), dim3(256), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const int32_t*>(a->t[1].data),
        static_cast<const float*>(a->t[2].data),
        static_cast<const float*>(a->t[3].data),
        static_cast<const float*>(a->t[4].data),
        static_cast<const float*>(a->t[5].data),
        static_cast<const float*>(a->t[6].data),
        static_cast<const float*>(a->t[7].data),
        static_cast<uint16_t*>(a->t[8].data),
        T, slot);
    return RAD_OK;
}

int n2_e3_ctx_kv_store(const RadArgs* a, RadStream s) {
    int T = (int)a->t[0].shape[0];
    int n_seq = (int)a->t[5].shape[0];
    if (T <= 0 || n_seq <= 0) return RAD_OK;
    int win = (int)n2_param_i(a, "win", 1024);
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_e3_ctx_kv_store<<<dim3(8, T), dim3(64), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[1].data),
        static_cast<const float*>(a->t[2].data),
        static_cast<const int32_t*>(a->t[3].data),
        static_cast<const int32_t*>(a->t[4].data),
        static_cast<const int32_t*>(a->t[5].data),
        static_cast<uint16_t*>(a->t[6].data),
        static_cast<uint16_t*>(a->t[7].data),
        win, n_seq, T);
    return RAD_OK;
}

int n2_e3_step_in(const RadArgs* a, RadStream s) {
    int S = (int)a->t[0].shape[0];
    if (S <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_e3_step_in<<<dim3(S), dim3(256), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[1].data),
        static_cast<const float*>(a->t[2].data),
        static_cast<const float*>(a->t[3].data),
        static_cast<const float*>(a->t[4].data),
        static_cast<uint16_t*>(a->t[5].data),
        S);
    return RAD_OK;
}

int n2_e3_rmsnorm(const RadArgs* a, RadStream s) {
    int S = (int)a->t[0].shape[0];
    if (S <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_e3_rmsnorm<<<dim3(S), dim3(256), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const float*>(a->t[1].data),
        static_cast<uint16_t*>(a->t[2].data),
        S);
    return RAD_OK;
}

int n2_e3_attn(const RadArgs* a, RadStream s) {
    int S = (int)a->t[0].shape[0];
    if (S <= 0) return RAD_OK;
    int win    = (int)n2_param_i(a, "win", 1024);
    int step_k = (int)n2_param_i(a, "step_k", 0);
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_e3_attn<<<dim3(8, S), dim3(256), 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[1].data),
        static_cast<const uint16_t*>(a->t[2].data),
        static_cast<const float*>(a->t[3].data),
        static_cast<const float*>(a->t[4].data),
        static_cast<const int32_t*>(a->t[5].data),
        static_cast<const int32_t*>(a->t[6].data),
        static_cast<const uint16_t*>(a->t[7].data),
        static_cast<const uint16_t*>(a->t[8].data),
        static_cast<uint16_t*>(a->t[9].data),
        static_cast<uint16_t*>(a->t[10].data),
        static_cast<uint16_t*>(a->t[11].data),
        win, step_k, S);
    return RAD_OK;
}

int n2_e3_swiglu(const RadArgs* a, RadStream s) {
    int64_t n = a->t[0].shape[0] * a->t[0].shape[1];
    if (n <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_e3_swiglu<<<(n + 255) / 256, 256, 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[1].data),
        static_cast<uint16_t*>(a->t[2].data),
        n);
    return RAD_OK;
}

int n2_gather_i32(const RadArgs* a, RadStream s) {
    int n = (int)a->t[2].shape[0];
    if (n <= 0) return RAD_OK;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);
    k_n2_gather_i32<<<(n + 255) / 256, 256, 0, st>>>(
        static_cast<const int32_t*>(a->t[0].data),
        static_cast<const int32_t*>(a->t[1].data),
        static_cast<int32_t*>(a->t[2].data),
        n);
    return RAD_OK;
}

} // extern "C"
