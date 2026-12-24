#include <rad_abi.h>
#include "fv51_common.h"

using namespace n2;

namespace {

/* Fermion-KV 3-tier layout for the 8 full-attention layers (per sequence slot s in 0..max_seqs-1,
 * full layer fl in 0..7, KV head h in 0..7):
 *   - Tier 0 (FP16 sink):   k_sink, v_sink  [max_seqs, 8, 8, 16, 128] fp16
 *   - Tier 1 (FP16 tail):   k_tail, v_tail  [max_seqs, 8, 8, 1024, 128] fp16 (ring, tail_cap=1024)
 *   - Tier 2 (K4V2 sealed): max_blks = max_ctx / 64 (2048 for 131072)
 *       blk_id = ((s * 8 + fl) * 8 + h) * max_blks + b
 *       k_pay:     [tot_blks, 16 groups, 32 lanes, 8 B]  (4096 B/blk = 64 tok * 64 B)
 *       v_pay:     [tot_blks, 16 groups, 32 lanes, 4 B]  (2048 B/blk = 64 tok * 32 B)
 *       tok_sc:    [tot_blks, 64, 2] fp16                (256 B/blk)
 *       blk_stats: [tot_blks, 4, 128] fp16               (1024 B/blk: mu_K, s_K, mu_V, s_V)
 *       sealed_n:  [max_seqs, 8] i32                     (number of sealed blocks per (seq, full_layer))
 */

static constexpr int kTailCap = 1024;
static constexpr int kBlkSz   = 64;
static constexpr int kSinkN   = 16;

/* ================================================================== 1. Store K/V into Tier-0 Sink / Tier-1 Tail */
__global__ void k_n2_fkv_store(
    const uint16_t* __restrict__ k_bf16,    /* [T, 1024] */
    const uint16_t* __restrict__ v_bf16,    /* [T, 1024] */
    const int32_t* __restrict__ cu_seqlens, /* [n_seq+1] */
    const int32_t* __restrict__ positions,  /* [T] */
    const int32_t* __restrict__ state_idx,  /* [n_seq] */
    uint16_t* __restrict__ k_sink,          /* [S, 8, 8, 16, 128] f16 */
    uint16_t* __restrict__ v_sink,
    uint16_t* __restrict__ k_tail,          /* [S, 8, 8, 1024, 128] f16 */
    uint16_t* __restrict__ v_tail,
    int32_t* __restrict__ sealed_n,         /* [S, 8] */
    int fl, int n_seq, int T
) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int tok = tid >> 10; /* / 1024 */
    int ch  = tid & 1023;
    if (tok >= T) return;

    /* Find which sequence owns `tok` */
    int seq = 0;
    while (seq + 1 < n_seq && tok >= cu_seqlens[seq + 1]) ++seq;
    int s = state_idx[seq];
    int pos = positions[tok];
    int h = ch >> 7;
    int d = ch & 127;

    /* Reset sealed_n when a new sequence starts at pos == 0 */
    if (pos == 0 && ch == 0) sealed_n[s * 8 + fl] = 0;

    uint16_t kv = f32_to_f16(bf16_to_f32(k_bf16[(size_t)tok * 1024 + ch]));
    uint16_t vv = f32_to_f16(bf16_to_f32(v_bf16[(size_t)tok * 1024 + ch]));

    if (pos < kSinkN) {
        size_t off = ((((size_t)s * 8 + fl) * 8 + h) * kSinkN + pos) * 128 + d;
        k_sink[off] = kv;
        v_sink[off] = vv;
    } else {
        int slot = (pos - kSinkN) % kTailCap;
        size_t off = ((((size_t)s * 8 + fl) * 8 + h) * kTailCap + slot) * 128 + d;
        k_tail[off] = kv;
        v_tail[off] = vv;
    }
}

/* ================================================================== 2. Seal completed 64-token blocks into Tier-2 K4V2 */
/* Grid: (8 KV heads, n_seq), Block: (32 = 1 wave32, each lane owns 4 channels 4*lane..+3).
 * Exact match to fv51_kv_seal_blk.ll (K4V2, sqrt_whiten=1, norm_match=1)! */
__global__ void k_n2_fkv_seal(
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_idx,
    const uint16_t* __restrict__ k_tail,    /* [S, 8, 8, 1024, 128] f16 */
    const uint16_t* __restrict__ v_tail,
    uint8_t* __restrict__ k_pay,            /* [tot_blks * 4096] */
    uint8_t* __restrict__ v_pay,            /* [tot_blks * 2048] */
    uint16_t* __restrict__ tok_sc,          /* [tot_blks * 128] (64 x half2) */
    uint16_t* __restrict__ blk_stats,       /* [tot_blks * 512] (4 x 128 half) */
    int32_t* __restrict__ sealed_n,         /* [S, 8] */
    int fl, int n_seq, int max_blks, uint32_t pass_seed
) {
    int h   = blockIdx.x; /* 0..7 */
    int seq = blockIdx.y; /* 0..n_seq-1 */
    if (h >= 8 || seq >= n_seq) return;
    int lane = threadIdx.x; /* 0..31 */

    int s = state_idx[seq];
    int row_end = cu_seqlens[seq + 1];
    if (row_end <= cu_seqlens[seq]) return;
    int last_pos = positions[row_end - 1];
    int target_blks = (last_pos + 1 > kSinkN) ? ((last_pos + 1 - kSinkN) / kBlkSz) : 0;
    if (target_blks > max_blks) target_blks = max_blks;

    int cur_sealed = sealed_n[s * 8 + fl];
    if (cur_sealed >= target_blks) return;

    float d1[4];
    fkv_rademacher_d1(pass_seed, (uint32_t)h, (uint32_t)lane, d1);

    const uint16_t* kt_base = k_tail + (((size_t)s * 8 + fl) * 8 + h) * kTailCap * 128;
    const uint16_t* vt_base = v_tail + (((size_t)s * 8 + fl) * 8 + h) * kTailCap * 128;

    for (int b = cur_sealed; b < target_blks; ++b) {
        size_t blk_id = (((size_t)s * 8 + fl) * 8 + h) * max_blks + b;
        int t_start = b * kBlkSz; /* relative to kSinkN */

        /* 1. Compute per-channel mean & std over B=64 tokens for K and V */
        float k_sum[4] = {0,0,0,0}, k_sq[4] = {0,0,0,0};
        float v_sum[4] = {0,0,0,0}, v_sq[4] = {0,0,0,0};
        for (int t = 0; t < kBlkSz; ++t) {
            int slot = (t_start + t) % kTailCap;
            const uint16_t* kp = kt_base + (size_t)slot * 128 + lane * 4;
            const uint16_t* vp = vt_base + (size_t)slot * 128 + lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float kv = f16_to_f32(kp[j]);
                float vv = f16_to_f32(vp[j]);
                k_sum[j] += kv; k_sq[j] += kv * kv;
                v_sum[j] += vv; v_sq[j] += vv * vv;
            }
        }
        float mu_k[4], s_k[4], mu_v[4], s_v[4];
        uint16_t* stp = blk_stats + blk_id * 512;
        const float invB = 1.0f / (float)kBlkSz;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = lane * 4 + j;
            uint16_t mk_h = f32_to_f16(k_sum[j] * invB);
            mu_k[j] = f16_to_f32(mk_h);
            float var_k = fmaxf(k_sq[j] * invB - mu_k[j] * mu_k[j], 0.0f);
            float sig_k = fmaxf(sqrtf(var_k + 1e-8f), 1e-4f);
            uint16_t sk_h = f32_to_f16(fmaxf(sqrtf(sig_k), 1e-4f)); /* sqrt_whiten = 1 */
            s_k[j] = fmaxf(f16_to_f32(sk_h), 1e-4f);
            stp[0 * 128 + c] = mk_h;
            stp[1 * 128 + c] = sk_h;

            uint16_t mv_h = f32_to_f16(v_sum[j] * invB);
            mu_v[j] = f16_to_f32(mv_h);
            float var_v = fmaxf(v_sq[j] * invB - mu_v[j] * mu_v[j], 0.0f);
            float sig_v = fmaxf(sqrtf(var_v + 1e-8f), 1e-4f);
            uint16_t sv_h = f32_to_f16(fmaxf(sqrtf(sig_v), 1e-4f));
            s_v[j] = fmaxf(f16_to_f32(sv_h), 1e-4f);
            stp[2 * 128 + c] = mv_h;
            stp[3 * 128 + c] = sv_h;
        }

        /* 2. Quantize 16 groups of 4 tokens */
        for (int grp = 0; grp < 16; ++grp) {
            uint32_t k_w0 = 0, k_w1 = 0;
            uint32_t v_w0 = 0;
            for (int m = 0; m < 4; ++m) {
                int t = grp * 4 + m;
                int slot = (t_start + t) % kTailCap;
                const uint16_t* kp = kt_base + (size_t)slot * 128 + lane * 4;
                const uint16_t* vp = vt_base + (size_t)slot * 128 + lane * 4;

                /* Whiten K & V */
                float xk[4], xv[4];
                float sk2 = 0.0f, sv2 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xk[j] = (f16_to_f32(kp[j]) - mu_k[j]) / s_k[j];
                    xv[j] = (f16_to_f32(vp[j]) - mu_v[j]) / s_v[j];
                    sk2 += xk[j] * xk[j];
                    sv2 += xv[j] * xv[j];
                }
                sk2 = wave32_sum(sk2);
                sv2 = wave32_sum(sv2);
                uint16_t rk_raw_h = f32_to_f16(sqrtf(sk2 * (1.0f / 128.0f) + 1e-12f));
                uint16_t rv_raw_h = f32_to_f16(sqrtf(sv2 * (1.0f / 128.0f) + 1e-12f));
                float rk = fmaxf(f16_to_f32(rk_raw_h), 1e-6f);
                float rv = fmaxf(f16_to_f32(rv_raw_h), 1e-6f);

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xk[j] = (xk[j] * d1[j]) / rk;
                    xv[j] = (xv[j] * d1[j]) / rv;
                }
                fwht128_wave32(xk, lane);
                fwht128_wave32(xv, lane);

                /* Quantize K (4-bit Lloyd-Max) and V (2-bit Lloyd-Max) + norm-matching */
                uint32_t kcode = 0, vcode = 0;
                float qk2 = 0.0f, qv2 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int qk = 0;
                    #pragma unroll
                    for (int ti = 0; ti < 15; ++ti) qk += (xk[j] > kKvLm4T[ti]) ? 1 : 0;
                    kcode |= ((uint32_t)qk << (j * 4));
                    float ck = kKvLm4C[qk];
                    qk2 += ck * ck;

                    int qv = (xv[j] > kKvLm2T[0]) + (xv[j] > kKvLm2T[1]) + (xv[j] > kKvLm2T[2]);
                    vcode |= ((uint32_t)qv << (j * 2));
                    float cv = kKvLm2C[qv];
                    qv2 += cv * cv;
                }
                qk2 = wave32_sum(qk2);
                qv2 = wave32_sum(qv2);
                if (lane == 0) {
                    float rk_st = f16_to_f32(rk_raw_h) / sqrtf(qk2 * (1.0f / 128.0f) + 1e-12f);
                    float rv_st = f16_to_f32(rv_raw_h) / sqrtf(qv2 * (1.0f / 128.0f) + 1e-12f);
                    tok_sc[(blk_id * kBlkSz + t) * 2 + 0] = f32_to_f16(rk_st);
                    tok_sc[(blk_id * kBlkSz + t) * 2 + 1] = f32_to_f16(rv_st);
                }

                if (m == 0) k_w0 |= kcode;
                else if (m == 1) k_w0 |= (kcode << 16);
                else if (m == 2) k_w1 |= kcode;
                else k_w1 |= (kcode << 16);
                v_w0 |= (vcode << (m * 8));
            }
            size_t g_idx = blk_id * 16 + grp;
            *reinterpret_cast<uint2*>(k_pay + g_idx * 256 + lane * 8) = make_uint2(k_w0, k_w1);
            *reinterpret_cast<uint32_t*>(v_pay + g_idx * 128 + lane * 4) = v_w0;
        }
    }

    if (h == 0 && lane == 0) sealed_n[s * 8 + fl] = target_blks;
}

/* ================================================================== 3. Fermion-KV Attention (4-Wave Parallel + Two-Level Skip) */
/* Grid: (8 KV heads, T), Block: (128 = 4 waves per KV head, splitting Tier-1 tail & Tier-2 sealed blocks!). */
__global__ void k_n2_fkv_attn(
    const uint16_t* __restrict__ q_bf16,    /* [T, 3072] */
    const uint16_t* __restrict__ r_bf16,    /* [T, 384] */
    const uint16_t* __restrict__ rel_proj,  /* [16, 1024] bf16 */
    const uint16_t* __restrict__ sink_bf16, /* [T, 24] */
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_idx,
    const uint16_t* __restrict__ k_sink,
    const uint16_t* __restrict__ v_sink,
    const uint16_t* __restrict__ k_tail,
    const uint16_t* __restrict__ v_tail,
    const uint8_t* __restrict__ k_pay,
    const uint8_t* __restrict__ v_pay,
    const uint16_t* __restrict__ tok_sc,
    const uint16_t* __restrict__ blk_stats,
    const int32_t* __restrict__ sealed_n,
    uint16_t* __restrict__ out_bf16,        /* [T, 3072] */
    int fl, int n_seq, int T, int max_blks, uint32_t pass_seed
) {
    int kv_h = blockIdx.x; /* 0..7 */
    int tok  = blockIdx.y; /* 0..T-1 */
    if (kv_h >= 8 || tok >= T) return;
    int lane = threadIdx.x & 31; /* 0..31 */
    int wid  = threadIdx.x >> 5; /* 0..3 */
    int d16  = lane & 15;

    int seq = 0;
    while (seq + 1 < n_seq && tok >= cu_seqlens[seq + 1]) ++seq;
    int s = state_idx[seq];
    int q_pos = positions[tok];
    int seq_len = q_pos + 1;

    const float log2e = 1.4426950408889634f;
    const float alpha = log2e * 0.08838834764831845f; /* log2(e) / sqrt(128) */

    float q[3][4];
    float m_g[3], l_g[3];
    float o_g[3][4];
    float r_lane[3]; /* lane d16 holds r_vec[g][d16]: saves 45 VGPRs + 16x fewer rel_proj loads! */

    const uint16_t* relp = rel_proj;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int qh = kv_h * 3 + g;
        const uint16_t* qp = q_bf16 + (size_t)tok * 3072 + qh * 128 + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[g][j] = bf16_to_f32(qp[j]);
            o_g[g][j] = 0.0f;
        }
        float sk = log2e * bf16_to_f32(sink_bf16[(size_t)tok * 24 + qh]);
        m_g[g] = sk; /* initialize ALL 4 waves with sink logit so block-skipping triggers immediately! */
        l_g[g] = (wid == 0) ? 1.0f : 0.0f;
        r_lane[g] = bf16_to_f32(r_bf16[(size_t)tok * 384 + qh * 16 + d16]);
    }

    auto rel_bias_all3 = [&](int dist, float rb[3]) {
        if (dist < 0 || dist >= kExt) {
            rb[0] = 0.0f; rb[1] = 0.0f; rb[2] = 0.0f;
            return;
        }
        float rp_v = bf16_to_f32(relp[d16 * kExt + dist]);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float v = r_lane[g] * rp_v;
            v += __shfl_xor(v, 8, 16);
            v += __shfl_xor(v, 4, 16);
            v += __shfl_xor(v, 2, 16);
            v += __shfl_xor(v, 1, 16);
            rb[g] = log2e * v;
        }
    };

    auto attend_fp16_token = [&](const uint16_t* kp, const uint16_t* vp, int t_pos) {
        float kv[4], vv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            kv[j] = f16_to_f32(kp[lane * 4 + j]);
            vv[j] = f16_to_f32(vp[lane * 4 + j]);
        }
        float rb[3];
        rel_bias_all3(q_pos - t_pos, rb);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = q[g][0]*kv[0] + q[g][1]*kv[1] + q[g][2]*kv[2] + q[g][3]*kv[3];
            dot = wave32_sum(dot);
            float sc = dot * alpha + rb[g];
            float m_new = fmaxf(m_g[g], sc);
            float exp_old = exp2f(m_g[g] - m_new);
            float exp_cur = exp2f(sc - m_new);
            l_g[g] = l_g[g] * exp_old + exp_cur;
            #pragma unroll
            for (int j = 0; j < 4; ++j) o_g[g][j] = o_g[g][j] * exp_old + exp_cur * vv[j];
            m_g[g] = m_new;
        }
    };

    /* 1. Tier 0: FP16 Sink [0, min(seq_len, kSinkN)) — wave 0 only */
    if (wid == 0) {
        int n_sink = (seq_len < kSinkN) ? seq_len : kSinkN;
        const uint16_t* ks_base = k_sink + (((size_t)s * 8 + fl) * 8 + kv_h) * kSinkN * 128;
        const uint16_t* vs_base = v_sink + (((size_t)s * 8 + fl) * 8 + kv_h) * kSinkN * 128;
        for (int t = 0; t < n_sink; ++t) {
            attend_fp16_token(ks_base + (size_t)t * 128, vs_base + (size_t)t * 128, t);
        }
    }

    int n_sealed = sealed_n[s * 8 + fl];
    int max_valid_sealed = (seq_len > kSinkN) ? ((seq_len - kSinkN) / kBlkSz) : 0;
    if (n_sealed > max_valid_sealed) n_sealed = max_valid_sealed;

    /* 2. Tier 1: FP16 Hot Tail — split across 4 waves */
    int tail_start = kSinkN + n_sealed * kBlkSz;
    const uint16_t* kt_base = k_tail + (((size_t)s * 8 + fl) * 8 + kv_h) * kTailCap * 128;
    const uint16_t* vt_base = v_tail + (((size_t)s * 8 + fl) * 8 + kv_h) * kTailCap * 128;
    for (int t = tail_start + wid; t < seq_len; t += 4) {
        int slot = (t - kSinkN) % kTailCap;
        attend_fp16_token(kt_base + (size_t)slot * 128, vt_base + (size_t)slot * 128, t);
    }

    /* 3. Tier 2: Sealed K4V2 Blocks — split across 4 waves in reverse chronological order */
    float d1[4];
    fkv_rademacher_d1(pass_seed, (uint32_t)kv_h, (uint32_t)lane, d1);
    const float blk_skip_kappa = 4.0f;
    const float blk_skip_delta = 18.0f;
    const float v_skip_delta   = 18.0f;
    const int min_recent_blks  = 4;

    for (int b = n_sealed - 1 - wid; b >= 0; b -= 4) {
        int blk_t0 = kSinkN + b * kBlkSz;
        size_t blk_id = (((size_t)s * 8 + fl) * 8 + kv_h) * max_blks + b;
        const uint16_t* stp = blk_stats + blk_id * 512;

        float mu_k[4], s_k[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mu_k[j] = f16_to_f32(stp[0 * 128 + lane * 4 + j]);
            s_k[j]  = f16_to_f32(stp[1 * 128 + lane * 4 + j]);
        }

        bool has_rel = (q_pos < blk_t0 + kBlkSz + kExt - 1);
        float sbar[3];
        float q_rot[3][4];
        bool skip_all = (!has_rel && (b + min_recent_blks < n_sealed));

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot_mu = 0.0f, norm_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot_mu = fmaf(q[g][j], mu_k[j], dot_mu);
                float sq = s_k[j] * s_k[j] * q[g][j];
                norm_sq = fmaf(sq, sq, norm_sq);
            }
            sbar[g] = alpha * wave32_sum(dot_mu);
            if (skip_all) {
                float ub = sbar[g] + blk_skip_kappa * alpha * sqrtf(wave32_sum(norm_sq));
                if (ub >= m_g[g] - blk_skip_delta) skip_all = false;
            }
        }
        if (skip_all) continue;

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) q_rot[g][j] = d1[j] * s_k[j] * q[g][j];
            fwht128_wave32(q_rot[g], lane);
        }

        float m_blk[3] = {-1e30f, -1e30f, -1e30f};
        float l_blk[3] = {0.0f, 0.0f, 0.0f};
        float o_rot[3][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int grp = 0; grp < 16; ++grp) {
            size_t g_idx = blk_id * 16 + grp;
            uint2 kw = *reinterpret_cast<const uint2*>(k_pay + g_idx * 256 + lane * 8);
            uint32_t kcodes[4] = { kw.x & 0xFFFFu, kw.x >> 16, kw.y & 0xFFFFu, kw.y >> 16 };

            float scores[3][4];
            bool any_active = false;
            bool head_active[3] = {false, false, false};

            for (int m = 0; m < 4; ++m) {
                int t = grp * 4 + m;
                float rk = f16_to_f32(tok_sc[(blk_id * kBlkSz + t) * 2 + 0]);
                uint32_t kc = kcodes[m];
                float zk[4] = {
                    kKvLm4C[(kc >>  0) & 0xFu], kKvLm4C[(kc >>  4) & 0xFu],
                    kKvLm4C[(kc >>  8) & 0xFu], kKvLm4C[(kc >> 12) & 0xFu]
                };
                float rb[3] = {0.0f, 0.0f, 0.0f};
                if (has_rel) rel_bias_all3(q_pos - (blk_t0 + t), rb);
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float d = q_rot[g][0]*zk[0] + q_rot[g][1]*zk[1] + q_rot[g][2]*zk[2] + q_rot[g][3]*zk[3];
                    scores[g][m] = sbar[g] + (alpha * rk) * wave32_sum(d) + rb[g];
                }
            }

            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                float smax = fmaxf(fmaxf(scores[g][0], scores[g][1]), fmaxf(scores[g][2], scores[g][3]));
                if (smax >= fmaxf(m_g[g], m_blk[g]) - v_skip_delta) {
                    head_active[g] = true;
                    any_active = true;
                }
            }
            if (!any_active) continue;

            uint32_t vw = *reinterpret_cast<const uint32_t*>(v_pay + g_idx * 128 + lane * 4);
            for (int m = 0; m < 4; ++m) {
                int t = grp * 4 + m;
                float rv = f16_to_f32(tok_sc[(blk_id * kBlkSz + t) * 2 + 1]);
                uint32_t vc = (vw >> (m * 8)) & 0xFFu;
                float zv[4] = {
                    kKvLm2C[(vc >> 0) & 3u] * rv, kKvLm2C[(vc >> 2) & 3u] * rv,
                    kKvLm2C[(vc >> 4) & 3u] * rv, kKvLm2C[(vc >> 6) & 3u] * rv
                };
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    if (!head_active[g]) continue;
                    float sc = scores[g][m];
                    float mn = fmaxf(m_blk[g], sc);
                    float eo = exp2f(m_blk[g] - mn);
                    float ec = exp2f(sc - mn);
                    l_blk[g] = l_blk[g] * eo + ec;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) o_rot[g][j] = o_rot[g][j] * eo + ec * zv[j];
                    m_blk[g] = mn;
                }
            }
        }

        float mu_v[4], s_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mu_v[j] = f16_to_f32(stp[2 * 128 + lane * 4 + j]);
            s_v[j]  = f16_to_f32(stp[3 * 128 + lane * 4 + j]);
        }
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            if (l_blk[g] <= 0.0f) continue;
            fwht128_wave32(o_rot[g], lane);
            float ob[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) ob[j] = l_blk[g] * mu_v[j] + s_v[j] * d1[j] * o_rot[g][j];

            float mn = fmaxf(m_g[g], m_blk[g]);
            float eo = exp2f(m_g[g] - mn);
            float eb = exp2f(m_blk[g] - mn);
            l_g[g] = l_g[g] * eo + l_blk[g] * eb;
            #pragma unroll
            for (int j = 0; j < 4; ++j) o_g[g][j] = o_g[g][j] * eo + ob[j] * eb;
            m_g[g] = mn;
        }
    }

    /* 4. Merge (m_g, l_g, o_g) across 4 waves and write output BF16 */
    __shared__ float s_m[4][3];
    __shared__ float s_l[4][3];
    __shared__ float s_o[4][3][128];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) { s_m[wid][g] = m_g[g]; s_l[wid][g] = l_g[g]; }
    }
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_o[wid][g][lane * 4 + j] = o_g[g][j];
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float m_tot = fmaxf(fmaxf(s_m[0][g], s_m[1][g]), fmaxf(s_m[2][g], s_m[3][g]));
            float l_tot = 0.0f;
            float o_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_l[w][g] > 0.0f) {
                    float ew = exp2f(s_m[w][g] - m_tot);
                    l_tot += s_l[w][g] * ew;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) o_tot[j] = fmaf(s_o[w][g][lane * 4 + j], ew, o_tot[j]);
                }
            }
            int qh = kv_h * 3 + g;
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            uint16_t* op = out_bf16 + (size_t)tok * 3072 + qh * 128 + lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) op[j] = f32_to_bf16(o_tot[j] * inv_l);
        }
    }
}

/* For T <= 8 (decode/verify), tile TQ=4 queries per block (zero VGPR spills!) x NS=16 Split-K
 * blocks x 4 waves = 64 waves/Q-head across all 64 CUs, sharing every Tier-2 K4V2 block load! */
static constexpr int kFkvNS = 16;
static constexpr int kFkvTQ = 4;

__device__ float g_fkv_pm[kNH * kFkvNS * 8];
__device__ float g_fkv_pl[kNH * kFkvNS * 8];
__device__ float g_fkv_po[kNH * kFkvNS * 8 * kHD];

__global__ void k_n2_fkv_attn_mq(
    const uint16_t* __restrict__ q_bf16,    /* [T, 3072] */
    const uint16_t* __restrict__ r_bf16,    /* [T, 384] */
    const uint16_t* __restrict__ rel_proj,  /* [16, 1024] bf16 */
    const uint16_t* __restrict__ sink_bf16, /* [T, 24] */
    const int32_t* __restrict__ positions,  /* [T] */
    const int32_t* __restrict__ state_idx,  /* [1] (n_seq == 1) */
    const uint16_t* __restrict__ k_sink,
    const uint16_t* __restrict__ v_sink,
    const uint16_t* __restrict__ k_tail,
    const uint16_t* __restrict__ v_tail,
    const uint8_t* __restrict__ k_pay,
    const uint8_t* __restrict__ v_pay,
    const uint16_t* __restrict__ tok_sc,
    const uint16_t* __restrict__ blk_stats,
    const int32_t* __restrict__ sealed_n,
    uint16_t* __restrict__ out_bf16,        /* [T, 3072] */
    int fl, int T, int max_blks, uint32_t pass_seed, int t_off
) {
    int qh   = blockIdx.x; /* 0..23 */
    int kv_h = qh / 3;
    int t0   = t_off;
    int sp   = blockIdx.y; /* 0..NS-1 */
    int n_sp = kFkvNS;
    if (qh >= kNH || t0 >= T) return;
    int nt = (T - t0 < kFkvTQ) ? (T - t0) : kFkvTQ;

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5; /* 0..3 */
    int d16  = lane & 15;
    int gwid = sp * 4 + wid;     /* global wave id in 0..(n_sp*4 - 1) */
    int nw   = n_sp * 4;

    int s = state_idx[0];
    const float log2e = 1.4426950408889634f;
    const float alpha = log2e * 0.08838834764831845f;

    float q[kFkvTQ][4];
    float o[kFkvTQ][4];
    float m_v[kFkvTQ];
    float l_v[kFkvTQ];
    float r_lane[kFkvTQ];
    int   q_pos[kFkvTQ];
    int   max_qpos = 0;

    #pragma unroll
    for (int m = 0; m < kFkvTQ; ++m) {
        if (m < nt) {
            int tok = t0 + m;
            q_pos[m] = positions[tok];
            if (q_pos[m] > max_qpos) max_qpos = q_pos[m];
            const uint16_t* qp = q_bf16 + (size_t)tok * 3072 + qh * 128 + lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { q[m][j] = bf16_to_f32(qp[j]); o[m][j] = 0.0f; }
            float sk = log2e * bf16_to_f32(sink_bf16[(size_t)tok * 24 + qh]);
            m_v[m] = sk;
            l_v[m] = (gwid == 0) ? 1.0f : 0.0f;
            r_lane[m] = bf16_to_f32(r_bf16[(size_t)tok * 384 + qh * 16 + d16]);
        } else {
            q_pos[m] = -1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { q[m][j] = 0.0f; o[m][j] = 0.0f; }
            m_v[m] = -1e30f;
            l_v[m] = 0.0f;
            r_lane[m] = 0.0f;
        }
    }

    int max_seq_len = max_qpos + 1;
    int n_sealed = sealed_n[s * 8 + fl];
    int max_valid_sealed = (max_seq_len > kSinkN) ? ((max_seq_len - kSinkN) / kBlkSz) : 0;
    if (n_sealed > max_valid_sealed) n_sealed = max_valid_sealed;

    auto rel_bias_one = [&](int m, int dist) -> float {
        if (dist < 0 || dist >= kExt) return 0.0f;
        float v = r_lane[m] * bf16_to_f32(rel_proj[d16 * kExt + dist]);
        v += __shfl_xor(v, 8, 16);
        v += __shfl_xor(v, 4, 16);
        v += __shfl_xor(v, 2, 16);
        v += __shfl_xor(v, 1, 16);
        return log2e * v;
    };

    auto attend_fp16_mq = [&](const uint16_t* kp, const uint16_t* vp, int t_pos) {
        float kv[4], vv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            kv[j] = f16_to_f32(kp[lane * 4 + j]);
            vv[j] = f16_to_f32(vp[lane * 4 + j]);
        }
        #pragma unroll
        for (int m = 0; m < kFkvTQ; ++m) {
            if (m < nt && t_pos <= q_pos[m]) {
                float dot = q[m][0]*kv[0] + q[m][1]*kv[1] + q[m][2]*kv[2] + q[m][3]*kv[3];
                float sc = wave32_sum(dot) * alpha + rel_bias_one(m, q_pos[m] - t_pos);
                float mn = fmaxf(m_v[m], sc);
                float eo = exp2f(m_v[m] - mn);
                float ec = exp2f(sc - mn);
                l_v[m] = l_v[m] * eo + ec;
                #pragma unroll
                for (int j = 0; j < 4; ++j) o[m][j] = o[m][j] * eo + ec * vv[j];
                m_v[m] = mn;
            }
        }
    };

    /* 1. Tier 0: FP16 Sink (gwid == 0 only) */
    if (gwid == 0) {
        int n_sink = (max_seq_len < kSinkN) ? max_seq_len : kSinkN;
        const uint16_t* ks_base = k_sink + (((size_t)s * 8 + fl) * 8 + kv_h) * kSinkN * 128;
        const uint16_t* vs_base = v_sink + (((size_t)s * 8 + fl) * 8 + kv_h) * kSinkN * 128;
        for (int t = 0; t < n_sink; ++t)
            attend_fp16_mq(ks_base + (size_t)t * 128, vs_base + (size_t)t * 128, t);
    }

    /* 2. Tier 1: FP16 Hot Tail — split across all nw waves */
    int tail_start = kSinkN + n_sealed * kBlkSz;
    const uint16_t* kt_base = k_tail + (((size_t)s * 8 + fl) * 8 + kv_h) * kTailCap * 128;
    const uint16_t* vt_base = v_tail + (((size_t)s * 8 + fl) * 8 + kv_h) * kTailCap * 128;
    for (int t = tail_start + gwid; t < max_seq_len; t += nw) {
        int slot = (t - kSinkN) % kTailCap;
        attend_fp16_mq(kt_base + (size_t)slot * 128, vt_base + (size_t)slot * 128, t);
    }

    /* 3. Tier 2: Sealed K4V2 Blocks — split across all nw waves, shared across all nt tokens! */
    float d1[4];
    fkv_rademacher_d1(pass_seed, (uint32_t)kv_h, (uint32_t)lane, d1);
    const float blk_skip_kappa = 4.0f;
    const float blk_skip_delta = 18.0f;
    const float v_skip_delta   = 18.0f;
    const int min_recent_blks  = 4;

    for (int b = n_sealed - 1 - gwid; b >= 0; b -= nw) {
        int blk_t0 = kSinkN + b * kBlkSz;
        if (blk_t0 > max_qpos) continue;
        size_t blk_id = (((size_t)s * 8 + fl) * 8 + kv_h) * max_blks + b;
        const uint16_t* stp = blk_stats + blk_id * 512;

        float mu_k[4], s_k[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mu_k[j] = f16_to_f32(stp[0 * 128 + lane * 4 + j]);
            s_k[j]  = f16_to_f32(stp[1 * 128 + lane * 4 + j]);
        }

        bool has_rel = (q_pos[0] < blk_t0 + kBlkSz + kExt - 1);
        float sbar[kFkvTQ];
        bool tok_active[kFkvTQ];
        bool any_tok = false;
        bool can_skip = (!has_rel && (b + min_recent_blks < n_sealed));

        #pragma unroll
        for (int m = 0; m < kFkvTQ; ++m) {
            if (m < nt && blk_t0 <= q_pos[m]) {
                float dot_mu = 0.0f, norm_sq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dot_mu = fmaf(q[m][j], mu_k[j], dot_mu);
                    float sq = s_k[j] * s_k[j] * q[m][j];
                    norm_sq = fmaf(sq, sq, norm_sq);
                }
                sbar[m] = alpha * wave32_sum(dot_mu);
                if (can_skip) {
                    float ub = sbar[m] + blk_skip_kappa * alpha * sqrtf(wave32_sum(norm_sq));
                    tok_active[m] = (ub >= m_v[m] - blk_skip_delta);
                } else {
                    tok_active[m] = true;
                }
                if (tok_active[m]) any_tok = true;
            } else {
                sbar[m] = 0.0f;
                tok_active[m] = false;
            }
        }
        if (!any_tok) continue;

        float q_rot[kFkvTQ][4];
        float m_blk[kFkvTQ];
        float l_blk[kFkvTQ];
        float o_rot[kFkvTQ][4];
        #pragma unroll
        for (int m = 0; m < kFkvTQ; ++m) {
            m_blk[m] = -1e30f;
            l_blk[m] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) o_rot[m][j] = 0.0f;
            if (tok_active[m]) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) q_rot[m][j] = d1[j] * s_k[j] * q[m][j];
                fwht128_wave32(q_rot[m], lane);
            }
        }

        for (int grp = 0; grp < 16; ++grp) {
            int grp_t0 = blk_t0 + grp * 4;
            if (grp_t0 > max_qpos) break;
            size_t g_idx = blk_id * 16 + grp;
            uint2 kw = *reinterpret_cast<const uint2*>(k_pay + g_idx * 256 + lane * 8);
            uint32_t kcodes[4] = { kw.x & 0xFFFFu, kw.x >> 16, kw.y & 0xFFFFu, kw.y >> 16 };

            float scores[kFkvTQ][4];
            bool any_v = false;
            bool m_v_active[kFkvTQ];
            #pragma unroll
            for (int m = 0; m < kFkvTQ; ++m) m_v_active[m] = false;

            for (int k = 0; k < 4; ++k) {
                int t_in_blk = grp * 4 + k;
                int t_abs = blk_t0 + t_in_blk;
                float rk = f16_to_f32(tok_sc[(blk_id * kBlkSz + t_in_blk) * 2 + 0]);
                uint32_t kc = kcodes[k];
                float zk0 = kKvLm4C[(kc >>  0) & 0xFu];
                float zk1 = kKvLm4C[(kc >>  4) & 0xFu];
                float zk2 = kKvLm4C[(kc >>  8) & 0xFu];
                float zk3 = kKvLm4C[(kc >> 12) & 0xFu];
                float ark = alpha * rk;
                #pragma unroll
                for (int m = 0; m < kFkvTQ; ++m) {
                    if (tok_active[m] && t_abs <= q_pos[m]) {
                        float d = q_rot[m][0]*zk0 + q_rot[m][1]*zk1 + q_rot[m][2]*zk2 + q_rot[m][3]*zk3;
                        float sc = sbar[m] + ark * wave32_sum(d);
                        if (has_rel) sc += rel_bias_one(m, q_pos[m] - t_abs);
                        scores[m][k] = sc;
                    } else {
                        scores[m][k] = -1e30f;
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < kFkvTQ; ++m) {
                if (!tok_active[m]) continue;
                float smax = fmaxf(fmaxf(scores[m][0], scores[m][1]), fmaxf(scores[m][2], scores[m][3]));
                if (smax >= fmaxf(m_v[m], m_blk[m]) - v_skip_delta) {
                    m_v_active[m] = true;
                    any_v = true;
                }
            }
            if (!any_v) continue;

            uint32_t vw = *reinterpret_cast<const uint32_t*>(v_pay + g_idx * 128 + lane * 4);
            for (int k = 0; k < 4; ++k) {
                int t_in_blk = grp * 4 + k;
                float rv = f16_to_f32(tok_sc[(blk_id * kBlkSz + t_in_blk) * 2 + 1]);
                uint32_t vc = (vw >> (k * 8)) & 0xFFu;
                float zv0 = kKvLm2C[(vc >> 0) & 3u] * rv;
                float zv1 = kKvLm2C[(vc >> 2) & 3u] * rv;
                float zv2 = kKvLm2C[(vc >> 4) & 3u] * rv;
                float zv3 = kKvLm2C[(vc >> 6) & 3u] * rv;
                #pragma unroll
                for (int m = 0; m < kFkvTQ; ++m) {
                    if (!m_v_active[m]) continue;
                    float sc = scores[m][k];
                    if (sc <= -1e29f) continue;
                    float mn = fmaxf(m_blk[m], sc);
                    float eo = exp2f(m_blk[m] - mn);
                    float ec = exp2f(sc - mn);
                    l_blk[m] = l_blk[m] * eo + ec;
                    o_rot[m][0] = o_rot[m][0] * eo + ec * zv0;
                    o_rot[m][1] = o_rot[m][1] * eo + ec * zv1;
                    o_rot[m][2] = o_rot[m][2] * eo + ec * zv2;
                    o_rot[m][3] = o_rot[m][3] * eo + ec * zv3;
                    m_blk[m] = mn;
                }
            }
        }

        float mu_v[4], s_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mu_v[j] = f16_to_f32(stp[2 * 128 + lane * 4 + j]);
            s_v[j]  = f16_to_f32(stp[3 * 128 + lane * 4 + j]);
        }
        #pragma unroll
        for (int m = 0; m < kFkvTQ; ++m) {
            if (l_blk[m] <= 0.0f) continue;
            fwht128_wave32(o_rot[m], lane);
            float mn = fmaxf(m_v[m], m_blk[m]);
            float eo = exp2f(m_v[m] - mn);
            float eb = exp2f(m_blk[m] - mn);
            l_v[m] = l_v[m] * eo + l_blk[m] * eb;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float ob = l_blk[m] * mu_v[j] + s_v[j] * d1[j] * o_rot[m][j];
                o[m][j] = o[m][j] * eo + ob * eb;
            }
            m_v[m] = mn;
        }
    }

    /* 4. Merge the 4 waves within this block */
    __shared__ float s_m[4][kFkvTQ];
    __shared__ float s_l[4][kFkvTQ];
    __shared__ float s_o[4][kFkvTQ][128]; /* 16 KB */
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < kFkvTQ; ++m) { s_m[wid][m] = m_v[m]; s_l[wid][m] = l_v[m]; }
    }
    #pragma unroll
    for (int m = 0; m < kFkvTQ; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_o[wid][m][lane * 4 + j] = o[m][j];
    }
    __syncthreads();

    if (wid == 0) {
        for (int m = 0; m < nt; ++m) {
            float m_tot = fmaxf(fmaxf(s_m[0][m], s_m[1][m]), fmaxf(s_m[2][m], s_m[3][m]));
            float l_tot = 0.0f;
            float o_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_l[w][m] > 0.0f) {
                    float ew = exp2f(s_m[w][m] - m_tot);
                    l_tot += s_l[w][m] * ew;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) o_tot[j] = fmaf(s_o[w][m][lane * 4 + j], ew, o_tot[j]);
                }
            }
            int pidx = (qh * kFkvNS + sp) * 8 + (t0 + m);
            if (lane == 0) { g_fkv_pm[pidx] = m_tot; g_fkv_pl[pidx] = l_tot; }
            float* op = g_fkv_po + (size_t)pidx * kHD + lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) op[j] = o_tot[j];
        }
    }
}

__global__ void k_n2_fkv_merge(uint16_t* __restrict__ out_bf16, int T) {
    int qh = blockIdx.x; /* 0..23 */
    int m  = blockIdx.y; /* 0..T-1 */
    if (qh >= kNH || m >= T) return;
    int lane = threadIdx.x; /* 0..31 */

    float m_tot = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < kFkvNS; ++sp) {
        int pidx = (qh * kFkvNS + sp) * 8 + m;
        if (g_fkv_pl[pidx] > 0.0f) m_tot = fmaxf(m_tot, g_fkv_pm[pidx]);
    }
    float l_tot = 0.0f;
    float o_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int sp = 0; sp < kFkvNS; ++sp) {
        int pidx = (qh * kFkvNS + sp) * 8 + m;
        float ls = g_fkv_pl[pidx];
        if (ls > 0.0f) {
            float ew = exp2f(g_fkv_pm[pidx] - m_tot);
            l_tot += ls * ew;
            const float* op = g_fkv_po + (size_t)pidx * kHD + lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) o_tot[j] = fmaf(op[j], ew, o_tot[j]);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint16_t* dst = out_bf16 + (size_t)m * 3072 + qh * 128 + lane * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = f32_to_bf16(o_tot[j] * inv_l);
}

} // namespace

extern "C" {

int n2_fkv_store_seal(const RadArgs* a, RadStream s) {
    /* opd: 0=k(bf16), 1=v(bf16), 2=cu_seqlens, 3=positions, 4=state_idx,
     *      5=k_sink, 6=v_sink, 7=k_tail, 8=v_tail,
     *      9=k_pay, 10=v_pay, 11=tok_sc, 12=blk_stats, 13=sealed_n */
    int T = (int)a->t[0].shape[0];
    int n_seq = (int)a->t[4].shape[0];
    if (T <= 0 || n_seq <= 0) return RAD_OK;
    int fl = (int)n2_param_i(a, "layer", 0);
    int max_blks = (int)n2_param_i(a, "max_blks", 2048);
    uint32_t pass_seed = (uint32_t)(fl + 1) * 0x13579BDFu;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);

    int tot = T * 1024;
    k_n2_fkv_store<<<(tot + 255) / 256, 256, 0, st>>>(
        static_cast<const uint16_t*>(a->t[0].data),
        static_cast<const uint16_t*>(a->t[1].data),
        static_cast<const int32_t*>(a->t[2].data),
        static_cast<const int32_t*>(a->t[3].data),
        static_cast<const int32_t*>(a->t[4].data),
        static_cast<uint16_t*>(a->t[5].data),
        static_cast<uint16_t*>(a->t[6].data),
        static_cast<uint16_t*>(a->t[7].data),
        static_cast<uint16_t*>(a->t[8].data),
        static_cast<int32_t*>(a->t[13].data),
        fl, n_seq, T);

    k_n2_fkv_seal<<<dim3(8, n_seq), dim3(32), 0, st>>>(
        static_cast<const int32_t*>(a->t[2].data),
        static_cast<const int32_t*>(a->t[3].data),
        static_cast<const int32_t*>(a->t[4].data),
        static_cast<const uint16_t*>(a->t[7].data),
        static_cast<const uint16_t*>(a->t[8].data),
        static_cast<uint8_t*>(a->t[9].data),
        static_cast<uint8_t*>(a->t[10].data),
        static_cast<uint16_t*>(a->t[11].data),
        static_cast<uint16_t*>(a->t[12].data),
        static_cast<int32_t*>(a->t[13].data),
        fl, n_seq, max_blks, pass_seed);
    return RAD_OK;
}

int n2_fkv_attn(const RadArgs* a, RadStream s) {
    /* opd: 0=q(bf16), 1=r(bf16), 2=rel_proj(f32), 3=sink(bf16),
     *      4=cu_seqlens, 5=positions, 6=state_idx,
     *      7=k_sink, 8=v_sink, 9=k_tail, 10=v_tail,
     *      11=k_pay, 12=v_pay, 13=tok_sc, 14=blk_stats, 15=sealed_n, 16=out(bf16) */
    int T = (int)a->t[0].shape[0];
    int n_seq = (int)a->t[6].shape[0];
    if (T <= 0 || n_seq <= 0) return RAD_OK;
    int fl = (int)n2_param_i(a, "layer", 0);
    int max_blks = (int)n2_param_i(a, "max_blks", 2048);
    uint32_t pass_seed = (uint32_t)(fl + 1) * 0x13579BDFu;
    hipStream_t st = reinterpret_cast<hipStream_t>(s);

    if (n_seq == 1 && T <= 8) {
        for (int t_off = 0; t_off < T; t_off += kFkvTQ) {
            k_n2_fkv_attn_mq<<<dim3(kNH, kFkvNS), dim3(128), 0, st>>>(
                static_cast<const uint16_t*>(a->t[0].data),
                static_cast<const uint16_t*>(a->t[1].data),
                static_cast<const uint16_t*>(a->t[2].data),
                static_cast<const uint16_t*>(a->t[3].data),
                static_cast<const int32_t*>(a->t[5].data),
                static_cast<const int32_t*>(a->t[6].data),
                static_cast<const uint16_t*>(a->t[7].data),
                static_cast<const uint16_t*>(a->t[8].data),
                static_cast<const uint16_t*>(a->t[9].data),
                static_cast<const uint16_t*>(a->t[10].data),
                static_cast<const uint8_t*>(a->t[11].data),
                static_cast<const uint8_t*>(a->t[12].data),
                static_cast<const uint16_t*>(a->t[13].data),
                static_cast<const uint16_t*>(a->t[14].data),
                static_cast<const int32_t*>(a->t[15].data),
                static_cast<uint16_t*>(a->t[16].data),
                fl, T, max_blks, pass_seed, t_off);
        }
        k_n2_fkv_merge<<<dim3(kNH, T), dim3(32), 0, st>>>(
            static_cast<uint16_t*>(a->t[16].data), T);
    } else {
        k_n2_fkv_attn<<<dim3(8, T), dim3(128), 0, st>>>(
            static_cast<const uint16_t*>(a->t[0].data),
            static_cast<const uint16_t*>(a->t[1].data),
            static_cast<const uint16_t*>(a->t[2].data),
            static_cast<const uint16_t*>(a->t[3].data),
            static_cast<const int32_t*>(a->t[4].data),
            static_cast<const int32_t*>(a->t[5].data),
            static_cast<const int32_t*>(a->t[6].data),
            static_cast<const uint16_t*>(a->t[7].data),
            static_cast<const uint16_t*>(a->t[8].data),
            static_cast<const uint16_t*>(a->t[9].data),
            static_cast<const uint16_t*>(a->t[10].data),
            static_cast<const uint8_t*>(a->t[11].data),
            static_cast<const uint8_t*>(a->t[12].data),
            static_cast<const uint16_t*>(a->t[13].data),
            static_cast<const uint16_t*>(a->t[14].data),
            static_cast<const int32_t*>(a->t[15].data),
            static_cast<uint16_t*>(a->t[16].data),
            fl, n_seq, T, max_blks, pass_seed);
    }
    return RAD_OK;
}

} // extern "C"
