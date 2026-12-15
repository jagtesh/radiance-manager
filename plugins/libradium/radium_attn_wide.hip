/* radium_attn_wide.hip -- fast bidirectional BF16 dense attention at head_dim=384 (VAE mid-block).
 *
 * Replaces libr4d's attn_dense_h384_bf16 (16 queries/workgroup, serial 16-thread softmax, uncached
 * K/V global reads) with a 64-query x 32-key FlashAttention kernel (8 waves = 256 threads):
 *   - 4x fewer K/V global reads per head than libr4d's 16-query block;
 *   - K and transposed V (via global_load_tr_b128) staged in LDS (phased inside 64 KiB LDS);
 *   - Head split DSPLIT=2 (192 dims per wave) across paired waves so Q/accumulators fit registers
 *     cleanly without spills;
 *   - Parallel online softmax across all query rows in the workgroup, FP32 accumulation, lazy
 *     exponent rescaling (GROW=60.0f for BF16), and single RTNE BF16 rounding on output.
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "rad_abi.h"
#include "rad_plugin.h"

namespace radium_attn_wide {

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef short  v8s  __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

constexpr int HD     = 384;
constexpr int DSPLIT = 2;
constexpr int NQB    = 4;
constexpr int TILE   = 32;
constexpr int NWARPS = NQB * DSPLIT;       /* 8 waves = 256 threads */
constexpr int NTHR   = NWARPS * 32;
constexpr int BQ     = NQB * 16;           /* 64 queries per workgroup */
constexpr int HDP    = HD / DSPLIT;        /* 192 dims per wave */
constexpr int NKS    = HDP / 16;           /* 12 WMMA steps along K */
constexpr int MT     = TILE / 16;          /* 2 16-key blocks per tile */
constexpr int KSTR   = HD + 8;             /* 392 shorts = 784 B (padded to avoid bank conflicts) */
constexpr int VSTR   = TILE + 8;           /* 40 shorts = 80 B */
constexpr float kGrow = 60.0f;             /* 2^60 * max_tile stays well inside BF16/FP32 */

__device__ __forceinline__ float bf2f(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ v8bf mk_bf16(u32x4 u) {
    return __builtin_bit_cast(v8bf, u);
}

__device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ v8s load_tr_b128(const void* p) {
    return __builtin_amdgcn_global_load_tr_b128_v8i16(
        (__attribute__((address_space(1))) v8s*)const_cast<void*>(p));
}

__device__ __forceinline__ float swap16(float x) {
    return __builtin_bit_cast(float, (uint32_t)__builtin_amdgcn_permlanex16(
        (int)__builtin_bit_cast(uint32_t, x), (int)__builtin_bit_cast(uint32_t, x),
        0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ int wave_any(bool c) {
    return __builtin_amdgcn_ballot_w32(c) != 0;
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void sched_barrier() {
    __builtin_amdgcn_sched_barrier(0);
}

union LdsWide384 {
    struct {
        __align__(16) uint16_t sK[TILE * KSTR];           /* 32 * 392 * 2 = 25,088 B */
        __align__(16) float    sX[NWARPS * MT * 32 * 8];  /* 8 * 2 * 32 * 8 * 4 = 16,384 B (41,472 B) */
    } p1;
    __align__(16) uint16_t sV[HD * VSTR];                 /* 384 * 40 * 2 = 30,720 B */
};

__global__ __launch_bounds__(NTHR)
void radium_attn_h384_kernel(const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
                             const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
                             const int* __restrict__ cu, int num_seqs, float scale, int q_ld,
                             int k_ld, int v_ld, int o_ld, int total) {
    __shared__ LdsWide384 lds;

    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = lane & 15, h = lane >> 4;
    const int dp  = warp & 1;
    const int qbi = warp >> 1;
    const int head = (int)blockIdx.y;

    int seq = -1, q0 = 0;
    for (int s = 0, b = (int)blockIdx.x; s < num_seqs; ++s) {
        const int first = cu[s], end = cu[s + 1];
        if (first < 0 || end < first || end > total) return;
        const int nb = (end - first + BQ - 1) / BQ;
        if (b < nb) { seq = s; q0 = b * BQ; break; }
        b -= nb;
    }
    if (seq < 0) return;

    const int s0 = cu[seq], slen = cu[seq + 1] - s0;
    if (slen <= 0 || q0 >= slen) return;

    const float mul = scale * 1.44269504089f;
    const int qpos = q0 + qbi * 16 + c;
    const bool live = qpos < slen;

    v8bf qf[NKS];
    {
        const int qrow = live ? qpos : slen - 1;
        const uint16_t* qp = gq + (long)(s0 + qrow) * q_ld + (long)head * HD + dp * HDP;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            qf[t] = mk_bf16(*(const u32x4*)(qp + 16 * t + 8 * h));
        }
    }

    float m_ref = -INFINITY, soff = 0.0f, l_i = 0.0f;
    v8f acc[NKS];
    #pragma unroll
    for (int t = 0; t < NKS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int DG     = HD / 8;        /* 48 dim-groups of 8 elements */
    constexpr int KGRP   = TILE / 8;      /* 8 key-groups of 8 keys */
    constexpr int KITEMS = TILE * DG;     /* 3072 uint4 chunks */
    constexpr int KP     = KITEMS / NTHR; /* 12 */
    constexpr int NTR    = KGRP * DG;     /* 384 transposed V chunks */
    constexpr int LGRP   = NTHR / 8;      /* 32 groups of 8 lanes */
    constexpr int VP     = NTR / LGRP;    /* 12 */
    const int vj = tid & 7, lgi = tid >> 3;

    const uint16_t* kbase = gk + (long)head * HD;
    const uint16_t* vbase = gv + (long)head * HD;

    const int ntiles = (slen + TILE - 1) / TILE;
    for (int ti = 0; ti < ntiles; ++ti) {
        const int k0 = ti * TILE;
        const bool mask = (k0 + TILE > slen);

        u32x4 kr[KP];
        #pragma unroll
        for (int p = 0; p < KP; ++p) {
            const int i = tid + p * NTHR;
            const int key = i / DG, gg = i % DG;
            const int kk = (k0 + key < slen) ? (k0 + key) : (slen - 1);
            kr[p] = *(const u32x4*)(kbase + (long)(s0 + kk) * k_ld + gg * 8);
        }
        if (ti > 0) lds_barrier();
        #pragma unroll
        for (int p = 0; p < KP; ++p) {
            const int i = tid + p * NTHR;
            *(u32x4*)&lds.p1.sK[(i / DG) * KSTR + (i % DG) * 8] = kr[p];
        }
        lds_barrier();

        /* Phase 1: Q @ K^T across all 16-key sub-tiles with a single sX reduction barrier. */
        float sc[MT][8];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
            const uint16_t* krow = &lds.p1.sK[(mt * 16 + c) * KSTR + dp * HDP] + 8 * h;
            #pragma unroll
            for (int t0 = 0; t0 < NKS; t0 += 4) {
                v8bf kf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    kf[j] = mk_bf16(*(const u32x4*)(krow + 16 * (t0 + j)));
                sched_barrier();
                #pragma unroll
                for (int j = 0; j < 4; ++j) s = wmma_bf16(kf[j], qf[t0 + j], s);
            }
            float* mine = &lds.p1.sX[((warp * MT + mt) * 32 + lane) * 8];
            *(float4*)mine       = make_float4(s[0], s[1], s[2], s[3]);
            *(float4*)(mine + 4) = make_float4(s[4], s[5], s[6], s[7]);
            #pragma unroll
            for (int e = 0; e < 8; ++e) sc[mt][e] = s[e];
        }
        lds_barrier();
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float* theirs = &lds.p1.sX[(((warp ^ 1) * MT + mt) * 32 + lane) * 8];
            const float4 a = *(const float4*)theirs, b = *(const float4*)(theirs + 4);
            sc[mt][0] = (sc[mt][0] + a.x) * mul;
            sc[mt][1] = (sc[mt][1] + a.y) * mul;
            sc[mt][2] = (sc[mt][2] + a.z) * mul;
            sc[mt][3] = (sc[mt][3] + a.w) * mul;
            sc[mt][4] = (sc[mt][4] + b.x) * mul;
            sc[mt][5] = (sc[mt][5] + b.y) * mul;
            sc[mt][6] = (sc[mt][6] + b.z) * mul;
            sc[mt][7] = (sc[mt][7] + b.w) * mul;
        }

        if (mask) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int kq0 = k0 + mt * 16 + 8 * h;
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (kq0 + e >= slen) sc[mt][e] = -INFINITY;
            }
        }

        /* Issue V global transposed loads now so they overlap with softmax & wait. */
        v8s vr[VP];
        #pragma unroll
        for (int r = 0; r < VP; ++r) {
            const int u = lgi + r * LGRP;
            const int kg = u % KGRP, dg = u / KGRP;
            const int kk0 = k0 + kg * 8 + vj;
            const int kk = (kk0 < slen) ? kk0 : (slen - 1);
            vr[r] = load_tr_b128(vbase + (long)(s0 + kk) * v_ld + dg * 8);
        }

        /* Online softmax across the full 32-key tile. */
        float smax = sc[0][0];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int e = 0; e < 8; ++e) smax = fmaxf(smax, sc[mt][e]);

        if (wave_any(smax > m_ref + kGrow)) {
            const float rmax = fmaxf(smax, swap16(smax));
            if (rmax > m_ref) {
                const float alpha = (m_ref > -INFINITY) ? ex2(m_ref - rmax) : 0.0f;
                #pragma unroll
                for (int t = 0; t < NKS; ++t)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[t][e] *= alpha;
                l_i *= alpha;
                m_ref = rmax;
                soff = -rmax;
            }
        }

        v8bf pw[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            u32x4 w;
            #pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const uint16_t p0 = f2bf(ex2(sc[mt][e] + soff));
                const uint16_t p1 = f2bf(ex2(sc[mt][e + 1] + soff));
                l_i += bf2f(p0) + bf2f(p1);
                w[e >> 1] = (uint32_t)p0 | ((uint32_t)p1 << 16);
            }
            pw[mt] = mk_bf16(w);
        }

        /* Phase 2: stage V^T into LDS (all waves finished reading sX/sK) and run P.V. */
        lds_barrier();
        #pragma unroll
        for (int r = 0; r < VP; ++r) {
            const int u = lgi + r * LGRP;
            const int kg = u % KGRP, dg = u / KGRP;
            *(v8s*)&lds.sV[(dg * 8 + vj) * VSTR + kg * 8] = vr[r];
        }
        lds_barrier();

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint16_t* vrow = &lds.sV[(dp * HDP + c) * VSTR + mt * 16] + 8 * h;
            #pragma unroll
            for (int t0 = 0; t0 < NKS; t0 += 4) {
                v8bf vf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    vf[j] = mk_bf16(*(const u32x4*)(vrow + (t0 + j) * 16 * VSTR));
                sched_barrier();
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[t0 + j] = wmma_bf16(vf[j], pw[mt], acc[t0 + j]);
            }
        }
    }

    if (!live) return;
    const float ls = l_i + swap16(l_i);
    const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    uint16_t* op = go + (long)(s0 + qpos) * o_ld + (long)head * HD + dp * HDP;
    #pragma unroll
    for (int t = 0; t < NKS; ++t) {
        u32x4 tw;
        #pragma unroll
        for (int e = 0; e < 8; e += 2)
            tw[e >> 1] = (uint32_t)f2bf(acc[t][e] * inv)
                       | ((uint32_t)f2bf(acc[t][e + 1] * inv) << 16);
        *(u32x4*)(op + 16 * t + 8 * h) = tw;
    }
}

static long long rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel <= 0 || nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    if (trail != n) return -1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static bool head_rows(const RadTensor* t, long long head_dim, long long* n_tok,
                      long long* n_head, long long* ld) {
    if (!t || t->rank < 2) return false;
    long long width = 1;
    for (uint32_t i = 1; i < t->rank; ++i) width *= t->shape[i];
    if (width <= 0 || width % head_dim) return false;
    *n_head = width / head_dim;
    *ld = rows_pitch(t, width, n_tok);
    return *ld >= 0;
}

static double arg_f64_or(const RadArgs* a, const char* key, double dflt) {
    if (!a || !key) return dflt;
    const RadParam* f = rad_param_find(a->p, a->n_p, key);
    if (!f) return dflt;
    if (f->kind == RAD_P_F64) return f->dval;
    if (f->kind == RAD_P_INT) return (double)f->ival;
    return dflt;
}

}  // namespace radium_attn_wide

extern "C" int radium_attn_dense_h384(const RadArgs* a, RadStream stream) {
    using namespace radium_attn_wide;
    const RadTensor* q  = rad_arg_in(a, 0);
    const RadTensor* k  = rad_arg_in(a, 1);
    const RadTensor* v  = rad_arg_in(a, 2);
    const RadTensor* cu = rad_arg_in(a, 3);
    const RadTensor* o  = rad_arg_in(a, 4);
    if (!q || !k || !v || !cu || !o) return RAD_E_INVAL;
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        o->dtype != RAD_BF16 || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;
    const char* dt = rad_args_gets(a, "dtype");
    if (dt && rad_dtype_parse(dt) != RAD_BF16) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(cu) || cu->rank != 1 || cu->shape[0] < 2) return RAD_E_SHAPE;
    if (rad_args_geti_or(a, "head_dim", 0) != HD ||
        rad_args_geti_or(a, "gqa", 1) != 1 ||
        rad_args_geti_or(a, "causal", 0) != 0 ||
        rad_args_geti_or(a, "window", 0) != 0 ||
        rad_args_geti_or(a, "window_right", 0) != 0 ||
        rad_args_geti_or(a, "block", 0) != 0 ||
        rad_args_geti_or(a, "cu_div", 1) != 1)
        return RAD_E_UNSUPPORTED;

    long long total = 0, nh = 0, q_ld = 0, tk = 0, hk = 0, k_ld = 0;
    long long tv = 0, hv = 0, v_ld = 0, to = 0, ho = 0, o_ld = 0;
    if (!head_rows(q, HD, &total, &nh, &q_ld) ||
        !head_rows(k, HD, &tk, &hk, &k_ld) ||
        !head_rows(v, HD, &tv, &hv, &v_ld) ||
        !head_rows(o, HD, &to, &ho, &o_ld))
        return RAD_E_STRIDE;
    if (hk != nh || hv != nh || ho != nh) return RAD_E_SHAPE;
    if (total <= 0 || tk < total || tv < total || to < total) return RAD_E_SHAPE;
    if ((q_ld | k_ld | v_ld | o_ld) & 7 ||
        !rad_ptr_aligned(q->data, 16) || !rad_ptr_aligned(k->data, 16) ||
        !rad_ptr_aligned(v->data, 16) || !rad_ptr_aligned(o->data, 16))
        return RAD_E_STRIDE;
    if (total > INT32_MAX - BQ || nh > 65535 || q_ld > INT32_MAX || k_ld > INT32_MAX ||
        v_ld > INT32_MAX || o_ld > INT32_MAX ||
        cu->shape[0] > INT32_MAX - (total + BQ - 1) / BQ)
        return RAD_E_SHAPE;

    const int num_seqs = (int)(cu->shape[0] - 1);
    const float scale = (float)arg_f64_or(a, "scale", 1.0 / std::sqrt((double)HD));
    const dim3 grid((unsigned)((total + BQ - 1) / BQ + num_seqs), (unsigned)nh);
    radium_attn_h384_kernel<<<grid, dim3(NTHR), 0, (hipStream_t)stream>>>(
        (const uint16_t*)q->data, (const uint16_t*)k->data, (const uint16_t*)v->data,
        (uint16_t*)o->data, (const int*)cu->data, num_seqs, scale,
        (int)q_ld, (int)k_ld, (int)v_ld, (int)o_ld, (int)total);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
