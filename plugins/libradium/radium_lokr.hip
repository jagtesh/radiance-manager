/* radium_lokr.hip -- the exact path of a generator's full-factor LoKr (core/lora/lokr.cpp):
 *
 *     lora_shrink_offset   t[m, j] = sum_k x(m, k) * A[s, j, k], the activation's scale read at
 *                          group (k + group_offset) / group: a W1 column's slice of the row
 *                          starts inside a scale group when W2's width is not whole groups
 *     lokr_mix             y[m, i C + c] += sum_j w1[s, i, j] t[m, j C + c]
 *
 * Copied from radium's libr4d (r4d_lora_bf16.hip, the shrink half and lokr_mix) so that its bytes
 * are radium's: the shrink kernels are upstream libr4d's lora_shrink rows with the offset added
 * to the scale index, nothing else. The expand half is not here; upstream libr4d serves it.
 * Every multiply-add rounds twice (-ffp-contract=off, rad_add_plugin).
 */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "rad_abi.h"
#include "rad_plugin.h"

#define R4D_KNAME(...) __VA_ARGS__
#define R4D_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)

namespace radium_lokr {

/* What `a` holds; a template argument so the decode is chosen once per launch, not per element. */
enum { kBF16 = 0, kF16 = 1, kF32 = 2, kE4M3 = 3, kE5M2 = 4, kI8 = 5 };

struct ShrinkArgs {
    const void*     a;    long long a_rs, a_cs;        /* element strides of `a` */
    const float*    as;   long long s_rs, s_cs;        /* null: no scale stream */
    const int32_t*  slot; long long slot_st;
    const uint16_t* la;   long long la_s0, la_s1, la_s2;
    float*          t;    long long t_rs, t_cs;
    int             K, group, group_offset, R, S;
};


/* ------------------------------------------------------- the ABI's conversions, on the device */
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((unsigned)h << 16); }

__device__ __forceinline__ uint16_t f2bf(float f) {           /* rad_f32_to_bf16 */
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ inline float f16_to_f32(uint16_t h) {             /* rad_f16_to_f32 */
    const unsigned s = (unsigned)(h >> 15) << 31;
    const unsigned e = ((unsigned)h >> 10) & 0x1fu;
    unsigned m = (unsigned)h & 0x3ffu, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((unsigned)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return __uint_as_float(u);
}

__device__ inline uint16_t f32_to_f16(float f) {             /* rad_f32_to_f16 */
    const unsigned u = __float_as_uint(f);
    const unsigned s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u)
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x47800000u) return (uint16_t)(s | 0x7c00u);
    if (a < 0x33000000u) return (uint16_t)s;
    const int e = (int)(a >> 23) - 127;
    unsigned m = a & 0x7fffffu;
    if (e < -14) {
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const unsigned lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        unsigned q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    unsigned q = m >> 13, he = (unsigned)(e + 15);
    const unsigned lo = m & 0x1fffu;
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }
    if (he >= 0x1fu) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | (he << 10) | q);
}

__device__ inline float e4m3_to_f32(uint8_t b) {             /* rad_fp8e4m3_to_f32 */
    const unsigned s = (unsigned)(b >> 7) << 31;
    const unsigned e = ((unsigned)b >> 3) & 0xfu;
    unsigned m = (unsigned)b & 0x7u, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | ((unsigned)(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return __uint_as_float(u);
}

template <int ADT>
__device__ __forceinline__ float ld_act(const void* p, long long i) {
    if (ADT == kBF16) return bf2f(((const uint16_t*)p)[i]);
    if (ADT == kF16)  return f16_to_f32(((const uint16_t*)p)[i]);
    if (ADT == kF32)  return ((const float*)p)[i];
    if (ADT == kE4M3) return e4m3_to_f32(((const uint8_t*)p)[i]);
    if (ADT == kE5M2) return f16_to_f32((uint16_t)((unsigned)((const uint8_t*)p)[i] << 8));
    return (float)((const int8_t*)p)[i];
}

/* The sum of a wave's 32 values, the same on every lane and in a fixed order: an xor butterfly over
 * ds_bpermute. Each step adds the same two values on both partners (a + b == b + a), so the lanes
 * never drift apart and no lane's answer depends on the schedule. */
__device__ __forceinline__ float wave_sum(float v, int lane) {
    for (int off = 16; off >= 1; off >>= 1) {
        const int o = __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, __float_as_int(v));
        v = v + __int_as_float(o);
    }
    return v;
}

/* ---------------------------------------------------------------- the kernels */

/* One block a row, eight waves; wave w owns columns j = w, w + 8, ... The x row is re-read per
 * column from cache rather than staged: K reaches 17408, past what LDS holds as f32. */
template <int ADT>
__global__ __launch_bounds__(256) void lora_shrink_kernel(ShrinkArgs A) {
    const long long m = blockIdx.x;
    const int s = A.slot[m * A.slot_st];
    if (s < 0 || s >= A.S) return;                   /* a base row: no t written */
    const int lane = (int)(threadIdx.x & 31u), wave = (int)(threadIdx.x >> 5);
    const long long x0 = m * A.a_rs, s0 = m * A.s_rs;
    for (int j = wave; j < A.R; j += 8) {
        const uint16_t* arow = A.la + (long long)s * A.la_s0 + (long long)j * A.la_s1;
        float acc = 0.0f;
        for (int k = lane; k < A.K; k += 32) {
            float x = ld_act<ADT>(A.a, x0 + (long long)k * A.a_cs);
            if (A.as) x = x * A.as[s0 + ((long long)k + A.group_offset) / A.group * A.s_cs];
            acc += x * bf2f(arow[(long long)k * A.la_s2]);
        }
        acc = wave_sum(acc, lane);
        if (lane == 0) A.t[m * A.t_rs + (long long)j * A.t_cs] = acc;
    }
}

/* ================================================================ the tiled rows */

typedef short    lr_v8s __attribute__((ext_vector_type(8)));    /* 8 bf16, as the WMMA takes them */
typedef float    lr_v8f __attribute__((ext_vector_type(8)));
typedef unsigned lr_v4u __attribute__((ext_vector_type(4)));    /* 16 codes */

enum {
    kShMT = 16,            /* shrink: rows a tile -- the WMMA's N side */
    kShJT = 16,            /* shrink: columns j a tile -- the WMMA's M side */
    kShStep = 32,          /* k a step: two WMMAs, 16 contiguous k a lane */
    kShWaves = 4,
    kShThreads = kShWaves * 32,
    kShU = 4,              /* steps a wave keeps in flight */
    kShSplitMin = 16,      /* no K split leaves a block fewer than 16 steps (512 k) */
    kShFill = 24,          /* the blocks one row tile is spread over, j tiles x K splits */
    kExMT = 32,            /* expand: rows a tile, four a wave */
    kExNT = 128,           /* expand: columns a tile, four a lane */
    kExJC = 32,            /* expand: j a staged slab */
    kExThreads = 256,
    kZMax = 16,            /* the passes of one tile spread over at most this many blocks */
    kZGrid = 256,          /* ... and only while the grid is smaller than this */
    kMmMT = 128,           /* expand_mm: rows a tile, 32 a wave */
    kMmNT = 256,           /* expand_mm: columns a tile, 128 a wave */
    kMmJC = 32,            /* expand_mm: j a staged step */
    kMmWaves = 8,          /* 4 (rows) x 2 (columns) over the tile */
    kMmThreads = kMmWaves * 32,
};

struct ShrinkTArgs {
    ShrinkArgs b;
    float*     part;       /* [ks][M][R] split partials, the op's scratch; null when ks == 1 */
    unsigned*  ctr;        /* arrival counters, one a (row tile, j tile, z); null when ks == 1 */
    int        M, jt, ks, spb, nsteps, Z;
};

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

/* The tile's distinct adapter slots, ascending; -1 entries are base rows. One thread, sixteen or
 * thirty-two values: an insertion sort is the whole cost. */
__device__ inline int distinct_slots(const int* s, int* out, int n) {
    int k = 0;
    for (int i = 0; i < n; ++i) {
        const int v = s[i];
        if (v < 0) continue;
        int p = 0;
        while (p < k && out[p] < v) ++p;
        if (p < k && out[p] == v) continue;
        for (int q = k; q > p; --q) out[q] = out[q - 1];
        out[p] = v;
        ++k;
    }
    return k;
}

/* A code as the bf16 that holds it exactly: E4M3 (3 mantissa bits, exponents 2^-9..2^8), E5M2 (2,
 * 2^-16..2^15) and i8 (|v| <= 128, eight significant bits) all fit bf16's 8-bit significand and
 * exponent. Bit for bit the upper half of the ABI's f32 decode above (e4m3_to_f32, f16_to_f32 of
 * the E5M2 byte, the i8 value), NaN payloads included; tests/r4d_emu walks every code. */
template <int ADT>
__device__ __forceinline__ uint16_t code_bf16(unsigned b) {
    if (ADT == kE4M3) {
        const unsigned s = (b & 0x80u) << 8, e = (b >> 3) & 0xfu, m = b & 7u;
        if (e == 0u) return (uint16_t)(s | (__float_as_uint((float)m * 0.001953125f) >> 16));
        if (e == 0xfu && m == 7u) return (uint16_t)(s | 0x7fc0u);
        return (uint16_t)(s | ((e + 120u) << 7) | (m << 4));
    }
    if (ADT == kE5M2) {
        const unsigned s = (b & 0x80u) << 8, e = (b >> 2) & 0x1fu, m = b & 3u;
        if (e == 0u) return (uint16_t)(s | (__float_as_uint((float)m * 1.52587890625e-05f) >> 16));
        if (e == 0x1fu) return (uint16_t)(s | 0x7f80u | (m << 5));
        return (uint16_t)(s | ((e + 112u) << 7) | (m << 5));
    }
    return (uint16_t)(__float_as_uint((float)(int8_t)(uint8_t)b) >> 16);
}

/* Sixteen bf16 of a pool row from k on, as two WMMA fragments; zeros past K and for a lane that is
 * off (j >= R). Zeros and not whatever follows: the next row's values times a zero x could be a
 * NaN times zero. V: the row is dense and 16-byte aligned, so two 16-byte loads. */
template <bool V>
__device__ __forceinline__ void ld_pool16(const uint16_t* p, int k, int K, long long cs, bool on,
                                          lr_v8s* f) {
    f[0] = (lr_v8s)(short)0;
    f[1] = (lr_v8s)(short)0;
    if (!on) return;
    if (V && k + 16 <= K) {
        f[0] = *(const lr_v8s*)(p + k);
        f[1] = *(const lr_v8s*)(p + k + 8);
        return;
    }
    for (int e = 0; e < 16; ++e)
        if (k + e < K) f[e >> 3][e & 7] = (short)p[(long long)(k + e) * cs];
}

/* Sixteen activation elements of a row from k on, as bf16 fragments: bf16 as it is, a code as the
 * bf16 that holds it. Off (the row is another slot's, or past M): zeros, and nothing is read. */
template <int ADT, bool V>
__device__ __forceinline__ void ld_act16(const void* a, long long row, int k, int K, long long cs,
                                         bool on, lr_v8s* f) {
    f[0] = (lr_v8s)(short)0;
    f[1] = (lr_v8s)(short)0;
    if (!on) return;
    if (ADT == kBF16) {
        ld_pool16<V>((const uint16_t*)a + row, k, K, cs, true, f);
        return;
    }
    const uint8_t* p = (const uint8_t*)a + row;
    if (V && k + 16 <= K) {
        const lr_v4u q = *(const lr_v4u*)(p + k);
        for (int e = 0; e < 16; ++e)
            f[e >> 3][e & 7] = (short)code_bf16<ADT>((q[e >> 2] >> (8 * (e & 3))) & 0xffu);
        return;
    }
    for (int e = 0; e < 16; ++e)
        if (k + e < K) f[e >> 3][e & 7] = (short)code_bf16<ADT>(p[(long long)(k + e) * cs]);
}

__device__ __forceinline__ lr_v8f wmma_bf16(lr_v8s a, lr_v8s b, lr_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

/* Shrink, one block a (j tile x K split, row tile, z), 4 waves. The pool fragment is the WMMA's A
 * operand (16 j x 16 k) and the x fragment its B (16 k x 16 rows), so lane l's eight outputs are
 * row l % 16 at j = 8 (l / 16) .. +7: one row, one group scale a lane. A lane holds 16 contiguous
 * k of its row in both operands, the first 8 in the step's first WMMA and the next 8 in its
 * second; any assignment of k to WMMA positions is a sum of the same products, and this one is
 * fixed. Per element the order is, all of it a function of K, R and the group alone:
 *
 *   wave w:  acc = 0; for its steps i ascending (i = w, w + 4, ... of the block's run)
 *              bf16:  acc = wmma(A1, X1, wmma(A0, X0, acc))
 *              coded: acc = acc + scale(m, group of i) * wmma(A1, X1, wmma(A0, X0, 0))
 *   block:   v = ((w0 + w1) + w2) + w3
 *   t:       v of the single block, or ((p0 + p1) + ...) + p[ks-1] over the K splits
 *
 * x of a row that is not in the pass is a zero fragment and its column of the WMMA is never
 * stored; a WMMA's output column depends on that column of B alone, so it cannot reach the rows
 * that are stored. */
template <int ADT, bool VX, bool VA>
__global__ __launch_bounds__(kShThreads) void lora_shrink_wmma_kernel(ShrinkTArgs T) {
    __shared__ float red[kShWaves][kShJT * kShMT];      /* [wave][j][m] */
    __shared__ int sh_slot[kShMT], sh_list[kShMT];
    __shared__ int sh_n;
    __shared__ unsigned sh_arr;
    const ShrinkArgs& A = T.b;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int jt = (int)blockIdx.x / T.ks, ks = (int)blockIdx.x - jt * T.ks;
    const int m0 = (int)blockIdx.y * kShMT, z = (int)blockIdx.z;

    /* The tile's slots, read by every wave, so a tile of base rows leaves here: no barrier, no
     * operand load. */
    int my = -1;
    if (lane < kShMT && m0 + lane < T.M) {
        const int s = A.slot[(long long)(m0 + lane) * A.slot_st];
        if (s >= 0 && s < A.S) my = s;
    }
    if (__builtin_amdgcn_ballot_w32(my >= 0) == 0u) return;
    if (wave == 0 && lane < kShMT) sh_slot[lane] = my;
    __syncthreads();
    if (tid == 0) sh_n = distinct_slots(sh_slot, sh_list, kShMT);
    __syncthreads();
    const int npass = sh_n;
    if (z >= npass) return;

    const int st0 = ks * T.spb, st1 = imin(st0 + T.spb, T.nsteps);
    const int j = jt * kShJT + col;                    /* this lane's pool row */
    const bool aon = j < A.R;
    const long long xrow = (long long)(m0 + col) * A.a_rs;
    const long long srow = (long long)(m0 + col) * A.s_rs;
    for (int p = z; p < npass; p += T.Z) {
        const int s = sh_list[p];
        const bool xon = sh_slot[col] == s;            /* this lane's row is in the pass */
        const uint16_t* ap = A.la + (long long)s * A.la_s0 + (long long)j * A.la_s1;
        lr_v8f acc = (lr_v8f)(0.0f);
        for (int st = st0 + wave; st < st1; st += kShWaves * kShU) {
            lr_v8s af[kShU][2], xf[kShU][2];
            float sc[kShU];
#pragma unroll
            for (int u = 0; u < kShU; ++u) {
                const int su = st + u * kShWaves;
                const bool in = su < st1;
                const int k = su * kShStep + half * 16;
                ld_pool16<VA>(ap, k, A.K, A.la_s2, aon && in, af[u]);
                ld_act16<ADT, VX>(A.a, xrow, k, A.K, A.a_cs, xon && in, xf[u]);
                sc[u] = 0.0f;
                if (ADT != kBF16 && xon && in)
                    sc[u] = A.as[srow + ((long long)su * kShStep + A.group_offset) / A.group * A.s_cs];
            }
#pragma unroll
            for (int u = 0; u < kShU; ++u) {
                if (st + u * kShWaves >= st1) break;   /* wave-uniform */
                if (ADT == kBF16) {
                    acc = wmma_bf16(af[u][0], xf[u][0], acc);
                    acc = wmma_bf16(af[u][1], xf[u][1], acc);
                } else {
                    lr_v8f d = wmma_bf16(af[u][0], xf[u][0], (lr_v8f)(0.0f));
                    d = wmma_bf16(af[u][1], xf[u][1], d);
                    acc = acc + d * sc[u];
                }
            }
        }
        for (int e = 0; e < 8; ++e) red[wave][(half * 8 + e) * kShMT + col] = acc[e];
        __syncthreads();
        for (int i = tid; i < kShJT * kShMT; i += kShThreads) {
            const int jj = i / kShMT, mm = i - jj * kShMT, jg = jt * kShJT + jj;
            float v = red[0][i];
            for (int w = 1; w < kShWaves; ++w) v = v + red[w][i];
            if (sh_slot[mm] != s || jg >= A.R) continue;
            if (T.ks == 1)
                A.t[(long long)(m0 + mm) * A.t_rs + (long long)jg * A.t_cs] = v;
            else
                T.part[((long long)ks * T.M + m0 + mm) * A.R + jg] = v;
        }
        __syncthreads();
    }
    if (T.ks == 1) return;

    /* The K split's sum, in the last block to arrive. Every thread's partial stores are fenced
     * before the arrival, and the counter is left zero for the next launch (launches are ordered:
     * the lora rows are not concurrent, and each lane's `t` keys its own counter block). */
    __threadfence();
    __syncthreads();
    const int cidx = ((int)blockIdx.y * T.jt + jt) * kZMax + z;
    if (tid == 0)
        sh_arr = __hip_atomic_fetch_add(&T.ctr[cidx], 1u, __ATOMIC_ACQ_REL,
                                        __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (sh_arr != (unsigned)(T.ks - 1)) return;
    if (tid == 0) T.ctr[cidx] = 0u;
    __threadfence();
    for (int i = tid; i < kShJT * kShMT; i += kShThreads) {
        const int jj = i / kShMT, mm = i - jj * kShMT, jg = jt * kShJT + jj;
        const int s = sh_slot[mm];
        if (s < 0 || jg >= A.R) continue;
        int r = 0;
        while (sh_list[r] != s) ++r;
        if (r % T.Z != z) continue;                    /* another block's pass */
        const long long o = (long long)(m0 + mm) * A.R + jg, pl = (long long)T.M * A.R;
        float v = T.part[o];
        for (int q = 1; q < T.ks; ++q) v = v + T.part[(long long)q * pl + o];
        A.t[(long long)(m0 + mm) * A.t_rs + (long long)jg * A.t_cs] = v;
    }
}

/* ---------------------------------------------------------------- operand reading (host) */

/* `t` read as [rows, cols]: the trailing axes that span `cols` must be one dense run, the leading
 * ones fold to rows, and the row stride is the axis just outside the run -- libref/ref_gemm.h's
 * row_stride, so a rank-3 [tokens, heads, width] activation and a column slice of a fused plane are
 * read the way the oracle reads them. False when no single (rows, row stride, column stride)
 * describes the tensor. */
static bool as_rows(const RadTensor* t, int64_t cols, int64_t* rows, int64_t* rs, int64_t* cs) {
    if (!t || t->rank < 1 || cols <= 0) return false;
    const int r = (int)t->rank;
    int i = r - 1;
    int64_t span = t->shape[i];
    while (span < cols && i > 0) {
        if (t->stride[i - 1] != t->stride[i] * t->shape[i]) return false;
        --i;
        span *= t->shape[i];
    }
    if (span != cols) return false;
    int64_t n = 1;
    for (int d = 0; d < i; ++d) n *= t->shape[d];
    for (int d = 0; d + 1 < i; ++d)
        if (t->shape[d + 1] > 1 && t->stride[d] != t->stride[d + 1] * t->shape[d + 1]) return false;
    *rows = n;
    *rs = i > 0 ? t->stride[i - 1] : cols;
    *cs = t->stride[r - 1];
    return true;
}

/* The per-row slot array: [M], or [M, 1] -- its length and element stride. */
static bool as_vec(const RadTensor* t, int64_t* n, int64_t* st) {
    if (!t) return false;
    if (t->rank == 1) { *n = t->shape[0]; *st = t->stride[0]; return true; }
    int64_t cs = 0;
    return as_rows(t, 1, n, st, &cs);
}

/* A pool [S, rows, cols]: its three strides; anything but rank 3 is read dense. */
static void pool3(const RadTensor* t, int64_t rows, int64_t cols, long long* s0, long long* s1,
                  long long* s2) {
    if (t->rank == 3) { *s0 = t->stride[0]; *s1 = t->stride[1]; *s2 = t->stride[2]; return; }
    *s0 = rows * cols; *s1 = cols; *s2 = 1;
}

/* libref/ref_gemm.h's grid_block: the power of two whose ceiling division gives `blocks`. */
static int64_t grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return (ext + b - 1) / b == blocks ? b : lo;
}

/* The dtype parameter is the tensor's own name (rad_dtype_name); a row resolved for one dtype and
 * handed another would compute the wrong decode, so a disagreement is refused, not followed. */
static bool dtype_agrees(const RadArgs* a, uint32_t dt) {
    const char* d = rad_args_gets(a, "dtype");
    return !d || rad_dtype_parse(d) == dt;
}

/* The scalar rows' launches, one per dtype instantiation: M blocks for shrink and M strips of 256
 * columns for expand, 256 threads each, whatever the slots hold. */
template <int ADT>
static void launch_shrink(const ShrinkArgs& P, int64_t blocks, RadStream stream) {
    (void)stream;                                 /* the host emulator's launch takes none */
    R4D_KLAUNCH(R4D_KNAME(lora_shrink_kernel<ADT>), dim3((unsigned)blocks), dim3(256),
                (hipStream_t)stream, P);
}

/* lora_shrink's operands, read and checked once for every row: on RAD_OK, `P` and `adt` describe
 * the launch over *M > 0 rows. Zero rows is refused, as every op refuses it (docs/OPS.md). */
static int shrink_operands(const RadArgs* a, ShrinkArgs* out, int* adt_out, int64_t* M_out, bool offset_mode = false) {
    *M_out = 0;
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *X = rad_arg_in(a, 0), *XS = rad_arg_in(a, 1), *SL = rad_arg_in(a, 2);
    const RadTensor *LA = rad_arg_in(a, 3), *T = rad_arg_in(a, 4);
    if (!X || !SL || !LA || !T) return RAD_E_INVAL;
    if (XS && XS->dtype == RAD_DT_INVALID) XS = nullptr;     /* absent, as libref */
    const int64_t K = rad_args_geti_or(a, "K", 0), R = rad_args_geti_or(a, "R", 0);
    const int64_t S = rad_args_geti_or(a, "S", 0);
    if (K <= 0 || K > 0x7fffffff || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20))
        return RAD_E_SHAPE;
    int adt;
    switch (X->dtype) {
        case RAD_BF16:   adt = kBF16; break;
        case RAD_F16:    adt = kF16;  break;
        case RAD_F32:    adt = kF32;  break;
        case RAD_F8E4M3: adt = kE4M3; break;
        case RAD_F8E5M2: adt = kE5M2; break;
        case RAD_I8:     adt = kI8;   break;
        default:         return RAD_E_DTYPE;
    }
    if (!dtype_agrees(a, X->dtype)) return RAD_E_DTYPE;
    if (adt >= kE4M3 && !XS) return RAD_E_INVAL;     /* a code without its scale has no value */
    if (LA->dtype != RAD_BF16 || T->dtype != RAD_F32 || SL->dtype != RAD_I32) return RAD_E_DTYPE;

    int64_t M = 0, t_rs = 0, t_cs = 0, xr = 0, x_rs = 0, x_cs = 0, sr = 0, sl_st = 0;
    if (!as_rows(T, R, &M, &t_rs, &t_cs)) return RAD_E_SHAPE;     /* the step's rows: t's view */
    if (M <= 0) return RAD_E_SHAPE;                               /* zero rows is not a call */
    const int64_t band = rad_args_geti_or(a, "M", 0);             /* libref's band_rows rule */
    if (band > 0 && M > band) return RAD_E_SHAPE;
    if (!as_rows(X, K, &xr, &x_rs, &x_cs) || xr < M) return RAD_E_SHAPE;
    if (!as_vec(SL, &sr, &sl_st) || sr < M) return RAD_E_SHAPE;
    if (rad_tensor_numel(LA) < S * R * K) return RAD_E_SHAPE;
    if (M > 0x7fffffff) return RAD_E_SHAPE;

    ShrinkArgs P{};
    P.a = X->data; P.a_rs = x_rs; P.a_cs = x_cs;
    if (XS) {
        if (offset_mode && XS->rank < 2) return RAD_E_SHAPE;
        /* gemm_nt_q's reading of the stream: [rows, groups] with its own strides, or a flat
         * [rows * groups]; the group is what the stream's extent implies. A grid with fewer rows
         * than the activation is a weight's block grid, never an activation's. */
        if (XS->dtype != RAD_F32) return RAD_E_DTYPE;
        int64_t groups = 0;
        if (XS->rank >= 2) {
            if (XS->shape[XS->rank - 2] < M) return RAD_E_SHAPE;
            groups = XS->shape[XS->rank - 1];
            P.s_rs = XS->stride[XS->rank - 2];
            P.s_cs = XS->stride[XS->rank - 1];
        } else {
            const int64_t nel = rad_tensor_numel(XS);
            if (nel < M) return RAD_E_SHAPE;
            groups = nel / M;
            P.s_rs = groups;
            P.s_cs = 1;
        }
        if (groups <= 0) return RAD_E_SHAPE;
        const int64_t requested_group = rad_args_geti_or(a, "group", 0);
        const int64_t offset = offset_mode ? rad_args_geti_or(a, "group_offset", -1) : 0;
        if (offset_mode && (requested_group <= 0 || requested_group > 0x7fffffff || offset < 0 || offset >= requested_group || K > 0x7fffffff - offset || groups < (K + offset - 1) / requested_group + 1)) return RAD_E_SHAPE;
        const int64_t group = offset_mode ? requested_group : grid_block(K, groups);
        const int64_t gp = rad_args_geti_or(a, "group", 0);         /* the grid, as libref */
        if (!offset_mode && gp > 0 && (K + gp - 1) / gp != (K + group - 1) / group) return RAD_E_SHAPE;
        P.group = (int)group;
        P.group_offset = (int)offset;
        P.as = (const float*)XS->data;
    }
    P.slot = (const int32_t*)SL->data; P.slot_st = sl_st;
    P.la = (const uint16_t*)LA->data;
    pool3(LA, R, K, &P.la_s0, &P.la_s1, &P.la_s2);
    P.t = (float*)T->data; P.t_rs = t_rs; P.t_cs = t_cs;
    P.K = (int)K; P.R = (int)R; P.S = (int)S;
    if (!P.as) {
        if (offset_mode) {
            const int64_t group = rad_args_geti_or(a, "group", 0), offset = rad_args_geti_or(a, "group_offset", -1);
            if (group <= 0 || group > 0x7fffffff || offset < 0 || offset >= group || K > 0x7fffffff - offset) return RAD_E_SHAPE;
        }
        P.group = (int)K;
    }
    *out = P;
    *adt_out = adt;
    *M_out = M;
    return RAD_OK;
}

static int shrink_scalar(const ShrinkArgs& P, int adt, int64_t M, RadStream stream) {
    switch (adt) {
        case kBF16: launch_shrink<kBF16>(P, M, stream); break;
        case kF16:  launch_shrink<kF16>(P, M, stream);  break;
        case kF32:  launch_shrink<kF32>(P, M, stream);  break;
        case kE4M3: launch_shrink<kE4M3>(P, M, stream); break;
        case kE5M2: launch_shrink<kE5M2>(P, M, stream); break;
        default:    launch_shrink<kI8>(P, M, stream);   break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ---------------------------------------------------------------- the tiled rows' plans (host) */

/* The shrink split, from K and R alone and never M, because it is the summation order. A row tile
 * covers ceil(R / 16) j tiles; at decode that tile is the whole grid, so K is split until j tiles
 * times splits reach kShFill blocks, but never below 16 steps (512 k) a block, past which the
 * partials' traffic and the arrival outweigh what the extra blocks read. The split is rounded so
 * no block is left without a step. E.g. K 2048 R 48 -> 3 x 4 blocks; K 6144 R 16 -> 1 x 12. */
struct ShPlan { int jt, ks, spb, nsteps; };
static ShPlan sh_plan(int64_t K, int64_t R) {
    ShPlan p;
    p.nsteps = (int)((K + kShStep - 1) / kShStep);
    p.jt = (int)((R + kShJT - 1) / kShJT);
    int ks = (kShFill + p.jt - 1) / p.jt;
    const int kmax = (p.nsteps + kShSplitMin - 1) / kShSplitMin;
    if (ks > kmax) ks = kmax;
    if (ks < 1) ks = 1;
    p.spb = (p.nsteps + ks - 1) / ks;
    p.ks = (p.nsteps + p.spb - 1) / p.spb;
    return p;
}
static int64_t sh_part_bytes(int64_t M, int64_t R, const ShPlan& p) {
    return p.ks > 1 ? (int64_t)p.ks * M * R * (int64_t)sizeof(float) : 0;
}

/* How many blocks one tile's passes spread over. Decode with several adapters is a handful of
 * blocks a pass; run one after another inside a block they would add up, spread over blockIdx.z
 * they run at once. Only while the grid is small (every z block of a tile with fewer passes leaves
 * after reading the slots, and a prefill grid would have thousands), and never more than the
 * passes a tile can have. Which block runs a pass is all this decides. */
static int z_fan(int64_t base, int64_t S, int64_t M, int64_t tile) {
    int64_t z = base >= kZGrid ? 1 : kZGrid / base;
    if (z > S) z = S;
    if (z > kZMax) z = kZMax;
    if (z > M) z = M;
    if (z > tile) z = tile;
    return z < 1 ? 1 : (int)z;
}

/* The split's arrival counters, one block a (device, `t`). They cannot live in the scratch: other
 * ops write the arena between two of ours and the counters must be zero at entry. Each lane's `t`
 * is its own buffer and the lora rows are ordered on their lane (not concurrent), so two launches
 * that could overlap never share a block; the reducer leaves every counter zero. A block too small
 * for a launch is replaced by a larger one and the old one is kept, since a recorded pass may
 * still name it. */
struct ShrinkBlocks { std::vector<unsigned*> all; int64_t cap = 0; };
static std::mutex g_shrink_mu;
static std::map<std::pair<int, const char*>, ShrinkBlocks> g_shrink_blocks;

static unsigned* shrink_ctr(const void* t, int64_t n, RadStream stream) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(g_shrink_mu);
    ShrinkBlocks& b = g_shrink_blocks[std::make_pair(dev, static_cast<const char*>(t))];
    if (!b.all.empty() && b.cap >= n) return b.all.back();
    int64_t cap = !b.all.empty() ? 2 * b.cap : 4096;
    while (cap < n) cap *= 2;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)cap * sizeof(unsigned)) != hipSuccess) return nullptr;
    /* On the launch's own stream, so the zeros land before the kernel that counts on them. */
    if (hipMemsetAsync(p, 0, (size_t)cap * sizeof(unsigned), (hipStream_t)stream) != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    b.all.push_back(static_cast<unsigned*>(p));
    b.cap = cap;
    return static_cast<unsigned*>(p);
}

template <int ADT, bool VX, bool VA>
static void launch_shrink_wmma(const ShrinkTArgs& P, dim3 grid, RadStream stream) {
    (void)stream;
    R4D_KLAUNCH(R4D_KNAME(lora_shrink_wmma_kernel<ADT, VX, VA>), grid, dim3(kShThreads),
                (hipStream_t)stream, P);
}
template <int ADT>
static void launch_shrink_wmma_v(const ShrinkTArgs& P, dim3 grid, bool vx, bool va,
                                 RadStream stream) {
    if (vx && va)  launch_shrink_wmma<ADT, true, true>(P, grid, stream);
    else if (vx)   launch_shrink_wmma<ADT, true, false>(P, grid, stream);
    else if (va)   launch_shrink_wmma<ADT, false, true>(P, grid, stream);
    else           launch_shrink_wmma<ADT, false, false>(P, grid, stream);
}

/* Small exact W1 mix after the factored W2 matrix products. `t` is f32 (the exact path's
 * lora_shrink_offset) or bf16 (krea2_lokr_mx's MXFP4 GEMM, core/lora/lokr.cpp). */
struct LokrMixArgs {
    const void* t;
    const float* w;
    const int32_t* slot;
    void* y;
    long long tr, tc, sr, w0, w1, w2, yr, yc, N, tiles;
    int A, B, C, S;
};
template<int YDT, bool TBF>
__global__ __launch_bounds__(256) void lokr_mix_kernel(LokrMixArgs p) {
    const long long block=blockIdx.x, m=block/p.tiles;
    const long long n=(block%p.tiles)*256+threadIdx.x;
    if (n>=p.N) return;
    const int slot=p.slot[m*p.sr];
    if (slot<0 || slot>=p.S) return;
    const long long i=n/p.C, k=n%p.C;
    float acc=0;
    for(int j=0;j<p.B;++j) {
        const long long ti=m*p.tr+((long long)j*p.C+k)*p.tc;
        const float tv = TBF ? bf2f(((const uint16_t*)p.t)[ti]) : ((const float*)p.t)[ti];
        acc += p.w[(long long)slot*p.w0+i*p.w1+(long long)j*p.w2] * tv;
    }
    const long long off=m*p.yr+n*p.yc;
    if (YDT==kBF16) {
        auto* y=(uint16_t*)p.y+off; *y=f2bf(bf2f(*y)+acc);
    } else if (YDT==kF16) {
        auto* y=(uint16_t*)p.y+off; *y=f32_to_f16(f16_to_f32(*y)+acc);
    } else {
        auto* y=(float*)p.y+off; *y=*y+acc;
    }
}
template<int YDT, bool TBF>
static void launch_lokr_mix(const LokrMixArgs& p,long long blocks,RadStream stream) {
    (void)stream;
    R4D_KLAUNCH(R4D_KNAME(lokr_mix_kernel<YDT, TBF>),dim3((unsigned)blocks),dim3(256),(hipStream_t)stream,p);
}
template<int YDT>
static void launch_lokr_mix_t(const LokrMixArgs& p,long long blocks,bool tbf,RadStream stream) {
    if (tbf) launch_lokr_mix<YDT, true>(p, blocks, stream);
    else     launch_lokr_mix<YDT, false>(p, blocks, stream);
}

}  /* namespace radium_lokr */

extern "C" {

/* operands: a, a_scale?, slot, lora_a, t */
int radium_lora_shrink_offset(const RadArgs* a, RadStream stream) {
    using namespace radium_lokr;
    ShrinkArgs p{}; int adt = 0; int64_t M = 0;
    const int rc = shrink_operands(a, &p, &adt, &M, true);
    if (rc != RAD_OK || M <= 0) return rc;
    return shrink_scalar(p, adt, M, stream);
}

/* operands: t[F32 or BF16,M,B*C], slot[I32,M], w1[F32,S,A,B], y[dtype,M,A*C]. */
int radium_lokr_mix(const RadArgs* a, RadStream stream) {
    using namespace radium_lokr;
    if (!a || a->n_t<4 || !rad_args_have(a,4)) return RAD_E_INVAL;
    const RadTensor *T=rad_arg_in(a,0), *SL=rad_arg_in(a,1), *W=rad_arg_in(a,2), *Y=rad_arg_in(a,3);
    const int64_t A=rad_args_geti_or(a,"A",0), B=rad_args_geti_or(a,"B",0);
    const int64_t C=rad_args_geti_or(a,"C",0), S=rad_args_geti_or(a,"S",0);
    if (A<=0 || A>65536 || B<=0 || B>65536 || C<=0 || C>1048576 || S<=0 || S>1048576 ||
        A*C>0x7fffffff || B*C>0x7fffffff) return RAD_E_SHAPE;
    int dt;
    switch(Y->dtype) { case RAD_BF16:dt=kBF16;break; case RAD_F16:dt=kF16;break;
        case RAD_F32:dt=kF32;break; default:return RAD_E_DTYPE; }
    if (!dtype_agrees(a,Y->dtype) || (T->dtype!=RAD_F32 && T->dtype!=RAD_BF16) || W->dtype!=RAD_F32 || SL->dtype!=RAD_I32)
        return RAD_E_DTYPE;
    int64_t M=0,yr=0,yc=0,tm=0,tr=0,tc=0,sm=0,sr=0;
    if (!as_rows(Y,A*C,&M,&yr,&yc) || M<=0 || M>0x7fffffff ||
        !as_rows(T,B*C,&tm,&tr,&tc) || tm<M || !as_vec(SL,&sm,&sr) || sm<M ||
        rad_tensor_numel(W)<S*A*B) return RAD_E_SHAPE;
    const int64_t band=rad_args_geti_or(a,"M",0);
    if (band>0 && M>band) return RAD_E_SHAPE;
    LokrMixArgs p{};p.t=T->data;p.w=(const float*)W->data;
    p.slot=(const int32_t*)SL->data;p.y=Y->data;p.tr=tr;p.tc=tc;p.sr=sr;p.yr=yr;p.yc=yc;
    pool3(W,A,B,&p.w0,&p.w1,&p.w2);
    p.A=(int)A;p.B=(int)B;p.C=(int)C;p.S=(int)S;p.N=A*C;p.tiles=(p.N+255)/256;
    if (M*p.tiles>0x7fffffff) return RAD_E_SHAPE;
    const bool tbf=T->dtype==RAD_BF16;
    switch(dt) { case kBF16:launch_lokr_mix_t<kBF16>(p,M*p.tiles,tbf,stream);break;
        case kF16:launch_lokr_mix_t<kF16>(p,M*p.tiles,tbf,stream);break;
        default:launch_lokr_mix_t<kF32>(p,M*p.tiles,tbf,stream);break; }
    return hipGetLastError()==hipSuccess ? RAD_OK : RAD_E_DEVICE;
}


/* The tiled shrink: lora_shrink_wmma (bf16 a) and lora_shrink_wmma_q (fp8 / i8 codes whose group
 * is whole 32-wide steps) share this entry point. What the WMMA cannot hold exactly (f16 and f32
 * activations, a scale group that ends inside a step) goes to the scalar kernel, decided by the
 * dtype and the stream's grid and never by M; the rows' bands do not send either here, and a
 * direct caller still gets the exact answer. */
static int lora_shrink_wmma_impl(const RadArgs* a, RadStream stream, bool offset_mode) {
    using namespace radium_lokr;
    ShrinkArgs P{};
    int adt = 0;
    int64_t M = 0;
    const int rc = shrink_operands(a, &P, &adt, &M, offset_mode);
    if (rc != RAD_OK || M <= 0) return rc;
    if (adt == kF16 || adt == kF32) return shrink_scalar(P, adt, M, stream);
    if (adt != kBF16 && ((P.group % kShStep != 0 && P.group < P.K + P.group_offset) || P.group_offset % kShStep != 0))
        return shrink_scalar(P, adt, M, stream);

    const ShPlan pl = sh_plan(P.K, P.R);
    const int64_t rt = (M + kShMT - 1) / kShMT;
    if (rt > 65535 || (int64_t)pl.jt * pl.ks > 0x7fffffff) return RAD_E_SHAPE;
    ShrinkTArgs T{};
    T.b = P;
    T.M = (int)M; T.jt = pl.jt; T.ks = pl.ks; T.spb = pl.spb; T.nsteps = pl.nsteps;
    T.Z = z_fan(rt * pl.jt * pl.ks, P.S, M, kShMT);
    if (pl.ks > 1) {
        const int64_t need = sh_part_bytes(M, P.R, pl);
        if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
        const int64_t band = rad_args_geti_or(a, "M", 0);
        const int64_t rows = band > M ? band : M;
        T.part = (float*)a->scratch;
        T.ctr = shrink_ctr(P.t, ((rows + kShMT - 1) / kShMT) * pl.jt * kZMax, stream);
        if (!T.ctr) return RAD_E_DEVICE;
    }
    /* 16-byte loads where the rows allow them; the arithmetic is the same either way. */
    const uintptr_t xa = (uintptr_t)P.a, pa = (uintptr_t)P.la;
    const bool vx = P.a_cs == 1 && xa % 16 == 0 && P.a_rs % (adt == kBF16 ? 8 : 16) == 0;
    const bool va = P.la_s2 == 1 && pa % 16 == 0 && P.la_s1 % 8 == 0 && P.la_s0 % 8 == 0;
    const dim3 grid((unsigned)(pl.jt * pl.ks), (unsigned)rt, (unsigned)T.Z);
    switch (adt) {
        case kBF16: launch_shrink_wmma_v<kBF16>(T, grid, vx, va, stream); break;
        case kE4M3: launch_shrink_wmma_v<kE4M3>(T, grid, vx, va, stream); break;
        case kE5M2: launch_shrink_wmma_v<kE5M2>(T, grid, vx, va, stream); break;
        default:    launch_shrink_wmma_v<kI8>(T, grid, vx, va, stream);   break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

int radium_lora_shrink_offset_wmma(const RadArgs* a, RadStream stream) { return lora_shrink_wmma_impl(a, stream, true); }

/* The K split's partials, sized at declare for the band's widest M (the core calls this with it).
 * f16 / f32 activations run the scalar kernel and need none. */
int64_t radium_lora_shrink_wmma_scratch(const RadArgs* a) {
    using namespace radium_lokr;
    const int64_t M = rad_args_geti_or(a, "M", 0), K = rad_args_geti_or(a, "K", 0);
    const int64_t R = rad_args_geti_or(a, "R", 0);
    if (M <= 0 || K <= 0 || R <= 0 || K > 0x7fffffff || R > (1 << 16)) return 0;
    const char* d = rad_args_gets(a, "dtype");
    if (d && (rad_dtype_parse(d) == RAD_F16 || rad_dtype_parse(d) == RAD_F32)) return 0;
    return sh_part_bytes(M, R, sh_plan(K, R));
}

void radium_lokr_freed(const void* base, int64_t bytes) {
    if (!base || bytes <= 0) return;
    const char* lo = static_cast<const char*>(base);
    const char* hi = lo + bytes;
    std::vector<std::pair<int, unsigned*>> gone;
    {
        std::lock_guard<std::mutex> lk(radium_lokr::g_shrink_mu);
        for (auto it = radium_lokr::g_shrink_blocks.begin();
             it != radium_lokr::g_shrink_blocks.end();) {
            if (it->first.second >= lo && it->first.second < hi) {
                for (unsigned* p : it->second.all) gone.push_back({ it->first.first, p });
                it = radium_lokr::g_shrink_blocks.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (gone.empty()) return;
    int was = 0;
    const bool had = hipGetDevice(&was) == hipSuccess;
    for (const auto& [dev, p] : gone) {
        (void)hipSetDevice(dev);
        (void)hipFree(p);
    }
    if (had) (void)hipSetDevice(was);
}

}  /* extern "C" */
