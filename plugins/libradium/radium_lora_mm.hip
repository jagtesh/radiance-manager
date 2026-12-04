/* radium_lora_mm.hip -- lora_expand_mm for a generator's passes, with the update of y coalesced.
 *
 *     lora_expand_mm   y[m, n] += scale[s, n] * sum_j bf16(t[m, j]) * lora_b[s, n, j]
 *
 * The same tile and the same arithmetic as upstream libr4d's lora_expand_mm_wmma (one block a 128
 * rows x 256 columns, eight waves of 2 x 8 WMMA tiles, t rounded to bf16 and staged with B[s] 32 j
 * at a time), so the bytes are libr4d's. What differs is the read-modify-write of y, which is most
 * of the op's cost: libr4d's lanes update y straight from the WMMA's fragments, eight columns of
 * sixteen rows a wave (32-byte pieces of 16 rows). Here the accumulators go through LDS 32 rows at
 * a time and each wave updates whole 512-byte runs of a row: Krea 2's gate|up expand (about 2400
 * rows x 32768 columns at R 80) 1.86 -> 1.28 ms, a rank-32 LoRA's whole expand 90 -> 64 ms a step
 * at 768x768, the pictures bit for bit libr4d's. Still about half the card's bandwidth on y; the
 * staging of B[s] and t between the updates is the rest. bf16 y only; the other dtypes stay
 * libr4d's.
 * Every multiply-add rounds twice (-ffp-contract=off, rad_add_plugin).
 */
#include <hip/hip_runtime.h>

#include <cstdint>

#include "rad_abi.h"
#include "rad_plugin.h"

namespace radium_lora_mm {

typedef short lr_v8s __attribute__((ext_vector_type(8)));    /* 8 bf16, as the WMMA takes them */
typedef float lr_v8f __attribute__((ext_vector_type(8)));
typedef float lr_v4f __attribute__((ext_vector_type(4)));

enum {
    kMT = 128,          /* rows a tile, 32 a wave pair */
    kNT = 256,          /* columns a tile, 128 a wave */
    kJC = 32,           /* j a staged step */
    kThreads = 256,
    kDP = kNT + 4,      /* the dump's row pitch in floats */
};

struct ExpandArgs {
    const float*    t;    long long t_rs, t_cs;
    const int32_t*  slot; long long slot_st;
    const uint16_t* lb;   long long lb_s0, lb_s1, lb_s2;
    const float*    sc;   long long sc_rs, sc_cs;
    uint16_t*       y;    long long y_rs, y_cs;
    long long       N;
    int             R, S, M;
};

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((unsigned)h << 16); }

__device__ __forceinline__ uint16_t f2bf(float f) {           /* rad_f32_to_bf16 */
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* libr4d's ld_pool16: sixteen bf16 of a pool row from k on, zeros past K or when off. */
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

__device__ __forceinline__ lr_v8f wmma_bf16(lr_v8s a, lr_v8s b, lr_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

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

struct Stage {
    uint16_t ts[kMT][kJC + 8];
    uint16_t bs[kNT][kJC + 8];
};
union Lds {
    Stage st;
    float d[32][kDP];
};

/* V: B[s]'s rows are dense and 16-byte aligned (libr4d's condition for its 16-byte pool loads). */
template <bool V>
__global__ __launch_bounds__(kThreads) void expand_mm_kernel(ExpandArgs A) {
    __shared__ Lds u;
    __shared__ int mm_slot[kMT], mm_list[kMT];
    __shared__ int mm_n;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int col = lane & 15, half = lane >> 4;
    const long long nb = (long long)blockIdx.x * kNT;
    const int mb = (int)blockIdx.y * kMT;
    const int wm = 32 * (wave >> 1), wn = 128 * (wave & 1);

    for (int i = tid; i < kMT; i += kThreads) {
        int s = -1;
        if (mb + i < A.M) {
            s = A.slot[(long long)(mb + i) * A.slot_st];
            if (s < 0 || s >= A.S) s = -1;
        }
        mm_slot[i] = s;
    }
    __syncthreads();
    if (tid == 0) mm_n = distinct_slots(mm_slot, mm_list, kMT);
    __syncthreads();
    const int npass = mm_n;
    const bool yvec = A.y_cs == 1 && (A.y_rs & 7) == 0 && ((uintptr_t)A.y & 15) == 0;
    const bool svec = A.sc_cs == 1 && (A.sc_rs & 3) == 0 && ((uintptr_t)A.sc & 15) == 0;

    for (int p = 0; p < npass; ++p) {
        const int s = mm_list[p];
        const uint16_t* bp = A.lb + (long long)s * A.lb_s0;
        lr_v8f acc[2][8];
        for (int b = 0; b < 2; ++b)
            for (int a = 0; a < 8; ++a) acc[b][a] = (lr_v8f)(0.0f);
        for (int j0 = 0; j0 < A.R; j0 += kJC) {
            __syncthreads();                           /* the last step's (or pass's) readers are done */
            for (int i = tid; i < kMT * 2; i += kThreads) {
                const int r = i >> 1, h = (i & 1) * 16;
                const bool on = mm_slot[r] == s;
                const long long row = (long long)(mb + r) * A.t_rs;
                for (int e = 0; e < 16; ++e) {
                    const int j = j0 + h + e;
                    u.st.ts[r][h + e] = on && j < A.R ? f2bf(A.t[row + (long long)j * A.t_cs]) : (uint16_t)0;
                }
            }
            for (int i = tid; i < kNT * 2; i += kThreads) {
                const int c = i >> 1, h = (i & 1) * 16;
                const long long n = nb + c;
                lr_v8s f[2];
                ld_pool16<V>(bp + (n < A.N ? n : 0) * A.lb_s1, j0 + h, A.R, A.lb_s2, n < A.N, f);
                for (int e = 0; e < 16; ++e) u.st.bs[c][h + e] = (uint16_t)f[e >> 3][e & 7];
            }
            __syncthreads();
            lr_v8s tf[2][2];
            for (int b = 0; b < 2; ++b)
                for (int q = 0; q < 2; ++q)
                    for (int e = 0; e < 8; ++e)
                        tf[b][q][e] = (short)u.st.ts[wm + 16 * b + col][16 * half + 8 * q + e];
            for (int a = 0; a < 8; ++a) {
                lr_v8s bf[2];
                for (int q = 0; q < 2; ++q)
                    for (int e = 0; e < 8; ++e)
                        bf[q][e] = (short)u.st.bs[wn + 16 * a + col][16 * half + 8 * q + e];
                for (int b = 0; b < 2; ++b) {
                    acc[b][a] = wmma_bf16(bf[0], tf[b][0], acc[b][a]);
                    acc[b][a] = wmma_bf16(bf[1], tf[b][1], acc[b][a]);
                }
            }
        }

        /* The update, 32 rows at a time: the wave pair that owns them dumps its accumulators, then
         * every thread takes four 8-column pieces, a wave one whole 256-column row. */
        const float* scp = A.sc + (long long)s * A.sc_rs;
        for (int r = 0; r < 4; ++r) {
            __syncthreads();                           /* the staging's / last dump's readers are done */
            if ((wave >> 1) == r)
                for (int b = 0; b < 2; ++b)
                    for (int a = 0; a < 8; ++a)
                        for (int e = 0; e < 8; ++e)
                            u.d[16 * b + col][wn + 16 * a + 8 * half + e] = acc[b][a][e];
            __syncthreads();
            for (int i = 0; i < 4; ++i) {
                const int ch = tid + kThreads * i, rr = ch >> 5, c8 = (ch & 31) * 8;
                const int ml = 32 * r + rr;
                if (mm_slot[ml] != s) continue;
                const long long m = mb + ml, n0 = nb + c8;
                if (n0 >= A.N) continue;
                const lr_v4f d0 = *(const lr_v4f*)&u.d[rr][c8], d1 = *(const lr_v4f*)&u.d[rr][c8 + 4];
                const float dv[8] = { d0[0], d0[1], d0[2], d0[3], d1[0], d1[1], d1[2], d1[3] };
                const bool full = n0 + 8 <= A.N;
                float sv[8];
                if (svec && full) {
                    const lr_v4f s0 = *(const lr_v4f*)(scp + n0), s1 = *(const lr_v4f*)(scp + n0 + 4);
                    for (int e = 0; e < 4; ++e) { sv[e] = s0[e]; sv[e + 4] = s1[e]; }
                } else {
                    for (int e = 0; e < 8; ++e) sv[e] = n0 + e < A.N ? scp[(n0 + e) * A.sc_cs] : 0.0f;
                }
                if (yvec && full) {
                    lr_v8s* yp = (lr_v8s*)(A.y + m * A.y_rs + n0);
                    lr_v8s yv = *yp;
                    for (int e = 0; e < 8; ++e)
                        yv[e] = (short)f2bf(bf2f((uint16_t)yv[e]) + sv[e] * dv[e]);
                    *yp = yv;
                } else {
                    for (int e = 0; e < 8; ++e) {
                        if (n0 + e >= A.N) break;
                        uint16_t* y = A.y + m * A.y_rs + (n0 + e) * A.y_cs;
                        *y = f2bf(bf2f(*y) + sv[e] * dv[e]);
                    }
                }
            }
        }
    }
}

/* ---------------------------------------------------------------- operand reading (host) */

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

static bool as_vec(const RadTensor* t, int64_t* n, int64_t* st) {
    if (!t) return false;
    if (t->rank == 1) { *n = t->shape[0]; *st = t->stride[0]; return true; }
    int64_t cs = 0;
    return as_rows(t, 1, n, st, &cs);
}

static void pool3(const RadTensor* t, int64_t rows, int64_t cols, long long* s0, long long* s1,
                  long long* s2) {
    if (t->rank == 3) { *s0 = t->stride[0]; *s1 = t->stride[1]; *s2 = t->stride[2]; return; }
    *s0 = rows * cols; *s1 = cols; *s2 = 1;
}

}  // namespace radium_lora_mm

extern "C" int radium_lora_expand_mm(const RadArgs* a, RadStream stream) {
    using namespace radium_lora_mm;
    if (!a || a->n_t < 5 || !rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *T = rad_arg_in(a, 0), *SL = rad_arg_in(a, 1), *LB = rad_arg_in(a, 2);
    const RadTensor *SC = rad_arg_in(a, 3), *Y = rad_arg_in(a, 4);
    const int64_t N = rad_args_geti_or(a, "N", 0), R = rad_args_geti_or(a, "R", 0);
    const int64_t S = rad_args_geti_or(a, "S", 0);
    if (N <= 0 || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20)) return RAD_E_SHAPE;
    const char* d = rad_args_gets(a, "dtype");
    if (Y->dtype != RAD_BF16 || (d && rad_dtype_parse(d) != RAD_BF16)) return RAD_E_DTYPE;
    if (T->dtype != RAD_F32 || SC->dtype != RAD_F32 || LB->dtype != RAD_BF16 || SL->dtype != RAD_I32)
        return RAD_E_DTYPE;
    int64_t M = 0, y_rs = 0, y_cs = 0, tr = 0, t_rs = 0, t_cs = 0, sr = 0, sl_st = 0;
    if (!as_rows(Y, N, &M, &y_rs, &y_cs) || M <= 0) return RAD_E_SHAPE;
    const int64_t band = rad_args_geti_or(a, "M", 0);
    if (band > 0 && M > band) return RAD_E_SHAPE;
    if (!as_rows(T, R, &tr, &t_rs, &t_cs) || tr < M) return RAD_E_SHAPE;
    if (!as_vec(SL, &sr, &sl_st) || sr < M) return RAD_E_SHAPE;
    if (rad_tensor_numel(LB) < S * N * R || rad_tensor_numel(SC) < S * N) return RAD_E_SHAPE;
    if (M > 0x7fffffff) return RAD_E_SHAPE;
    ExpandArgs P{};
    P.t = (const float*)T->data; P.t_rs = t_rs; P.t_cs = t_cs;
    P.slot = (const int32_t*)SL->data; P.slot_st = sl_st;
    P.lb = (const uint16_t*)LB->data;
    pool3(LB, N, R, &P.lb_s0, &P.lb_s1, &P.lb_s2);
    P.sc = (const float*)SC->data;
    P.sc_rs = SC->rank >= 2 ? SC->stride[SC->rank - 2] : N;
    P.sc_cs = SC->rank >= 2 ? SC->stride[SC->rank - 1] : 1;
    P.y = (uint16_t*)Y->data; P.y_rs = y_rs; P.y_cs = y_cs;
    P.N = N; P.R = (int)R; P.S = (int)S; P.M = (int)M;
    const int64_t rt = (M + kMT - 1) / kMT, nt = (N + kNT - 1) / kNT;
    if (rt > 65535 || nt > 0x7fffffff) return RAD_E_SHAPE;
    const bool v = P.lb_s2 == 1 && (uintptr_t)P.lb % 16 == 0 && P.lb_s1 % 8 == 0 && P.lb_s0 % 8 == 0;
    const dim3 grid((unsigned)nt, (unsigned)rt, 1u);
    if (v) expand_mm_kernel<true><<<grid, dim3(kThreads), 0, (hipStream_t)stream>>>(P);
    else   expand_mm_kernel<false><<<grid, dim3(kThreads), 0, (hipStream_t)stream>>>(P);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
