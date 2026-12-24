#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cmath>

static inline int64_t n2_param_i(const RadArgs* a, const char* key, int64_t def) {
    long long v = def;
    rad_args_geti(a, key, &v);
    return (int64_t)v;
}

namespace n2 {

/* ================================================================== Constants */

static constexpr int kH      = 2304;
static constexpr int kF      = 1152;
static constexpr int kE      = 128;
static constexpr int kTopK   = 8;
static constexpr int kNH     = 24;
static constexpr int kKVH    = 8;
static constexpr int kHD     = 128;
static constexpr int kDR     = 16;
static constexpr int kExt    = 1024;
static constexpr int kWin    = 1024;
static constexpr int kVReal  = 200058;
static constexpr int kVPad   = 201024;
static constexpr int kSubV   = 32826;

/* Fermion-KV geometry (8 full layers) */
static constexpr int kFkvFullLayers = 8;
static constexpr int kFkvSinkN      = 16;
static constexpr int kFkvBlkSz      = 64;
static constexpr int kFkvTailCap    = 256; /* multiple of kFkvBlkSz */

/* Exact centroid tables from Neutrino-2 Metal AIR */
__device__ __constant__ float kNF4_H[16] = {
    -2.732421875f, -2.068359375f, -1.6181640625f, -1.255859375f,
    -0.9423828125f, -0.65673828125f, -0.387939453125f, -0.12841796875f,
     0.12841796875f,  0.387939453125f,  0.65673828125f,  0.9423828125f,
     1.255859375f,  1.6181640625f,  2.068359375f,  2.732421875f
};

__device__ __constant__ float kNF5_H[32] = {
    -3.26171875f, -2.69140625f, -2.318359375f, -2.029296875f,
    -1.7880859375f, -1.5771484375f, -1.3876953125f, -1.212890625f,
    -1.0498046875f, -0.8955078125f, -0.748046875f, -0.60546875f,
    -0.46728515625f, -0.331787109375f, -0.1983642578125f, -0.06597900390625f,
     0.06597900390625f,  0.1983642578125f,  0.331787109375f,  0.46728515625f,
     0.60546875f,  0.748046875f,  0.8955078125f,  1.0498046875f,
     1.212890625f,  1.3876953125f,  1.5771484375f,  1.7880859375f,
     2.029296875f,  2.318359375f,  2.69140625f,  3.26171875f
};

__device__ __constant__ float kNF3_H[8] = {
    -2.15234375f, -1.34375f, -0.755859375f, -0.2451171875f,
     0.2451171875f,  0.755859375f,  1.34375f,  2.15234375f
};

__device__ __constant__ float kE3_NF4_F[16] = {
    -2.7325894832611084f, -2.069017171859741f, -1.6180464029312134f, -1.2562311887741089f,
    -0.9423404932022095f, -0.6567590832710266f, -0.38804829120635986f, -0.12839500606060028f,
     0.12839500606060028f,  0.38804829120635986f,  0.6567590832710266f,  0.9423404932022095f,
     1.2562311887741089f,  1.6180464029312134f,  2.069017171859741f,  2.7325894832611084f
};

__device__ __constant__ float kE3_NF3_F[8] = {
    -2.1519455909729004f, -1.3439092636108398f, -0.7560052871704102f, -0.2450941950082779f,
     0.2450941950082779f,  0.7560052871704102f,  1.3439092636108398f,  2.1519455909729004f
};

/* Fermion-KV Lloyd-Max N(0,1) centroids & thresholds */
__device__ __constant__ float kKvLm2C[4] = {
    -1.5048828125f, -0.4521484375f, 0.4521484375f, 1.5048828125f
};
__device__ __constant__ float kKvLm2T[3] = {
    -0.97832f, 0.0f, 0.97832f
};
__device__ __constant__ float kKvLm4C[16] = {
    -2.677734375f, -2.033203125f, -1.58984375f, -1.2333984375f,
    -0.92431640625f, -0.64306640625f, -0.379150390625f, -0.125244140625f,
     0.125244140625f,  0.379150390625f,  0.64306640625f,  0.92431640625f,
     1.2333984375f,  1.58984375f,  2.033203125f,  2.677734375f
};
__device__ __constant__ float kKvLm4T[15] = {
    -2.3549f, -1.81107f, -1.411755f, -1.07904f, -0.78378f, -0.511155f, -0.252175f,
     0.0f,
     0.252175f, 0.511155f, 0.78378f, 1.07904f, 1.411755f, 1.81107f, 2.3549f
};

/* ================================================================== Conversion helpers */

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

/* ================================================================== Wave32 primitives (RDNA4) */

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

/* Normalized FWHT-128 across 32 lanes (each lane holds 4 contiguous floats v[0..3]). */
__device__ __forceinline__ void fwht128_wave32(float v[4], int lane) {
    /* 4-point in-lane */
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;
    /* 32-point across wave32 */
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        bool neg = (lane & stride) != 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float peer = __shfl_xor(v[j], stride, 32);
            v[j] = (neg ? -v[j] : v[j]) + peer;
        }
    }
    const float sc = 0.08838834764831845f; /* 1 / sqrt(128) */
    v[0] *= sc; v[1] *= sc; v[2] *= sc; v[3] *= sc;
}

/* Deterministic Rademacher sign vector D1 for Fermion-KV (4 signs per lane in 0..31). */
__device__ __forceinline__ void fkv_rademacher_d1(uint32_t pass_seed, uint32_t kv_h, uint32_t lane, float d1[4]) {
    uint32_t h1 = (pass_seed * 0x9E3779B1u) ^ (kv_h * 0x85EBCA77u) ^ (lane * 0xC2B2AE3Du);
    h1 ^= h1 >> 16; h1 *= 0x7FEB352Du;
    h1 ^= h1 >> 15; h1 *= 0x846CA68Bu;
    h1 ^= h1 >> 16;
    d1[0] = (h1 & 1u) ? -1.0f : 1.0f;
    d1[1] = (h1 & 2u) ? -1.0f : 1.0f;
    d1[2] = (h1 & 4u) ? -1.0f : 1.0f;
    d1[3] = (h1 & 8u) ? -1.0f : 1.0f;
}

/* 16-bit Hybrid Trellis Hash & 4-element vector decode (exact match to Metal AIR). */
__device__ __forceinline__ void decode_hyb_vec4_lut(uint16_t s, const int8_t* __restrict__ lut_i8, float out[4]) {
    uint16_t x = (uint16_t)(s ^ (s >> 8));
    x = (uint16_t)(x * 34997u);
    x = (uint16_t)(x ^ (x >> 7));
    uint16_t h1 = (uint16_t)(x * 56109u);
    uint32_t idx10 = (uint32_t)((h1 ^ (h1 >> 9)) & 0x3FFu);
    uint32_t signs = (uint32_t)((h1 >> 10) & 0xFu);
    uint32_t rot   = (uint32_t)((h1 >> 14) & 0x3u);
    const int8_t* row = lut_i8 + idx10 * 4;
    const float inv36 = 1.0f / 36.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = (float)row[(j + rot) & 3u] * inv36;
        out[j] = ((signs >> j) & 1u) ? -v : v;
    }
}

/* Fast decode using pre-expanded cb128k [16384, 4] fp16 (has rot + sign0..1 baked in at /32.0; multiply by 8/9 = 32/36). */
__device__ __forceinline__ void decode_hyb_vec4_cb128k(uint16_t s, const __half* __restrict__ cb128k, float out[4]) {
    uint16_t x = (uint16_t)(s ^ (s >> 8));
    x = (uint16_t)(x * 34997u);
    x = (uint16_t)(x ^ (x >> 7));
    uint16_t h1 = (uint16_t)(x * 56109u);
    uint32_t idx10 = (uint32_t)((h1 ^ (h1 >> 9)) & 0x3FFu);
    uint32_t signs = (uint32_t)((h1 >> 10) & 0xFu);
    uint32_t rot   = (uint32_t)((h1 >> 14) & 0x3u);
    /* cb128k index = (rot << 12) | ((signs & 3) << 10) | idx10? Let's use lut_i8 in LDS (4 KB!) which is faster and 100% exact! */
    (void)cb128k; (void)idx10; (void)signs; (void)rot; (void)out;
}

/* ================================================================== RDNA4 (gfx1201) WMMA helpers */
/* Exact lane mapping (from libr4d/r4d_fp8_wmma.h):
 *   c = lane & 15, h = lane >> 4
 *   A[16, 16]: lane l holds A[c][h*8 + j], j=0..7 (8 bytes in i2v)
 *   B[16, 16]: lane l holds B[h*8 + j][c], j=0..7 (8 bytes in i2v)
 *   D[16, 16]: acc[j] is D[h*8 + j][c], j=0..7
 */
using i2v = int   __attribute__((ext_vector_type(2)));
using f8v = float __attribute__((ext_vector_type(8)));
using i8v = int   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f8v wmma_fp8(i2v a, i2v b, f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ i8v wmma_i8(i2v a, i2v b, i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

__device__ __forceinline__ f8v f8v_zero() {
    f8v z;
    #pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0.0f;
    return z;
}

__device__ __forceinline__ i8v i8v_zero() {
    i8v z;
    #pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0;
    return z;
}

/* Safe float -> E4M3 FP8 packing (clamped to [-448, 448] so v_cvt_pk_fp8_f32 never emits NaN). */
__device__ __forceinline__ uint16_t pack2_fp8(float a, float b) {
    float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0, false);
    return (uint16_t)(pk & 0xFFFFu);
}

__device__ __forceinline__ uint32_t pack4_fp8(float a, float b, float c, float d) {
    float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return (uint32_t)pk;
}

__device__ __forceinline__ uint32_t pack4_i8(float a, float b, float c, float d) {
    int ia = (int)__float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f));
    int ib = (int)__float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f));
    int ic = (int)__float2int_rn(fminf(fmaxf(c, -127.0f), 127.0f));
    int id = (int)__float2int_rn(fminf(fmaxf(d, -127.0f), 127.0f));
    return ((uint32_t)(ia & 0xFF)) |
           ((uint32_t)(ib & 0xFF) << 8) |
           ((uint32_t)(ic & 0xFF) << 16) |
           ((uint32_t)(id & 0xFF) << 24);
}

} // namespace n2
