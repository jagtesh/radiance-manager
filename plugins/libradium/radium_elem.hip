/* radium_elem.hip -- two element-wise rows upstream libr4d lacks, for the ESRGAN-family upscalers
 * (plugins/esrgan):
 *
 *     leaky_relu   y = x >= 0 ? x : x * slope        (slope 0.01 when absent; ESRGAN uses 0.2)
 *     scale_add    y = x * scale + r                 (scale 1 when absent; a residual through it)
 *
 * Copied from radium's libr4d (r4d_encoder_bf16.hip: leaky_relu_kernel, scale_add_kernel and their
 * r4d_rad_* entry points) so the bytes are radium's: bf16 in and out, the product and the sum in
 * f32, each rounded once, never fused. Every operand is rows of `n` at its own row pitch, so a
 * column slice of a wider buffer is an operand (upstream libr4d's row rule); y may alias x or r.
 */
#include <hip/hip_runtime.h>

#include <cstdint>

#include "rad_abi.h"
#include "rad_plugin.h"

namespace radium_elem {

constexpr int kThreads = 256;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((unsigned)h << 16); }

__device__ __forceinline__ uint16_t f2bf(float f) {           /* rad_f32_to_bf16 */
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__global__ __launch_bounds__(kThreads) void leaky_relu_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, uint32_t n, uint32_t x_ld,
    uint32_t y_ld, uint32_t M, float slope) {
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        const float v = bf2f(x[(size_t)m * x_ld + i]);
        y[(size_t)m * y_ld + i] = f2bf(v >= 0.0f ? v : __fmul_rn(v, slope));
    }
}

__global__ __launch_bounds__(kThreads) void scale_add_kernel(
    const uint16_t* x, const uint16_t* r, uint16_t* y, uint32_t n, uint32_t x_ld, uint32_t r_ld,
    uint32_t y_ld, uint32_t M, float scale) {
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        const float v = __fmul_rn(bf2f(x[(size_t)m * x_ld + i]), scale);
        y[(size_t)m * y_ld + i] = f2bf(__fadd_rn(v, bf2f(r[(size_t)m * r_ld + i])));
    }
}

/* upstream libr4d's r4d_row_pitch / r4d_rows_pitch (r4d_args.h): [rows..., n] read as (rows, n),
 * the pitch in elements or -1. */
long long row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

long long rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->stride[t->rank - 2];
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? row_pitch(t) : -1;
}

unsigned grid_rows(int64_t M) { return (unsigned)(M < 65535 ? M : 65535); }

}  /* namespace radium_elem */

extern "C" int radium_leaky_relu(const RadArgs* a, RadStream stream) {
    using namespace radium_elem;
    const RadTensor *X = rad_arg_in(a, 0), *Y = rad_arg_in(a, 1);
    if (!X || !Y) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = rad_args_geti_or(a, "n", rad_tensor_lastdim(Y));
    if (n <= 0 || n > 0x7fffffff) return RAD_E_SHAPE;
    long long M = 0, Mx = 0;
    const long long y_ld = rows_pitch(Y, n, &M), x_ld = rows_pitch(X, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mx < M || M > 0x7fffffff) return RAD_E_SHAPE;
    const float slope = (float)rad_args_getf_or(a, "slope", 0.01);
    hipLaunchKernelGGL(leaky_relu_kernel, dim3((unsigned)((n + kThreads - 1) / kThreads), grid_rows(M)),
                       dim3(kThreads), 0, (hipStream_t)stream, (const uint16_t*)X->data,
                       (uint16_t*)Y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M,
                       slope);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int radium_scale_add(const RadArgs* a, RadStream stream) {
    using namespace radium_elem;
    const RadTensor *X = rad_arg_in(a, 0), *R = rad_arg_in(a, 1), *Y = rad_arg_in(a, 2);
    if (!X || !R || !Y) return RAD_E_INVAL;
    if (X->dtype != RAD_BF16 || R->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = rad_args_geti_or(a, "n", rad_tensor_lastdim(Y));
    if (n <= 0 || n > 0x7fffffff) return RAD_E_SHAPE;
    long long M = 0, Mx = 0, Mr = 0;
    const long long y_ld = rows_pitch(Y, n, &M), x_ld = rows_pitch(X, n, &Mx),
                    r_ld = rows_pitch(R, n, &Mr);
    if (y_ld < 0 || x_ld < 0 || r_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mx < M || Mr < M || M > 0x7fffffff) return RAD_E_SHAPE;
    const float scale = (float)rad_args_getf_or(a, "scale", 1.0);
    hipLaunchKernelGGL(scale_add_kernel, dim3((unsigned)((n + kThreads - 1) / kThreads), grid_rows(M)),
                       dim3(kThreads), 0, (hipStream_t)stream, (const uint16_t*)X->data,
                       (const uint16_t*)R->data, (uint16_t*)Y->data, (uint32_t)n, (uint32_t)x_ld,
                       (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)M, scale);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
