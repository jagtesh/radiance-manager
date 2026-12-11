#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>
#include "zaya_math.h"

namespace {
using namespace zaya_math;
using U = unsigned;

/* One group handles a whole CCA head of one sequence. No Q/K head updates another
 * head's history. Both depthwise windows read raw, not already convolved, projections.
 * The final workgroup implements the delayed V arm in the checkpoint's flat layout. */
__global__ void cca_kernel(const Bf* q, const Bf* k, const Bf* vc, const Bf* vd,
                           const Bf* dw, const Bf* db, const Bf* gw, const Bf* gb,
                           const Bf* temp, Bf* state, const int32_t* cu, const int32_t* slots,
                           const int32_t* past, Bf* oq, Bf* ok, Bf* ov) {
    const int s = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int begin = cu[s], end = cu[s+1], slot = slots[s];
    if (slot < 0 || begin >= end) return;
    Bf* history = state + size_t(slot) * History * 2;
    if (h == QH + KH) {
        Bf* p = history + (C + d) * 2;
        Bf prev = past[s] > 0 ? p[1] : 0;
        Bf prev2 = past[s] > 1 ? p[0] : 0;
        for (int r = begin; r < end; ++r) {
            ov[size_t(r) * K + d] = vc[size_t(r) * HalfV + d];
            ov[size_t(r) * K + HalfV + d] = prev;
            prev2 = prev;
            prev = vd[size_t(r) * HalfV + d];
        }
        p[0] = prev2;
        p[1] = prev;
        return;
    }

    __shared__ Bf before[H], now[H];
    __shared__ float ss[H];
    const int c = h * H + d;
    Bf* p = history + c * 2;
    Bf prev = past[s] > 0 ? p[1] : 0;
    Bf prev2 = past[s] > 1 ? p[0] : 0;
    for (int r = begin; r < end; ++r) {
        const Bf* qr = q + size_t(r) * Q;
        const Bf* kr = k + size_t(r) * K;
        const Bf cur = h < QH ? qr[c] : kr[c-Q];
        before[d] = depthwise(prev2, prev, dw + 2*c, db[c]);
        now[d] = depthwise(prev, cur, dw + 2*c, db[c]);
        __syncthreads();
        const Bf* w = gw + size_t(c) * H * 2;
        float x = load(gb[c]);
        for (int j = 0; j < H; ++j) {
            x = fmaf(load(before[j]), load(w[2*j]), x);
            x = fmaf(load(now[j]), load(w[2*j+1]), x);
        }
        const float res = h < QH ? q_residual(qr, kr, h, d) : k_residual(qr, kr, h-QH, d);
        x = bf(bf(x) + res);
        ss[d] = x * x;
        __syncthreads();
        for (int i = H / 2; i; i /= 2) {
            if (d < i) ss[d] += ss[d+i];
            __syncthreads();
        }
        const float inv = bf(sqrtf(float(H)) / fmaxf(bf(sqrtf(ss[0])), 0.0078125f));
        const float normalized = bf(x * inv);
        if (h < QH) oq[size_t(r) * Q + c] = store(normalized);
        else ok[size_t(r) * K + c-Q] = store(normalized * load(temp[h-QH]));
        __syncthreads();
        prev2 = prev;
        prev = cur;
    }
    p[0] = prev2;
    p[1] = prev;
}

__global__ void residual_kernel(const Bf* in, const Bf* hs, const Bf* hb,
                                const Bf* rs, const Bf* rb, float* residual, int n, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = i % n;
    float x = affine_arm(in[i], hs[c], hb[c]);
    if (rs) x += (residual[i] + load(rb[c])) * load(rs[c]);
    residual[i] = x;
}

__global__ void route_in_kernel(Bf* cur, const Bf* bias, Bf* prev, const Bf* scale,
                               int n, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = i % n;
    const float a = bf(load(cur[i]) + load(bias[c]));
    const Bf y = store(scale ? a + bf(load(prev[i]) * load(scale[c])) : a);
    cur[i] = prev[i] = y;
}

__global__ void bias_gelu_kernel(Bf* x, const Bf* b, int n, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float y = bf(load(x[i]) + load(b[i % n]));
    x[i] = store(0.5f * y * (1.0f + erff(y * 0.7071067811865475f)));
}

__global__ void select_kernel(const Bf* x, const float* b, int32_t* ids, float* w, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) select(x + i*Classes, b, ids[i], w[i]);
}

const RadTensor* tensor(const RadArgs* a, int i) { return rad_arg_in(a, i); }
template<class T> T* ptr(const RadArgs* a, int i) {
    const RadTensor* t = tensor(a, i);
    return t ? static_cast<T*>(t->data) : nullptr;
}
int status() { return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE; }
int rows(const RadArgs* a, int i=0) { return int(tensor(a,i)->shape[0]); }
int width(const RadArgs* a) { return int(tensor(a,0)->shape[1]); }
constexpr int Threads = 256;
U blocks(int n) { return U((n + Threads - 1) / Threads); }
}

extern "C" int zaya_cca(const RadArgs* a, RadStream s) {
    const auto* state = tensor(a,9);
    if (!state || state->rank != 3 || state->shape[1] != History || state->shape[2] != 2)
        return RAD_E_SHAPE;
    const int n = rows(a,11);
    if (n <= 0) return RAD_OK;
    hipLaunchKernelGGL(cca_kernel, dim3(n,QH+KH+1), dim3(H), 0, (hipStream_t)s,
        ptr<Bf>(a,0),ptr<Bf>(a,1),ptr<Bf>(a,2),ptr<Bf>(a,3),ptr<Bf>(a,4),
        ptr<Bf>(a,5),ptr<Bf>(a,6),ptr<Bf>(a,7),ptr<Bf>(a,8),ptr<Bf>(a,9),
        ptr<int32_t>(a,10),ptr<int32_t>(a,11),ptr<int32_t>(a,12),
        ptr<Bf>(a,13),ptr<Bf>(a,14),ptr<Bf>(a,15));
    return status();
}

extern "C" int zaya_residual(const RadArgs* a, RadStream s) {
    const int n = width(a), count = rows(a)*n;
    if (!count) return RAD_OK;
    hipLaunchKernelGGL(residual_kernel, dim3(blocks(count)), dim3(Threads), 0, (hipStream_t)s,
        ptr<Bf>(a,0),ptr<Bf>(a,1),ptr<Bf>(a,2),ptr<Bf>(a,3),ptr<Bf>(a,4),ptr<float>(a,5),n,count);
    return status();
}

extern "C" int zaya_route_in(const RadArgs* a, RadStream s) {
    const int n = width(a), count = rows(a)*n;
    if (!count) return RAD_OK;
    hipLaunchKernelGGL(route_in_kernel, dim3(blocks(count)), dim3(Threads), 0, (hipStream_t)s,
        ptr<Bf>(a,0),ptr<Bf>(a,1),ptr<Bf>(a,2),ptr<Bf>(a,3),n,count);
    return status();
}

extern "C" int zaya_bias_gelu(const RadArgs* a, RadStream s) {
    const int n = width(a), count = rows(a)*n;
    if (!count) return RAD_OK;
    hipLaunchKernelGGL(bias_gelu_kernel, dim3(blocks(count)), dim3(Threads), 0, (hipStream_t)s,
        ptr<Bf>(a,0),ptr<Bf>(a,1),n,count);
    return status();
}

extern "C" int zaya_select(const RadArgs* a, RadStream s) {
    const int n = rows(a);
    if (!n) return RAD_OK;
    hipLaunchKernelGGL(select_kernel, dim3(blocks(n)), dim3(Threads), 0, (hipStream_t)s,
        ptr<Bf>(a,0),ptr<float>(a,1),ptr<int32_t>(a,2),ptr<float>(a,3),n);
    return status();
}
