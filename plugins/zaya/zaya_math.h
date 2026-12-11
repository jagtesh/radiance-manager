#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define ZAYA_MATH __host__ __device__ inline
#else
#define ZAYA_MATH inline
#endif

namespace zaya_math {
constexpr int H = 128, QH = 8, KH = 2, Q = H * QH, K = H * KH, C = Q + K;
constexpr int HalfV = K / 2, History = C + HalfV, Experts = 16, Classes = Experts + 1;
using Bf = uint16_t;

ZAYA_MATH uint32_t float_bits(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof bits);
    return bits;
#endif
}

ZAYA_MATH float load(Bf h) {
    const uint32_t bits = uint32_t(h) << 16;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
#endif
}

ZAYA_MATH Bf store(float f) {
    const uint32_t u = float_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return Bf((u >> 16) | 0x0040u);
    return Bf((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

ZAYA_MATH float bf(float f) { return load(store(f)); }

ZAYA_MATH float q_residual(const Bf* q, const Bf* k, int h, int d) {
    return bf(bf(load(q[h * H + d]) + load(k[(h / (QH / KH)) * H + d])) * 0.5f);
}

ZAYA_MATH float k_residual(const Bf* q, const Bf* k, int h, int d) {
    float sum = 0;
    for (int i = 0; i < QH / KH; ++i) sum += q_residual(q, k, h * (QH / KH) + i, d);
    return bf(sum / float(QH / KH));
}

ZAYA_MATH Bf depthwise(Bf a, Bf b, const Bf* w, Bf bias) {
    return store(fmaf(load(a), load(w[0]), fmaf(load(b), load(w[1]), load(bias))));
}

/* The router ranks with balancing bias but applies the original softmax probability.
 * The seventeenth class has no weights. Give scatter -1 instead of evaluating expert 0. */
ZAYA_MATH void select(const Bf* logits, const float* bias, int32_t& id, float& weight) {
    float peak = load(logits[0]);
    for (int i = 1; i < Classes; ++i) peak = fmaxf(peak, load(logits[i]));
    float p[Classes], sum = 0;
    for (int i = 0; i < Classes; ++i) {
        p[i] = expf(load(logits[i]) - peak);
        sum += p[i];
    }
    int winner = 0;
    float best = -INFINITY;
    for (int i = 0; i < Classes; ++i) {
        p[i] = bf(p[i] / sum);
        const float rank = p[i] + bias[i];
        if (rank > best) { best = rank; winner = i; }
    }
    id = winner == Experts ? -1 : winner;
    weight = winner == Experts ? 0.0f : p[winner];
}

ZAYA_MATH float affine_arm(Bf y, Bf scale, Bf bias) {
    return bf(bf(load(y) + load(bias)) * load(scale));
}
}  // namespace zaya_math

#undef ZAYA_MATH
