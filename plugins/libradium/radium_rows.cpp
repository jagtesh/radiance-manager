/* libradium -- radman's out-of-tree kernel library: the rows radium had and upstream libr4d does
 * not. Listed before libr4d in `server.kernels` (docs/PLUGIN.md §13); it declares only ops no
 * other library declares, so it fixes their schemas; its one row of another library's op
 * (lora_expand_mm) uses that library's schema and overrides its rows where it matches.
 *
 *   lora_shrink_offset, lokr_mix   the exact path of a generator's full-factor LoKr
 *                                  (core/lora/lokr.cpp, patch 0023), radium_lokr.hip
 *   leaky_relu, scale_add          the ESRGAN-family upscalers' activations and scaled residuals
 *                                  (plugins/esrgan), radium_elem.hip
 *   lora_expand_mm (a row)         a generator's LoRA expand with y updated in whole row runs,
 *                                  overriding libr4d's row of the op at bf16 (radium_lora_mm.hip)
 *
 * Schemas, constraints and priorities are radium's libr4d rows (r4d_rows.cpp), so the same row
 * resolves for the same geometry and the bytes are radium's.
 */
#include "rad_abi.h"
#include "rad_abi_layout.h"

#include <cstdint>

extern "C" {
int     radium_lora_shrink_offset(const RadArgs*, RadStream);
int     radium_lora_shrink_offset_wmma(const RadArgs*, RadStream);
int64_t radium_lora_shrink_wmma_scratch(const RadArgs*);
int     radium_lokr_mix(const RadArgs*, RadStream);
int     radium_leaky_relu(const RadArgs*, RadStream);
int     radium_scale_add(const RadArgs*, RadStream);
int     radium_lora_expand_mm(const RadArgs*, RadStream);
int     radium_attn_dense_h384(const RadArgs*, RadStream);
int     radium_mxfp4_merge_fp8(const RadArgs*, RadStream);
}

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define P_INT(k) { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_STR(k) { (k), RAD_P_STR, RAD_REQUIRED, 0 }
#define P_F64O(k) { (k), RAD_P_F64, RAD_OPTIONAL, 0 }
#define C_LE(k, v) { (k), RAD_C_LE, (long long)(v), nullptr }
#define C_GE(k, v) { (k), RAD_C_GE, (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_EQ(k, v) { (k), RAD_C_EQ, (long long)(v), nullptr }
#define C_IN(k, s) { (k), RAD_C_IN, 0, (s) }
#define NOTUNE nullptr, 0, nullptr

namespace {

/* radium's R4D_PRIO_LORA_TILED / R4D_PRIO_LORA_SCALAR. */
enum { kPrioTiled = 60, kPrioScalar = 50 };
/* radium's R4D_PRIO_ONLY: the one row of its op. */
enum { kPrioOnly = 50 };

const RadParamSpec pLoraShrinkOffset[] = { P_INT("M"), P_INT("K"), P_INT("R"), P_INT("S"),
                                           P_INT("group"), P_INT("group_offset"), P_STR("dtype") };
const RadOperandSpec oLoraShrink[] = {
    { "a", RAD_OPD_IN, 0 }, { "a_scale", RAD_OPD_IN, 1 }, { "slot", RAD_OPD_IN, 0 },
    { "lora_a", RAD_OPD_IN, 0 }, { "t", RAD_OPD_OUT, 0 },
};
const RadParamSpec pLokrMix[] = { P_INT("M"), P_INT("A"), P_INT("B"), P_INT("C"), P_INT("S"), P_STR("dtype") };
const RadOperandSpec oLokrMix[] = {
    { "t", RAD_OPD_IN, 0 }, { "slot", RAD_OPD_IN, 0 }, { "w1", RAD_OPD_IN, 0 }, { "y", RAD_OPD_INOUT, 0 },
};
const RadParamSpec pLeaky[] = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("slope") };
const RadParamSpec pScaleAdd[] = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("scale") };
const RadOperandSpec oUnary[] = { { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
const RadOperandSpec oScaleAdd[] = { { "x", RAD_OPD_IN, 0 }, { "r", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
const RadParamSpec pMxfp4MergeFp8[] = {
    P_INT("N"), P_INT("K"), P_INTO("R"), P_INTO("n_lokr"),
    P_INTO("row_offset"), P_INTO("seed_lo"), P_INTO("seed_hi"), P_INTO("stochastic"),
};
const RadOperandSpec oMxfp4MergeFp8[] = {
    { "mx_codes", RAD_OPD_IN, 0 },  { "mx_scales", RAD_OPD_IN, 0 },
    { "lora_b", RAD_OPD_IN, 1 },    { "lora_a", RAD_OPD_IN, 1 },
    { "lokr_desc", RAD_OPD_IN, 1 }, { "lokr_w1", RAD_OPD_IN, 1 }, { "lokr_w2", RAD_OPD_IN, 1 },
    { "out_w", RAD_OPD_OUT, 0 },    { "out_s", RAD_OPD_OUT, 0 },
};

const RadOpSchema kSchemas[] = {
    { "lora_shrink_offset", ROW(pLoraShrinkOffset), ROW(oLoraShrink),
      "lora_shrink whose activation scale is read at group (k + group_offset) / group: t[m, j] = "
      "sum_k x(m, k) A[slot[m], j, k]. Invalid slots leave t untouched." },
    { "lokr_mix", ROW(pLokrMix), ROW(oLokrMix),
      "y[m,i*C+k] += sum_j w1[slot[m],i,j]*t[m,j*C+k], f32 accumulate, one rounding to y dtype. "
      "Invalid slots leave y untouched." },
    { "leaky_relu", ROW(pLeaky), ROW(oUnary),
      "y = x >= 0 ? x : x * slope (slope 0.01 when absent), the product rounded once." },
    { "scale_add", ROW(pScaleAdd), ROW(oScaleAdd),
      "y = x * scale + r (scale 1 when absent): the product and the sum in f32, unfused, "
      "rounded once into y. A residual through its scale." },
    { "mxfp4_merge_fp8", ROW(pMxfp4MergeFp8), ROW(oMxfp4MergeFp8),
      "decode OCP MXFP4 base weight + FP32 LoKr + FP32 LoRA, quantise per 128x128 block to "
      "OCP E4M3FN directly in r4d.fp8.frag layout with BF16 block scales." },
};

const RadConstraint cLoraShrink[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32 fp8_e4m3 fp8_e5m2 i8"),
};
const RadConstraint cLoraShrinkWmmaQ[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "fp8_e4m3 fp8_e5m2 i8"), C_GE("group", 32), C_DIV("group", 32),
};
const RadConstraint cLokrMix[] = {
    C_GE("A", 1), C_LE("A", 65536), C_GE("B", 1), C_LE("B", 65536),
    C_GE("C", 1), C_LE("C", 1048576), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32"),
};
const RadConstraint cBf16Row[] = { C_IN("dtype", "bf16") };
const RadConstraint cLoraExpandMm[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576), C_IN("dtype", "bf16"),
};
const RadConstraint cAttnDenseH384[] = {
    C_EQ("head_dim", 384), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
const RadConstraint cMxfp4MergeFp8[] = {
    C_GE("N", 128), C_DIV("N", 128), C_GE("K", 128), C_DIV("K", 128),
};

const RadKernelInfo kRows[] = {
    { "lora_shrink_offset_scalar", "lora_shrink_offset", "gemm",
      "LoRA shrink with explicit activation scale offset", "positive group and 0 <= offset < group",
      "bf16 / f16 / f32 or scaled fp8 / i8 a; bf16 lora_a; i32 slot; f32 t",
      RAD_DOMAIN_DEVICE, kPrioScalar, ROW(cLoraShrink), NOTUNE,
      nullptr, nullptr, radium_lora_shrink_offset, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
    { "lora_shrink_offset_wmma", "lora_shrink_offset", "gemm",
      "LoRA shrink with explicit activation scale offset, tiled where aligned",
      "group and offset use 32-column tiles; otherwise scalar",
      "scaled fp8 / i8 a; bf16 lora_a; i32 slot; f32 t",
      RAD_DOMAIN_DEVICE, kPrioTiled, ROW(cLoraShrinkWmmaQ), NOTUNE,
      nullptr, nullptr, radium_lora_shrink_offset_wmma, radium_lora_shrink_wmma_scratch,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
    { "lokr_mix_scalar", "lokr_mix", "gemm",
      "exact Kronecker W1 mixing over W2 products; invalid slots leave output untouched",
      "positive A,B,C,S; strided input and output; f32 accumulation in j order",
      "f32 or bf16 t; f32 w1; i32 slot; bf16 / f16 / f32 y",
      RAD_DOMAIN_DEVICE, kPrioScalar, ROW(cLokrMix), NOTUNE,
      nullptr, nullptr, radium_lokr_mix, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
    { "leaky_relu_bf16", "leaky_relu", "elem", "x or x * slope",
      "any n; both row pitches read off the operands",
      "bf16 in and out, the product in f32 rounded once",
      RAD_DOMAIN_DEVICE, kPrioOnly, ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, radium_leaky_relu, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
    { "scale_add_bf16", "scale_add", "elem", "x * scale + r",
      "any n; the three row pitches read off the operands, y may alias x or r",
      "bf16 in and out, f32 product and sum unfused, one rounding",
      RAD_DOMAIN_DEVICE, kPrioOnly, ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, radium_scale_add, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
    /* lora_expand_mm is upstream libr4d's op (its schema); this row overrides libr4d's
     * lora_expand_mm_wmma at bf16 y with the same tile and bytes and a coalesced update of y. */
    { "lora_expand_mm_coalesced", "lora_expand_mm", "gemm",
      "y += scale * (bf16(t) B[slot]^T) per row, base rows untouched: libr4d's 128 x 256 WMMA tile, "
      "its accumulators through LDS 32 rows at a time so each wave updates whole 512-byte row runs",
      "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured, "
      "16-byte loads and stores where aligned",
      "f32 t and scale; bf16 lora_b; i32 slot; bf16 y",
      RAD_DOMAIN_DEVICE, kPrioTiled, ROW(cLoraExpandMm), NOTUNE,
      nullptr, nullptr, radium_lora_expand_mm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
    /* attn_dense is upstream libr4d's op (its schema); this row overrides libr4d's
     * attn_dense_h384_bf16 (prio 50) with a 64x32 FlashAttention tile and parallel online softmax. */
    { "attn_dense_h384_bf16_fast", "attn_dense", "attn",
      "one 384-wide head over every row of a segment: 64-query x 32-key FlashAttention tile",
      "head_dim 384, gqa 1, causal 0, bf16",
      "bf16 operands, f32 accumulate, one bf16 rounding",
      RAD_DOMAIN_DEVICE, kPrioTiled, ROW(cAttnDenseH384), NOTUNE,
      nullptr, nullptr, radium_attn_dense_h384, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
    { "mxfp4_merge_fp8_gfx12", "mxfp4_merge_fp8", "gemm",
      "fuse MXFP4 base weight + FP32 LoKr + FP32 LoRA into 128x128 block-scaled E4M3FN fragment layout",
      "N and K positive multiples of 128",
      "row-major MXFP4 codes+scales, optional FP32/BF16 LoRA & LoKr, fragment-order F8E4M3 + BF16 block scales",
      RAD_DOMAIN_DEVICE, kPrioOnly, ROW(cMxfp4MergeFp8), NOTUNE,
      nullptr, nullptr, radium_mxfp4_merge_fp8, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0 },
};

}  // namespace

extern "C" void radium_lokr_freed(const void* base, int64_t bytes);

RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
extern "C" void rad_plugin_freed(const void* base, int64_t bytes) {
    radium_lokr_freed(base, bytes);
}

extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo i = {
        RAD_PLUGIN_KERNEL, "libradium", "0.1",
        "radman's rows upstream libr4d lacks: the exact full-factor LoKr ops, leaky_relu, scale_add", "gfx1201",
    };
    return &i;
}

extern "C" int rad_kernel_schema_count(void) { return (int)(sizeof(kSchemas) / sizeof(kSchemas[0])); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < rad_kernel_schema_count() ? &kSchemas[i] : nullptr;
}
extern "C" int rad_kernel_count(void) { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kRows[i] : nullptr;
}
