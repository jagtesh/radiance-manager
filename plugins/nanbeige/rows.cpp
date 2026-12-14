#include <rad_abi.h>
#include <rad_abi_layout.h>
#include "rad_row_macros.h"

// The included R4D launch helper checks these before tracing a dispatch.
const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;

extern "C" int r4d_rad_attn_prefill_h128_gqa6_i8(const RadArgs*, RadStream);
extern "C" int r4d_rad_attn_decode_h128_gqa6_i8(const RadArgs*, RadStream);
extern "C" int64_t r4d_rad_attn_decode_h128_gqa6_i8_scratch(const RadArgs*);

namespace {
#define NAN_GEOMETRY C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 6), \
    C_EQ("block_size", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8")
const RadConstraint prefill[] = {NAN_GEOMETRY, C_EQ("causal", 1)};
const RadConstraint decode[] = {NAN_GEOMETRY, C_GE("causal", 0), C_LE("q_len", 10)};
const RadKernelInfo rows[] = {
    ROW_DEV_NOTUNE("attn_prefill_h128_gqa6_i8", "attn_paged", "attn",
        "causal prefill", "head_dim 128, GQA 6, block 16", "bf16 query, i8 KV, bf16 out",
        60, prefill, r4d_rad_attn_prefill_h128_gqa6_i8, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("attn_decode_h128_gqa6_i8", "attn_paged", "attn",
        "causal target or non-causal DFlash2 decode", "head_dim 128, GQA 6, block 16, q_len <= 10", "bf16 query, i8 KV, bf16 out",
        70, decode, r4d_rad_attn_decode_h128_gqa6_i8, r4d_rad_attn_decode_h128_gqa6_i8_scratch,
        nullptr, nullptr, nullptr)
};
}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
extern "C" const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, "libradnanbeige", "0.2.0",
        "Nanbeige 4.3 3B paged attention", "gfx1201"};
    return &info;
}
extern "C" int rad_kernel_count() { return 2; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &rows[i] : nullptr;
}

#include "r4d_args.h"
#include <rad_op_schemas.h>
// Use the upstream context-dependent split law, without a tuning override.
extern "C" void r4d_cfg_split(const RadArgs*, R4dSplitCfg* out) { out->splits = 0; }
extern "C" int rad_kernel_schema_count() { return 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i == 0 ? rad_op_schema_find("attn_paged") : nullptr;
}
