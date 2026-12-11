#include <rad_abi.h>
#include <rad_abi_layout.h>

extern "C" {
int zaya_cca(const RadArgs*, RadStream);
int zaya_residual(const RadArgs*, RadStream);
int zaya_route_in(const RadArgs*, RadStream);
int zaya_bias_gelu(const RadArgs*, RadStream);
int zaya_select(const RadArgs*, RadStream);
int zaya_cca_host(const RadArgs*, RadStream);
int zaya_residual_host(const RadArgs*, RadStream);
int zaya_route_in_host(const RadArgs*, RadStream);
int zaya_bias_gelu_host(const RadArgs*, RadStream);
int zaya_select_host(const RadArgs*, RadStream);
int zaya_sf_stage(const RadArgs*, RadStream);
int zaya_sf_cca(const RadArgs*, RadStream);
int zaya_sf_attention(const RadArgs*, RadStream);
int zaya_sf_save(const RadArgs*, RadStream);
int zaya_sf_gather(const RadArgs*, RadStream);
}

namespace {
#define ARRAY(a) (a), int(sizeof(a) / sizeof((a)[0]))
#define IN(n) {n, RAD_OPD_IN, 0}
#define OUT(n) {n, RAD_OPD_OUT, 0}
#define IO(n) {n, RAD_OPD_INOUT, 0}
#define W(n) {n, RAD_OPD_WEIGHT, 0}
#define OW(n) {n, RAD_OPD_WEIGHT, 1}
const RadParamSpec pRows[] = {{"M", RAD_P_INT, RAD_REQUIRED, 0}};
const RadOperandSpec oCca[] = {IN("q"), IN("k"), IN("current_v"), IN("delayed_v"),
    W("depth_weight"), W("depth_bias"), W("group_weight"), W("group_bias"), W("key_temp"),
    IO("history"), IN("cu_seqlens"), IN("state_slots"), IN("ctx_lens"),
    OUT("out_q"), OUT("out_k"), OUT("out_v")};
const RadOperandSpec oResidual[] = {IN("arm"), W("arm_scale"), W("arm_bias"),
    OW("residual_scale"), OW("residual_bias"), IO("residual")};
const RadOperandSpec oRouterIn[] = {IO("current"), W("bias"), IO("previous"), OW("depth_scale")};
const RadOperandSpec oBiasGelu[] = {IO("x"), W("bias")};
const RadOperandSpec oSelect[] = {IN("logits"), W("balance_bias"), OUT("expert_ids"), OUT("weights")};
#define OIN(n) {n, RAD_OPD_IN, 1}
const RadOperandSpec oSfStage[] = {
    IN("ids"), IN("positions"), IN("cu"), IN("decode_boundaries"),
    OUT("extended_ids"), OUT("extended_positions"), OUT("anchors"), OUT("bases")};
const RadOperandSpec oSfCca[] = {
    IN("q"), IN("k"), IN("current_v"), IN("delayed_v"),
    W("depth_weight"), W("depth_bias"), W("group_weight"), W("group_bias"), W("key_temp"),
    IO("history"), IN("cu"), IN("slots"), IN("positions"), OIN("anchors"),
    OUT("out_q"), OUT("out_k"), OUT("out_v")};
const RadOperandSpec oSfAttention[] = {
    IN("q"), IN("k"), IN("v"), IN("cache"), IN("block_table"), IN("bases"), OUT("partials"), IO("out")};
const RadOperandSpec oSfSave[] = {
    IN("hidden"), IN("seq_ids"), IN("bases"), OUT("saved"), OUT("saved_bases")};
const RadOperandSpec oSfGather[] = {
    IN("saved"), IN("saved_bases"), IN("seq_ids"), IN("cu"), IN("positions"), OUT("hidden")};
const RadOpSchema kSchemas[] = {
    {"zaya_cca", ARRAY(pRows), ARRAY(oCca), "ZAYA CCA, QK normalization, and delayed value state"},
    {"zaya_residual", ARRAY(pRows), ARRAY(oResidual), "ZAYA affine arm and FP32 residual"},
    {"zaya_route_in", ARRAY(pRows), ARRAY(oRouterIn), "Bias and cross-layer router state"},
    {"zaya_bias_gelu", ARRAY(pRows), ARRAY(oBiasGelu), "BF16 bias then exact GELU"},
    {"zaya_select", ARRAY(pRows), ARRAY(oSelect), "Balanced top-1 ranking with a skip class"},
    {"zaya_sf_stage", ARRAY(pRows), ARRAY(oSfStage), "Append one mask canvas per sequence"},
    {"zaya_sf_cca", ARRAY(pRows), ARRAY(oSfCca), "Causal rolling history and private canvas history"},
    {"zaya_sf_attention", ARRAY(pRows), ARRAY(oSfAttention), "Attention from masks to prefix and canvas"},
    {"zaya_sf_save", ARRAY(pRows), ARRAY(oSfSave), "Retain canvas hidden rows until verification completes"},
    {"zaya_sf_gather", ARRAY(pRows), ARRAY(oSfGather), "Select proposal rows by actual committed position"}
};
#define ROW(name, n, group, f, domain) {name, n, group, n, "ZAYA1.5 BF16 reference geometry", "BF16 and FP32",     domain, 50, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr,     f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0}
const RadKernelInfo kRows[] = {
    ROW("zaya_cca", "zaya_cca", "attn", zaya_cca, RAD_DOMAIN_DEVICE),
    ROW("zaya_cca_host", "zaya_cca", "attn", zaya_cca_host, RAD_DOMAIN_HOST),
    ROW("zaya_residual", "zaya_residual", "elem", zaya_residual, RAD_DOMAIN_DEVICE),
    ROW("zaya_residual_host", "zaya_residual", "elem", zaya_residual_host, RAD_DOMAIN_HOST),
    ROW("zaya_route_in", "zaya_route_in", "moe", zaya_route_in, RAD_DOMAIN_DEVICE),
    ROW("zaya_route_in_host", "zaya_route_in", "moe", zaya_route_in_host, RAD_DOMAIN_HOST),
    ROW("zaya_bias_gelu", "zaya_bias_gelu", "elem", zaya_bias_gelu, RAD_DOMAIN_DEVICE),
    ROW("zaya_bias_gelu_host", "zaya_bias_gelu", "elem", zaya_bias_gelu_host, RAD_DOMAIN_HOST),
    ROW("zaya_select", "zaya_select", "moe", zaya_select, RAD_DOMAIN_DEVICE),
    ROW("zaya_select_host", "zaya_select", "moe", zaya_select_host, RAD_DOMAIN_HOST),
    ROW("zaya_sf_stage", "zaya_sf_stage", "draft", zaya_sf_stage, RAD_DOMAIN_DEVICE),
    ROW("zaya_sf_cca", "zaya_sf_cca", "draft", zaya_sf_cca, RAD_DOMAIN_DEVICE),
    ROW("zaya_sf_attention", "zaya_sf_attention", "draft", zaya_sf_attention, RAD_DOMAIN_DEVICE),
    ROW("zaya_sf_save", "zaya_sf_save", "draft", zaya_sf_save, RAD_DOMAIN_DEVICE),
    ROW("zaya_sf_gather", "zaya_sf_gather", "draft", zaya_sf_gather, RAD_DOMAIN_DEVICE),
};
}

RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
extern "C" const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, "libradzaya", "0.2",
        "ZAYA1.5 reference kernels for Radman", "gfx1201"};
    return &info;
}
extern "C" int rad_kernel_schema_count() { return int(sizeof(kSchemas) / sizeof(kSchemas[0])); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < rad_kernel_schema_count() ? &kSchemas[i] : nullptr;
}
extern "C" int rad_kernel_count() { return int(sizeof(kRows) / sizeof(kRows[0])); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kRows[i] : nullptr;
}
