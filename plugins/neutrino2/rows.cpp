#include <rad_abi.h>
#include <rad_abi_layout.h>

extern "C" {
int n2_embed(const RadArgs*, RadStream);
int n2_rmsnorm_r51(const RadArgs*, RadStream);
int n2_gate_r51_o(const RadArgs*, RadStream);
int n2_nf4_gemm(const RadArgs*, RadStream);
int n2_nf5_gemm(const RadArgs*, RadStream);
int n2_lmhead(const RadArgs*, RadStream);
int n2_router_topk(const RadArgs*, RadStream);
int n2_moe_gu_hyb(const RadArgs*, RadStream);
int n2_situ_r51_dn(const RadArgs*, RadStream);
int n2_moe_dn_hyb_reduce(const RadArgs*, RadStream);
int n2_fkv_store_seal(const RadArgs*, RadStream);
int n2_fkv_attn(const RadArgs*, RadStream);
int n2_e3_fuse_tap(const RadArgs*, RadStream);
int n2_e3_ctx_kv_store(const RadArgs*, RadStream);
int n2_e3_step_in(const RadArgs*, RadStream);
int n2_e3_rmsnorm(const RadArgs*, RadStream);
int n2_e3_attn(const RadArgs*, RadStream);
int n2_e3_swiglu(const RadArgs*, RadStream);
int n2_gather_i32(const RadArgs*, RadStream);
int n2_copy_plane(const RadArgs*, RadStream);
int n2_lora_init(const RadParam*, int, int, int, void**);
void n2_lora_fini(void*);
int n2_lora_add(const RadArgs*, RadStream);
}

namespace {
#define ARRAY(a) (a), int(sizeof(a) / sizeof((a)[0]))
#define IN(n)   {n, RAD_OPD_IN, 0}
#define OIN(n)  {n, RAD_OPD_IN, 1}
#define OUT(n)  {n, RAD_OPD_OUT, 0}
#define OOUT(n) {n, RAD_OPD_OUT, 1}
#define IO(n)   {n, RAD_OPD_INOUT, 0}
#define W(n)    {n, RAD_OPD_WEIGHT, 0}
#define OW(n)   {n, RAD_OPD_WEIGHT, 1}

const RadParamSpec pM[] = {{"M", RAD_P_INT, RAD_REQUIRED, 0}};
const RadParamSpec pFkv[] = {
    {"M", RAD_P_INT, RAD_REQUIRED, 0},
    {"layer", RAD_P_INT, RAD_REQUIRED, 0},
    {"max_blks", RAD_P_INT, RAD_REQUIRED, 0},
};
const RadParamSpec pSlot[] = {
    {"M", RAD_P_INT, RAD_REQUIRED, 0},
    {"slot", RAD_P_INT, RAD_REQUIRED, 0},
};
const RadParamSpec pWin[] = {
    {"M", RAD_P_INT, RAD_REQUIRED, 0},
    {"win", RAD_P_INT, RAD_REQUIRED, 0},
};
const RadParamSpec pE3Attn[] = {
    {"M", RAD_P_INT, RAD_REQUIRED, 0},
    {"win", RAD_P_INT, RAD_REQUIRED, 0},
    {"step_k", RAD_P_INT, RAD_REQUIRED, 0},
};
const RadParamSpec pCopyPlane[] = {
    {"M", RAD_P_INT, RAD_REQUIRED, 0},
    {"src_off", RAD_P_INT, RAD_REQUIRED, 0},
    {"dst_off", RAD_P_INT, RAD_REQUIRED, 0},
    {"src_stride", RAD_P_INT, RAD_REQUIRED, 0},
    {"dst_stride", RAD_P_INT, RAD_REQUIRED, 0},
};
const RadParamSpec pLoraAdd[] = {
    {"M", RAD_P_INT, RAD_REQUIRED, 0},
    {"path", RAD_P_STR, RAD_REQUIRED, 0},
    {"layer", RAD_P_INT, RAD_REQUIRED, 0},
    {"proj", RAD_P_INT, RAD_REQUIRED, 0},
};

const RadOperandSpec oEmbed[] = {
    IN("ids"), W("tier"), W("row"), W("t0"), W("q4_q"), W("q4_sc"),
    W("q3_q"), W("q3_sc"), W("tail_p"), W("tail_al"), W("lut"),
    W("Q"), W("sg"), W("norm"), OUT("out")
};
const RadOperandSpec oRmsR51[] = {
    IN("x"), W("norm"), W("sg"), W("Q"), OOUT("out_norm"), OUT("out_rot")
};
const RadOperandSpec oGateR51O[] = {
    IN("attn"), IN("ogate"), W("sg"), W("Q"), OUT("out_unrot"), OUT("out_rot")
};
const RadOperandSpec oNf4[] = {
    IN("x"), W("pay"), W("sc"), OIN("resid"), OW("eora_a"), OW("eora_b"),
    OUT("out"), OIN("x_unrot"), OOUT("u_tmp")
};
const RadOperandSpec oNf5[] = {
    IN("x"), W("pay"), W("sc"), OUT("out")
};
const RadOperandSpec oLmHead[] = {
    IN("x_norm"), IN("x_rot"), W("t1_pay"), W("t1_sc"),
    OW("t2_pay"), OW("t2_sc"), OW("t3_pay"), OW("t3_al"),
    W("t0_w"), W("lut"), W("inv_perm"), OUT("fwd_perm"), OUT("logits")
};
const RadOperandSpec oRouter[] = {
    IN("x"), W("w"), W("bias"), OUT("ids"), OUT("wts")
};
const RadOperandSpec oMoeGu[] = {
    IN("x_rot"), IN("ids"), W("gu_pay"), W("gu_al"), W("meta"), W("lut"), OUT("out")
};
const RadOperandSpec oSituDn[] = {
    IN("gu"), W("sg"), W("Q"), OUT("out")
};
const RadOperandSpec oMoeDn[] = {
    IN("dn_rot"), IN("ids"), IN("wts"), W("dn_pay"), W("dn_al"), W("meta"), W("lut"), OUT("out")
};
const RadOperandSpec oFkvStore[] = {
    IN("k"), IN("v"), IN("cu"), IN("pos"), IN("sidx"),
    IO("k_sink"), IO("v_sink"), IO("k_tail"), IO("v_tail"),
    IO("k_pay"), IO("v_pay"), IO("tok_sc"), IO("blk_stats"), IO("sealed_n")
};
const RadOperandSpec oFkvAttn[] = {
    IN("q"), IN("r"), W("rel_proj"), IN("sink"),
    IN("cu"), IN("pos"), IN("sidx"),
    IN("k_sink"), IN("v_sink"), IN("k_tail"), IN("v_tail"),
    IN("k_pay"), IN("v_pay"), IN("tok_sc"), IN("blk_stats"), IN("sealed_n"), OUT("out")
};
const RadOperandSpec oE3Fuse[] = {
    IN("taps"), OIN("src_ids"), W("tn0"), W("tn1"), W("tn2"), W("tn3"),
    W("fcw"), W("out_norm"), OUT("out")
};
const RadOperandSpec oE3CtxStore[] = {
    IN("k"), IN("v"), W("knorm"), IN("cu"), IN("pos"), IN("sidx"),
    IO("ctx_k"), IO("ctx_v")
};
const RadOperandSpec oE3StepIn[] = {
    IN("emb"), IN("aux"), W("bias"), W("gate"), OW("rec_norm"), OUT("out")
};
const RadOperandSpec oE3Rms[] = {
    IN("x"), W("w"), OUT("out")
};
const RadOperandSpec oE3Attn[] = {
    IN("q"), IN("k"), IN("v"), W("qnorm"), W("knorm"), IN("pos"), IN("sidx"),
    IN("ctx_k"), IN("ctx_v"), IO("self_k"), IO("self_v"), OUT("out")
};
const RadOperandSpec oE3Swiglu[] = {
    IN("gate"), IN("up"), OUT("out")
};
const RadOperandSpec oGatherI32[] = {
    IN("src"), IN("idx"), OUT("dst")
};
const RadOperandSpec oCopyPlane[] = {
    IN("src"), OUT("dst")
};
const RadOperandSpec oLoraAdd[] = {
    IN("x"), IO("y")
};

const RadOpSchema kSchemas[] = {
    {"n2_embed",            ARRAY(pM),      ARRAY(oEmbed),      "Neutrino-2 4-tier embed + R51_inv + embed_norm"},
    {"n2_rmsnorm_r51",      ARRAY(pM),      ARRAY(oRmsR51),     "Neutrino-2 RMSNorm + R51 rotation"},
    {"n2_gate_r51_o",       ARRAY(pM),      ARRAY(oGateR51O),   "Neutrino-2 sigmoid output gate + R51_o rotation"},
    {"n2_nf4_gemm",         ARRAY(pM),      ARRAY(oNf4),        "Neutrino-2 NF4 g128 GEMM (+ optional EoRA/resid)"},
    {"n2_nf5_gemm",         ARRAY(pM),      ARRAY(oNf5),        "Neutrino-2 NF5 g64 GEMM"},
    {"n2_lmhead",           ARRAY(pM),      ARRAY(oLmHead),     "Neutrino-2 4-tier / sub-vocab LM head + softcap"},
    {"n2_router_topk",      ARRAY(pM),      ARRAY(oRouter),     "Neutrino-2 router GEMM + sigmoid + top-8"},
    {"n2_moe_gu_hyb",       ARRAY(pM),      ARRAY(oMoeGu),      "Neutrino-2 MoE gate+up hybrid trellis r4..8 GEMM"},
    {"n2_situ_r51_dn",      ARRAY(pM),      ARRAY(oSituDn),     "Neutrino-2 SiTU + R51_dn rotation"},
    {"n2_moe_dn_hyb_reduce",ARRAY(pM),      ARRAY(oMoeDn),      "Neutrino-2 MoE down hybrid trellis r4..8 GEMM + reduce"},
    {"n2_fkv_store_seal",   ARRAY(pFkv),    ARRAY(oFkvStore),   "Fermion-KV store Tier-0/1 + seal Tier-2 K4V2"},
    {"n2_fkv_attn",         ARRAY(pFkv),    ARRAY(oFkvAttn),    "Fermion-KV 3-tier two-level block-skipping attention"},
    {"n2_e3_fuse_tap",      ARRAY(pSlot),   ARRAY(oE3Fuse),     "EAGLE-3 v2 per-channel tap fusion"},
    {"n2_e3_ctx_kv_store",  ARRAY(pWin),    ARRAY(oE3CtxStore), "EAGLE-3 v2 context KV store + NeoX RoPE"},
    {"n2_e3_step_in",       ARRAY(pM),      ARRAY(oE3StepIn),   "EAGLE-3 v2 step-0 / step-k input builder"},
    {"n2_e3_rmsnorm",       ARRAY(pM),      ARRAY(oE3Rms),      "EAGLE-3 v2 plain RMSNorm"},
    {"n2_e3_attn",          ARRAY(pE3Attn), ARRAY(oE3Attn),     "EAGLE-3 v2 QK-norm + RoPE + unified ctx+self GQA"},
    {"n2_e3_swiglu",        ARRAY(pM),      ARRAY(oE3Swiglu),   "EAGLE-3 v2 SwiGLU"},
    {"n2_gather_i32",       ARRAY(pM),      ARRAY(oGatherI32),  "Gather int32 vector by indices"},
    {"n2_copy_plane",       ARRAY(pCopyPlane), ARRAY(oCopyPlane), "Copy BF16 plane or strided tap slice"},
    {"n2_lora_add",         ARRAY(pLoraAdd),   ARRAY(oLoraAdd),   "Neutrino-2 combined N2LORA01 adapter add"},
};

#define ROW(name, group, f) {name, name, group, name, "Neutrino-2 RDNA4", "FV51", RAD_DOMAIN_DEVICE, 50, \
    nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0}
#define ROW_INIT(name, group, fi, ff, f) {name, name, group, name, "Neutrino-2 RDNA4", "FV51", RAD_DOMAIN_DEVICE, 50, \
    nullptr, 0, nullptr, 0, nullptr, fi, ff, f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0}

const RadKernelInfo kRows[] = {
    ROW("n2_embed",            "embed", n2_embed),
    ROW("n2_rmsnorm_r51",      "norm",  n2_rmsnorm_r51),
    ROW("n2_gate_r51_o",       "attn",  n2_gate_r51_o),
    ROW("n2_nf4_gemm",         "gemm",  n2_nf4_gemm),
    ROW("n2_nf5_gemm",         "gemm",  n2_nf5_gemm),
    ROW("n2_lmhead",           "head",  n2_lmhead),
    ROW("n2_router_topk",      "moe",   n2_router_topk),
    ROW("n2_moe_gu_hyb",       "moe",   n2_moe_gu_hyb),
    ROW("n2_situ_r51_dn",      "moe",   n2_situ_r51_dn),
    ROW("n2_moe_dn_hyb_reduce","moe",   n2_moe_dn_hyb_reduce),
    ROW("n2_fkv_store_seal",   "kv",    n2_fkv_store_seal),
    ROW("n2_fkv_attn",         "attn",  n2_fkv_attn),
    ROW("n2_e3_fuse_tap",      "draft", n2_e3_fuse_tap),
    ROW("n2_e3_ctx_kv_store",  "draft", n2_e3_ctx_kv_store),
    ROW("n2_e3_step_in",       "draft", n2_e3_step_in),
    ROW("n2_e3_rmsnorm",       "draft", n2_e3_rmsnorm),
    ROW("n2_e3_attn",          "draft", n2_e3_attn),
    ROW("n2_e3_swiglu",        "draft", n2_e3_swiglu),
    ROW("n2_gather_i32",       "draft", n2_gather_i32),
    ROW("n2_copy_plane",       "elem",  n2_copy_plane),
    ROW_INIT("n2_lora_add",    "lora",  n2_lora_init, n2_lora_fini, n2_lora_add),
};
} // namespace

RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
extern "C" const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, "libradneutrino2", "0.1",
        "Neutrino-2 FV51 + Fermion-KV + EAGLE-3 v2 kernels for RDNA4", "gfx1201"};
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
