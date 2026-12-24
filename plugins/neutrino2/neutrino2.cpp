/* neutrino2 -- Fermion Research Neutrino-2 native 4.8 GB FV51 + Fermion-KV + EAGLE-3 v2 plugin.
 *
 * Serves the exact 4.84 GB packed FV51MAC1 weights + 137 MB FEAG3M01 EAGLE-3 v2 draft head +
 * 3-tier K4V2 Fermion-KV (~0.97 GiB at 131,072 tokens for all 8 full-attention layers), keeping
 * single-session 131K-context VRAM at ~6.2 GB.
 */
#include <arch/rad_arch.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace neutrino2 {

using namespace rad::arch;

static constexpr int kApps   = 48;
static constexpr int kLayers = 24;
static constexpr int kWidth  = 4;
static constexpr int kBlocks = 4;
static constexpr int kH      = 2304;
static constexpr int kF      = 1152;
static constexpr int kE      = 128;
static constexpr int kK      = 8;
static constexpr int kNH     = 24;
static constexpr int kKVH    = 8;
static constexpr int kHD     = 128;
static constexpr int kDR     = 16;
static constexpr int kExt    = 1024;
static constexpr int kWin    = 1024;
static constexpr int kRank   = 64;
static constexpr int kVR     = 200058;
static constexpr int kVN     = 201024;
static constexpr int kE3L    = 3;
static constexpr int kE3I    = 9216;
static constexpr int kE3Win[3] = { 1024, 8192, 1024 };
static constexpr int kFkvBlkSz   = 64;
static constexpr int kFkvSinkN   = 16;
static constexpr int kFkvTailCap = 1024;

static inline int phys_of(int a) {
    if (a < 6)  return a;
    if (a < 42) return 6 + (a - 6) % 12;
    return a - 24;
}

static inline int full_idx_of(int a) {
    /* Full layers are l in {5, 11, 17, 23} -> applications {5, 11, 17, 23, 29, 35, 41, 47} */
    switch (a) {
        case  5: return 0;
        case 11: return 1;
        case 17: return 2;
        case 23: return 3;
        case 29: return 4;
        case 35: return 5;
        case 41: return 6;
        case 47: return 7;
        default: return -1;
    }
}

static inline void block_counts(int ip, int* before, int* after, int* slot) {
    *slot = (ip % 6 == 0) ? ip / 6 : -1;
    if (ip == 0) *before = 0;
    else {
        int pushes = 0;
        for (int p : { 6, 12, 18 }) pushes += p < ip ? 1 : 0;
        *before = 1 + pushes;
    }
    *after = *before + (*slot >= 0 ? 1 : 0);
}

struct Layer {
    bool full = false, core = false;
    int n_mix = 1, n_state_attn = 0, n_state_mlp = 0, push_slot = -1;

    /* R51 rotations */
    rad_weight w_sg_attn = 0, w_Q_attn = 0;
    rad_weight w_sg_o = 0, w_Q_o = 0;
    rad_weight w_sg_gu = 0, w_Q_gu = 0;
    rad_weight w_sg_dn = 0, w_Q_dn = 0;

    /* Norms & AttnRes queries */
    rad_weight w_norm[3] = {}, w_mix[3] = {}, w_mlp_q = 0, w_mlp_norm = 0;

    /* Attention linears (NF4 or NF5 on core k/v) + EoRA on core q/o */
    rad_weight w_q_pay = 0, w_q_sc = 0, w_q_ea = 0, w_q_eb = 0;
    rad_weight w_k_pay = 0, w_k_sc = 0;
    rad_weight w_v_pay = 0, w_v_sc = 0;
    rad_weight w_r_pay = 0, w_r_sc = 0;
    rad_weight w_og_pay = 0, w_og_sc = 0;
    rad_weight w_o_pay = 0, w_o_sc = 0, w_o_ea = 0, w_o_eb = 0;

    /* Attention side tensors */
    rad_weight w_sink = 0, w_qscale = 0, w_rscale = 0, w_rel = 0;
    rad_weight w_dk = 0, w_dv = 0;
    rad_weight w_kconv = 0, w_vconv = 0, w_aconv = 0, w_mconv = 0;

    /* Core controllers */
    rad_weight w_msg[4] = {}, w_dx[4] = {}, w_cgain[4] = {}, w_cforget[4] = {};

    /* Router & MoE */
    rad_weight w_router = 0, w_rbias = 0;
    rad_weight w_gu_pay = 0, w_gu_al = 0, w_dn_pay = 0, w_dn_al = 0, w_moe_meta = 0;

    /* Ops */
    rad_op op_mix[3] = {}, op_mix3 = 0, op_msg4 = 0, op_msg[4] = {};
    rad_op op_ctl_fused[4] = {}, op_ctl_blend[4] = {}, ctl[4][12] = {};
    rad_op op_norm_r51[3] = {}, op_norm_r51_ctl[3] = {};
    rad_op op_q = 0, op_k = 0, op_v = 0, op_r = 0, op_og = 0, op_o = 0;
    rad_op op_lora[5] = {}; /* 0=q, 1=k, 2=v, 3=o, 4=og */
    rad_op op_sink = 0, op_dk = 0, op_dv = 0;
    rad_op op_kconv = 0, op_vconv = 0, op_aconv = 0, op_mconv = 0;
    rad_op op_aconv_add = 0, op_mconv_add = 0;
    rad_op op_qclip = 0, op_rclip = 0, op_kclip = 0, op_vnorm = 0;
    rad_op op_local_store = 0, op_local_attn = 0;
    rad_op op_gate_r51_o = 0;
    rad_op op_push_copy = 0, op_resid_copy = 0, op_attn_add = 0, op_mlp_add = 0;
    rad_op op_mlp_mix = 0, op_mlp_norm_r51 = 0, op_mlp_norm_r51_ctl = 0;
    rad_op op_router = 0, op_moe_gu = 0, op_situ_dn = 0, op_moe_dn = 0;
};

struct E3Layer {
    rad_weight w_dflare_norm = 0, w_in_norm = 0, w_post_norm = 0;
    rad_weight w_q_norm = 0, w_k_norm = 0, w_k_norm_ctx = 0;
    rad_weight w_q_pay = 0, w_q_sc = 0;
    rad_weight w_k_pay = 0, w_k_sc = 0;
    rad_weight w_v_pay = 0, w_v_sc = 0;
    rad_weight w_kc_pay = 0, w_kc_sc = 0;
    rad_weight w_vc_pay = 0, w_vc_sc = 0;
    rad_weight w_o_pay = 0, w_o_sc = 0;
    rad_weight w_g_pay = 0, w_g_sc = 0;
    rad_weight w_u_pay = 0, w_u_sc = 0;
    rad_weight w_d_pay = 0, w_d_sc = 0;

    rad_buf b_ctx_k = 0, b_ctx_v = 0;   /* PERSIST [S, win, 8, 128] f16 */
    rad_buf b_self_k = 0, b_self_v = 0; /* PERSIST [S, 16, 8, 128] f16 */

    rad_op op_fuse = 0, op_kc = 0, op_vc = 0, op_ctx_store = 0;
    rad_op op_in_norm = 0, op_q = 0, op_k = 0, op_v = 0, op_o = 0;
    rad_op op_post_norm = 0, op_gate = 0, op_up = 0, op_down = 0;
    std::vector<rad_op> op_attn_step; /* indexed by step_k = 0..max_spec-1 */
};

struct Model {
    Names nm{""};
    Geom g{};
    int64_t max_blks = 0;

    /* Global weights */
    rad_weight w_emb_tier = 0, w_emb_row = 0, w_emb_t0 = 0;
    rad_weight w_emb_q4_q = 0, w_emb_q4_sc = 0, w_emb_q3_q = 0, w_emb_q3_sc = 0;
    rad_weight w_emb_tail_p = 0, w_emb_tail_al = 0, w_emb_Q = 0, w_emb_sg = 0, w_emb_norm = 0;
    rad_weight w_vocab_lut = 0, w_exp_lut = 0;
    rad_weight w_hd_t1_pay = 0, w_hd_t1_sc = 0, w_hd_t2_pay = 0, w_hd_t2_sc = 0;
    rad_weight w_hd_t3_pay = 0, w_hd_t3_al = 0, w_hd_t0 = 0, w_hd_inv_perm = 0;
    rad_weight w_hd_Q = 0, w_hd_sg = 0, w_out_norm = 0, w_out_q = 0;

    /* KV groups (40 local sliding-window + 4 sconv streams) */
    rad_kvgroup kv_local = 0;
    rad_kvgroup cv_k = 0, cv_v = 0, cv_a = 0, cv_m = 0;

    /* Fermion-KV persistent buffers (8 full layers, ~0.97 GiB at 131K) */
    rad_buf fkv_ksink = 0, fkv_vsink = 0;
    rad_buf fkv_ktail = 0, fkv_vtail = 0;
    rad_buf fkv_kpay = 0, fkv_vpay = 0, fkv_toksc = 0, fkv_stats = 0, fkv_sealed = 0;
    rad_op  op_fkv_store[8] = {}, op_fkv_attn[8] = {};

    /* Trunk buffers */
    rad_buf b_s = 0, b_pre = 0, b_bank0 = 0, b_bank1 = 0, b_blk = 0;
    rad_buf b_y[3] = {}, b_h[3] = {}, b_hrot[3] = {}, b_cy[3] = {}, b_msg[4] = {};
    rad_buf b_gxm = 0, b_g1 = 0, b_gp = 0, b_fp = 0;
    rad_buf b_q = 0, b_k = 0, b_v = 0, b_r = 0, b_og = 0, b_sink = 0;
    rad_buf b_dk = 0, b_dv = 0, b_kcv = 0, b_vcv = 0;
    rad_buf b_qc = 0, b_kc = 0, b_vc = 0, b_rc = 0;
    rad_buf b_att = 0, b_ounrot = 0, b_orot = 0, b_ao = 0, b_ax = 0;
    rad_buf b_mx = 0, b_cym = 0, b_fm = 0, b_fm_rot = 0;
    rad_buf b_ids = 0, b_wts = 0, b_gu = 0, b_dn_rot = 0, b_mo = 0, b_zc = 0;
    rad_buf b_eora_u = 0;
    rad_buf b_yo = 0, b_yn = 0, b_yn_rot = 0, b_hout = 0, b_hout_rot = 0;
    rad_buf b_fwd_perm = 0, b_logits = 0;

    /* Global ops */
    rad_op op_embed = 0, op_pre_copy = 0, op_bank_cur_copy = 0, op_bank_blk_copy = 0, op_reset_copy = 0;
    rad_op op_out_mix = 0, op_out_norm_r51 = 0, op_gather_norm = 0, op_gather_rot = 0, op_lmhead = 0;
    rad_op op_lora_lm = 0;
    bool   lora_on = false;

    std::vector<Layer> layers;

    /* EAGLE-3 v2 drafter */
    bool e3_on = false;
    int  e3_depth = 0;
    rad_weight w_e3_tn[4] = {}, w_e3_fcw = 0;
    rad_weight w_e3_bias = 0, w_e3_gtgt = 0, w_e3_grec = 0;
    rad_weight w_e3_in_dflare = 0, w_e3_rec_norm = 0, w_e3_norm = 0;
    E3Layer e3_layers[kE3L];

    rad_buf b_taps = 0;        /* PERSIST [max_tok, 4, 2304] bf16: taps 17, 29, 41, 48 */
    rad_buf b_e3_prev = 0;     /* PERSIST [max_seqs, 2304] bf16: recurrent state */
    rad_buf b_e3_fused = 0;    /* [max_tok, 2304] bf16 */
    rad_buf b_e3_kc = 0, b_e3_vc = 0; /* [max_tok, 1024] bf16 */
    rad_buf b_e3_ids = 0, b_e3_pos = 0, b_e3_tap_idx = 0, b_e3_emb = 0, b_e3_cin = 0;
    rad_buf b_e3_h = 0, b_e3_hn = 0, b_e3_q = 0, b_e3_k = 0, b_e3_v = 0, b_e3_att = 0;
    rad_buf b_e3_gate = 0, b_e3_up = 0, b_e3_act = 0;
    rad_buf b_e3_out_n = 0, b_e3_out_r = 0;

    rad_op op_tap_copy[4] = {};
    rad_op op_e3_gather_tok = 0, op_e3_gather_pos = 0, op_e3_gather_tap = 0;
    rad_op op_e3_embed = 0, op_e3_fuse_in = 0;
    rad_op op_e3_step0 = 0, op_e3_stepk = 0, op_e3_swiglu = 0;
    rad_op op_e3_save_prev = 0, op_e3_final_norm_r51 = 0, op_e3_lmhead = 0;
};

static Model g_model[MAX_SLOTS];

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    if (rad_meta_geti(meta, "neutrino2_draft.num_hidden_layers", 0) == 3) {
        out->draft_depth = 6;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || rad_build_slot(ctx) >= MAX_SLOTS) return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    if (g.world != 1) {
        fprintf(stderr, "radiance: neutrino2: TP1 only (got world=%d)\n", g.world);
        return RAD_E_UNSUPPORTED;
    }

    const int64_t T = g.max_tok;
    const int64_t S = g.max_seqs;
    const int64_t NHD = kNH * kHD;   /* 3072 */
    const int64_t KVD = kKVH * kHD;  /* 1024 */
    const int64_t KVC = kKVH * kWidth; /* 32 */
    const int64_t NR  = kNH * kDR;   /* 384 */
    const int64_t max_ctx = g.max_ctx > 0 ? g.max_ctx : 131072;
    m.max_blks = (max_ctx + kFkvBlkSz - 1) / kFkvBlkSz;

    auto map_w = [&](rad_weight* dst, const char* rname, const char* ckpt_name, uint32_t dt,
                     std::initializer_list<int64_t> shp, RadWeightGroup grp) -> int {
        RAD_ARCH_TRY(map_copy(b, rname, ckpt_name));
        *dst = decl_w(b, rname, dt, shp, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        return *dst ? RAD_OK : RAD_E_INVAL;
    };

    /* ---- KV groups: 40 local sliding-window layers (i8 = 80 MiB) + 4 sconv streams */
    {
        RadKVGroupDecl ld{};
        ld.kind = RAD_KV_WINDOW;
        ld.dtype = RAD_I8;
        ld.window = kWin;
        ld.n_head_kv = kKVH;
        ld.head_dim = kHD;
        m.kv_local = rad_decl_kv_group(b, nm.f("kv_local"), &ld);
        if (!m.kv_local) return RAD_E_INVAL;

        const int64_t widths[4] = { KVD, KVD, kH, kH };
        rad_kvgroup* gs[4] = { &m.cv_k, &m.cv_v, &m.cv_a, &m.cv_m };
        const char* names[4] = { "conv_k", "conv_v", "conv_a", "conv_m" };
        for (int s = 0; s < 4; ++s) {
            RadKVGroupDecl cd{};
            cd.kind = RAD_KV_CONV;
            cd.dtype = RAD_BF16;
            cd.n_head_kv = 1;
            cd.head_dim = widths[s];
            cd.conv_width = kWidth;
            *gs[s] = rad_decl_kv_group(b, nm.f(names[s]), &cd);
            if (!*gs[s]) return RAD_E_INVAL;
        }
        for (int a = 0; a < kApps; ++a) {
            if (full_idx_of(a) < 0)
                RAD_ARCH_TRY(rad_bind_layer_kv(b, a, m.kv_local));
            for (rad_kvgroup cg : { m.cv_k, m.cv_v, m.cv_a, m.cv_m })
                RAD_ARCH_TRY(rad_bind_layer_kv(b, a, cg));
        }
    }

    /* ---- Fermion-KV persistent buffers (8 full layers: ~0.97 GiB at 131K for S=1) */
    {
        const int64_t tot_blks = S * 8 * kKVH * m.max_blks;
        m.fkv_ksink  = decl_b(b, nm.f("fkv.ksink"),  RAD_F16, {S, 8, kKVH, kFkvSinkN, kHD}, RAD_BUF_PERSIST);
        m.fkv_vsink  = decl_b(b, nm.f("fkv.vsink"),  RAD_F16, {S, 8, kKVH, kFkvSinkN, kHD}, RAD_BUF_PERSIST);
        m.fkv_ktail  = decl_b(b, nm.f("fkv.ktail"),  RAD_F16, {S, 8, kKVH, kFkvTailCap, kHD}, RAD_BUF_PERSIST);
        m.fkv_vtail  = decl_b(b, nm.f("fkv.vtail"),  RAD_F16, {S, 8, kKVH, kFkvTailCap, kHD}, RAD_BUF_PERSIST);
        m.fkv_kpay   = decl_b(b, nm.f("fkv.kpay"),   RAD_U8,  {tot_blks, 4096}, RAD_BUF_PERSIST);
        m.fkv_vpay   = decl_b(b, nm.f("fkv.vpay"),   RAD_U8,  {tot_blks, 2048}, RAD_BUF_PERSIST);
        m.fkv_toksc  = decl_b(b, nm.f("fkv.toksc"),  RAD_F16, {tot_blks, kFkvBlkSz * 2}, RAD_BUF_PERSIST);
        m.fkv_stats  = decl_b(b, nm.f("fkv.stats"),  RAD_F16, {tot_blks, 512}, RAD_BUF_PERSIST);
        m.fkv_sealed = decl_b(b, nm.f("fkv.sealed"), RAD_I32, {S, 8}, RAD_BUF_PERSIST);
    }

    /* ---- Trunk activation buffers */
    m.b_s      = decl_b(b, nm.f("S"),      RAD_BF16, {T, kH});
    m.b_pre    = decl_b(b, nm.f("pre"),    RAD_BF16, {T, kH});
    m.b_bank0  = decl_b(b, nm.f("bank0"),  RAD_BF16, {1, T, kH});
    m.b_bank1  = decl_b(b, nm.f("bank1"),  RAD_BF16, {T, kH});
    m.b_blk    = decl_b(b, nm.f("blocks"), RAD_BF16, {kBlocks, T, kH});
    for (int j = 0; j < 3; ++j) {
        m.b_y[j]    = decl_b(b, nm.f("mix%d", j),  RAD_BF16, {T, kH});
        m.b_h[j]    = decl_b(b, nm.f("norm%d", j), RAD_BF16, {T, kH});
        m.b_hrot[j] = decl_b(b, nm.f("hrot%d", j), RAD_F16,  {T, kH});
        m.b_cy[j]   = decl_b(b, nm.f("ctl%d", j),  RAD_BF16, {T, kH});
    }
    for (int j = 0; j < 4; ++j) m.b_msg[j] = decl_b(b, nm.f("msg%d", j), RAD_BF16, {T, kH});
    m.b_gxm = decl_b(b, nm.f("gxm"), RAD_BF16, {T, 2 * kH});
    m.b_g1  = decl_b(b, nm.f("g1"),  RAD_BF16, {T, kRank});
    m.b_gp  = decl_b(b, nm.f("gp"),  RAD_BF16, {T, kH});
    m.b_fp  = decl_b(b, nm.f("fp"),  RAD_BF16, {T, kH});
    m.b_q   = decl_b(b, nm.f("q"),   RAD_BF16, {T, NHD});
    m.b_k   = decl_b(b, nm.f("k"),   RAD_BF16, {T, KVD});
    m.b_v   = decl_b(b, nm.f("v"),   RAD_BF16, {T, KVD});
    m.b_r   = decl_b(b, nm.f("r"),   RAD_BF16, {T, NR});
    m.b_og  = decl_b(b, nm.f("og"),  RAD_BF16, {T, NHD});
    m.b_sink = decl_b(b, nm.f("sink"), RAD_BF16, {T, kNH});
    m.b_dk  = decl_b(b, nm.f("dk"),  RAD_BF16, {T, KVC});
    m.b_dv  = decl_b(b, nm.f("dv"),  RAD_BF16, {T, KVC});
    m.b_kcv = decl_b(b, nm.f("kcv"), RAD_BF16, {T, KVD});
    m.b_vcv = decl_b(b, nm.f("vcv"), RAD_BF16, {T, KVD});
    m.b_qc  = decl_b(b, nm.f("qc"),  RAD_BF16, {T, NHD});
    m.b_kc  = decl_b(b, nm.f("kc"),  RAD_BF16, {T, KVD});
    m.b_vc  = decl_b(b, nm.f("vc"),  RAD_BF16, {T, KVD});
    m.b_rc  = decl_b(b, nm.f("rc"),  RAD_BF16, {T, NR});
    m.b_att = decl_b(b, nm.f("att"), RAD_BF16, {T, NHD});
    m.b_ounrot = decl_b(b, nm.f("ounrot"), RAD_BF16, {T, NHD});
    m.b_orot   = decl_b(b, nm.f("orot"),   RAD_F16,  {T, NHD});
    m.b_ao  = decl_b(b, nm.f("ao"),  RAD_BF16, {T, kH});
    m.b_ax  = decl_b(b, nm.f("ax"),  RAD_BF16, {T, kH});
    m.b_mx  = decl_b(b, nm.f("mx"),  RAD_BF16, {T, kH});
    m.b_cym = decl_b(b, nm.f("cym"), RAD_BF16, {T, kH});
    m.b_fm  = decl_b(b, nm.f("fm"),  RAD_BF16, {T, kH});
    m.b_fm_rot = decl_b(b, nm.f("fm_rot"), RAD_F16, {T, kH});
    m.b_ids = decl_b(b, nm.f("ids"), RAD_I32, {T, kK});
    m.b_wts = decl_b(b, nm.f("wts"), RAD_F32, {T, kK});
    m.b_gu  = decl_b(b, nm.f("gu"),  RAD_F32, {T * kK, kH});
    m.b_dn_rot = decl_b(b, nm.f("dn_rot"), RAD_F16, {T * kK, kF});
    m.b_mo  = decl_b(b, nm.f("mo"),  RAD_BF16, {T, kH});
    m.b_zc  = decl_b(b, nm.f("zc"),  RAD_BF16, {T, kH});
    m.b_eora_u = decl_b(b, nm.f("eora_u"), RAD_F32, {T, 32});
    m.b_yo  = decl_b(b, nm.f("yo"),  RAD_BF16, {T, kH});
    m.b_yn  = decl_b(b, nm.f("yn"),  RAD_BF16, {T, kH});
    m.b_yn_rot = decl_b(b, nm.f("yn_rot"), RAD_BF16, {T, kH}); /* holds F16 bit pattern */
    m.b_hout = decl_b(b, nm.f("hout"), RAD_BF16, {g.max_logit_rows, kH});
    m.b_hout_rot = decl_b(b, nm.f("hout_rot"), RAD_BF16, {g.max_logit_rows, kH}); /* holds F16 bit pattern */
    m.b_fwd_perm = decl_b(b, nm.f("fwd_perm"), RAD_U32, {kVR});
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, kVN});

    for (rad_buf h : { m.b_s, m.b_pre, m.b_bank0, m.b_bank1, m.b_blk })
        RAD_ARCH_TRY(rad_buf_concurrent(b, h));
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- Global weights */
    RAD_ARCH_TRY(map_w(&m.w_emb_tier,   "embed.tier_of_tok", "embed.tier_of_tok", RAD_U8,  {kVR}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_row,    "embed.row_of_tok",  "embed.row_of_tok",  RAD_U32, {kVR}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_t0,     "embed.t0_w",        "embed.t0_w",        RAD_F32, {58, kH}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_q4_q,   "embed.q4_q",        "embed.q4_q",        RAD_U8,  {16384, 1152}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_q4_sc,  "embed.q4_sc",       "embed.q4_sc",       RAD_F16, {16384, 18}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_q3_q,   "embed.q3_q",        "embed.q3_q",        RAD_U8,  {32768, 864}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_q3_sc,  "embed.q3_sc",       "embed.q3_sc",       RAD_F16, {32768, 18}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_tail_p, "embed.tail_p",      "embed.tail_p",      RAD_U8,  {150848, 4, 126}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_tail_al,"embed.tail_al",     "embed.tail_al",     RAD_F16, {150848}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_Q,      "embed.Q",           "embed.Q",           RAD_F32, {9, 9}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_sg,     "embed.sg",          "embed.sg",          RAD_F32, {kH}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_emb_norm,   "embed.norm",        "side.embed_tokens.embed_norm.weight", RAD_F32, {kH}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_vocab_lut,  "vocab_lut_i8",      "vocab_lut_i8",      RAD_I8,  {1024, 4}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_exp_lut,    "exp_lut_i8",        "exp_lut_i8",        RAD_I8,  {1024, 4}, grp_model()));

    RAD_ARCH_TRY(map_w(&m.w_hd_t1_pay,  "head.t1_pay",       "head.t1_pay",       RAD_U8,  {37748736}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_t1_sc,   "head.t1_sc",        "head.t1_sc",        RAD_F16, {589824}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_t2_pay,  "head.t2_pay",       "head.t2_pay",       RAD_U8,  {56623104}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_t2_sc,   "head.t2_sc",        "head.t2_sc",        RAD_F16, {1179648}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_t3_pay,  "head.t3_pay",       "head.t3_pay",       RAD_U8,  {58576896}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_t3_al,   "head.t3_al",        "head.t3_al",        RAD_F16, {101696}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_t0,      "head.t0_w",         "head.t0_w",         RAD_F16, {58, kH}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_inv_perm,"head.inv_perm",     "head.inv_perm",     RAD_U32, {kVR}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_Q,       "head.Q",            "head.Q",            RAD_F32, {9, 9}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_hd_sg,      "head.sg",           "head.sg",           RAD_F32, {kH}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_out_norm,   "out.norm",          "side.norm.weight",  RAD_F32, {kH}, grp_model()));
    RAD_ARCH_TRY(map_w(&m.w_out_q,      "out.query",         "side.final_input.query", RAD_F32, {1, kH}, grp_model()));

    /* ---- Per-layer weights */
    m.layers.assign(kLayers, Layer{});
    for (int l = 0; l < kLayers; ++l) {
        Layer& L = m.layers[(size_t)l];
        L.full = (l == 5 || l == 11 || l == 17 || l == 23);
        L.core = (l >= 6 && l <= 17);
        L.n_mix = L.full ? 3 : 1;
        block_counts(l, &L.n_state_attn, &L.n_state_mlp, &L.push_slot);
        char lp[16], sp[64];
        std::snprintf(lp, sizeof lp, "L%02d", l);
        std::snprintf(sp, sizeof sp, "side.layers.%d", l);
        auto gl = grp_layer(l);

        auto lw = [&](rad_weight* dst, const char* rname, const std::string& ck, uint32_t dt,
                      std::initializer_list<int64_t> shp) -> int {
            return map_w(dst, nm.f("blk.%d.%s", l, rname), ck.c_str(), dt, shp, gl);
        };
        RAD_ARCH_TRY(lw(&L.w_sg_attn, "sg.attn", std::string(lp) + ".sg.attn_in", RAD_F32, {kH}));
        RAD_ARCH_TRY(lw(&L.w_Q_attn,  "Q.attn",  std::string(lp) + ".Q.attn_in",  RAD_F32, {9, 9}));
        RAD_ARCH_TRY(lw(&L.w_sg_o,    "sg.o",    std::string(lp) + ".sg.o_in",    RAD_F32, {NHD}));
        RAD_ARCH_TRY(lw(&L.w_Q_o,     "Q.o",     std::string(lp) + ".Q.o_in",     RAD_F32, {3, 3}));
        RAD_ARCH_TRY(lw(&L.w_sg_gu,   "sg.gu",   std::string(lp) + ".sg.gu",      RAD_F32, {kH}));
        RAD_ARCH_TRY(lw(&L.w_Q_gu,    "Q.gu",    std::string(lp) + ".Q.gu",       RAD_F32, {9, 9}));
        RAD_ARCH_TRY(lw(&L.w_sg_dn,   "sg.dn",   std::string(lp) + ".sg.dn",      RAD_F32, {kF}));
        RAD_ARCH_TRY(lw(&L.w_Q_dn,    "Q.dn",    std::string(lp) + ".Q.dn",       RAD_F32, {9, 9}));

        if (L.full) {
            static const char* nn[3] = { "q_input_layernorm", "k_input_layernorm", "v_input_layernorm" };
            for (int j = 0; j < 3; ++j)
                RAD_ARCH_TRY(lw(&L.w_norm[j], nm.f("n%d", j), std::string(sp) + "." + nn[j] + ".weight", RAD_F32, {kH}));
        } else {
            RAD_ARCH_TRY(lw(&L.w_norm[0], "n0", std::string(sp) + ".input_layernorm.weight", RAD_F32, {kH}));
        }
        RAD_ARCH_TRY(lw(&L.w_mlp_norm, "mlp_norm", std::string(sp) + ".post_attention_layernorm.weight", RAD_F32, {kH}));

        if (l > 0) {
            std::string qsrc = std::string(sp) + ".attention_input.query";
            for (int q = 0; q < L.n_mix; ++q) {
                const char* rn = nm.f("blk.%d.mixq%d", l, q);
                if (L.n_mix == 1) RAD_ARCH_TRY(map_copy(b, rn, qsrc.c_str()));
                else              RAD_ARCH_TRY(map_rows(b, rn, {{qsrc.c_str(), q, 1}}));
                L.w_mix[q] = decl_w(b, rn, RAD_F32, {1, kH}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
                if (!L.w_mix[q]) return RAD_E_INVAL;
            }
        }
        RAD_ARCH_TRY(lw(&L.w_mlp_q, "mlpq", std::string(sp) + ".mlp_input.query", RAD_F32, {1, kH}));

        /* Attention linears */
        RAD_ARCH_TRY(lw(&L.w_q_pay,  "q.pay",  std::string(lp) + ".attn.q.pay",   RAD_U8,  {3538944}));
        RAD_ARCH_TRY(lw(&L.w_q_sc,   "q.sc",   std::string(lp) + ".attn.q.sc",    RAD_F16, {55296}));
        RAD_ARCH_TRY(lw(&L.w_k_pay,  "k.pay",  std::string(lp) + ".attn.k.pay",   RAD_U8,  {L.core ? 1474560 : 1179648}));
        RAD_ARCH_TRY(lw(&L.w_k_sc,   "k.sc",   std::string(lp) + ".attn.k.sc",    RAD_F16, {L.core ? 36864 : 18432}));
        RAD_ARCH_TRY(lw(&L.w_v_pay,  "v.pay",  std::string(lp) + ".attn.v.pay",   RAD_U8,  {L.core ? 1474560 : 1179648}));
        RAD_ARCH_TRY(lw(&L.w_v_sc,   "v.sc",   std::string(lp) + ".attn.v.sc",    RAD_F16, {L.core ? 36864 : 18432}));
        RAD_ARCH_TRY(lw(&L.w_r_pay,  "r.pay",  std::string(lp) + ".attn.rel.pay", RAD_U8,  {442368}));
        RAD_ARCH_TRY(lw(&L.w_r_sc,   "r.sc",   std::string(lp) + ".attn.rel.sc",  RAD_F16, {6912}));
        RAD_ARCH_TRY(lw(&L.w_og_pay, "og.pay", std::string(lp) + ".attn.og.pay",  RAD_U8,  {3538944}));
        RAD_ARCH_TRY(lw(&L.w_og_sc,  "og.sc",  std::string(lp) + ".attn.og.sc",   RAD_F16, {55296}));
        RAD_ARCH_TRY(lw(&L.w_o_pay,  "o.pay",  std::string(lp) + ".attn.o.pay",   RAD_U8,  {3538944}));
        RAD_ARCH_TRY(lw(&L.w_o_sc,   "o.sc",   std::string(lp) + ".attn.o.sc",    RAD_F16, {55296}));
        if (L.core) {
            RAD_ARCH_TRY(lw(&L.w_q_ea, "q.ea", std::string(lp) + ".attn.q.eora_A", RAD_F16, {NHD, 32}));
            RAD_ARCH_TRY(lw(&L.w_q_eb, "q.eb", std::string(lp) + ".attn.q.eora_B", RAD_F16, {32, kH}));
            RAD_ARCH_TRY(lw(&L.w_o_ea, "o.ea", std::string(lp) + ".attn.o.eora_A", RAD_F16, {kH, 32}));
            RAD_ARCH_TRY(lw(&L.w_o_eb, "o.eb", std::string(lp) + ".attn.o.eora_B", RAD_F16, {32, NHD}));
        }

        /* Side attention tensors (converted to BF16 by pack-neutrino2-ckpt.py) */
        RAD_ARCH_TRY(lw(&L.w_sink,   "sink",   std::string(sp) + ".self_attn.sink_proj.weight", RAD_BF16, {kNH, kH}));
        RAD_ARCH_TRY(lw(&L.w_qscale, "qscale", std::string(sp) + ".self_attn.q_proj.norm.scale", RAD_BF16, {NHD}));
        RAD_ARCH_TRY(lw(&L.w_rscale, "rscale", std::string(sp) + ".self_attn.relative_position_bias.norm.scale", RAD_BF16, {NR}));
        RAD_ARCH_TRY(lw(&L.w_rel,    "rel",    std::string(sp) + ".self_attn.relative_position_bias.proj", RAD_BF16, {kDR, kExt}));
        if (L.full) {
            RAD_ARCH_TRY(lw(&L.w_dk, "dk", std::string(sp) + ".self_attn.k_proj.sconv.weight_proj.weight", RAD_BF16, {KVC, kH}));
            RAD_ARCH_TRY(lw(&L.w_dv, "dv", std::string(sp) + ".self_attn.v_proj.sconv.weight_proj.weight", RAD_BF16, {KVC, kH}));
        }
        RAD_ARCH_TRY(lw(&L.w_kconv, "kconv", std::string(sp) + ".self_attn.k_proj.sconv.weight", RAD_BF16, {KVD, kWidth}));
        RAD_ARCH_TRY(lw(&L.w_vconv, "vconv", std::string(sp) + ".self_attn.v_proj.sconv.weight", RAD_BF16, {KVD, kWidth}));
        RAD_ARCH_TRY(lw(&L.w_aconv, "aconv", std::string(sp) + ".post_attention_convolution.weight", RAD_BF16, {kH, kWidth}));
        RAD_ARCH_TRY(lw(&L.w_mconv, "mconv", std::string(sp) + ".post_mlp_convolution.weight", RAD_BF16, {kH, kWidth}));

        /* Router & MoE packed payloads */
        RAD_ARCH_TRY(lw(&L.w_router, "router", std::string(sp) + ".mlp.gate.weight", RAD_F16, {kE, kH}));
        {
            const char* rn = nm.f("blk.%d.rbias", l);
            RAD_ARCH_TRY(map_rows(b, rn, {{"router_bias", l, 1}}));
            L.w_rbias = decl_w(b, rn, RAD_F32, {kE}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
            if (!L.w_rbias) return RAD_E_INVAL;
        }
        /* Variable-size MoE payloads: read exact byte size from config metadata */
        {
            auto map_var_u8 = [&](rad_weight* dst, const char* rname, const std::string& ck) -> int {
                const char* rn = nm.f("blk.%d.%s", l, rname);
                RAD_ARCH_TRY(map_copy(b, rn, ck.c_str()));
                std::string mkey = "n2_bytes_" + ck;
                for (char& ch : mkey) if (ch == '.') ch = '_';
                int64_t nb = rad_meta_geti(meta, mkey.c_str(), 0);
                if (nb <= 0) return RAD_E_SHAPE;
                *dst = decl_w(b, rn, RAD_U8, {nb}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
                return *dst ? RAD_OK : RAD_E_INVAL;
            };
            RAD_ARCH_TRY(map_var_u8(&L.w_gu_pay, "moe.gu_pay", std::string(lp) + ".moe.gu_pay"));
            RAD_ARCH_TRY(map_var_u8(&L.w_dn_pay, "moe.dn_pay", std::string(lp) + ".moe.dn_pay"));
        }
        RAD_ARCH_TRY(lw(&L.w_gu_al,    "moe.gu_al", std::string(lp) + ".moe.gu_al", RAD_F16, {kE, kH}));
        RAD_ARCH_TRY(lw(&L.w_dn_al,    "moe.dn_al", std::string(lp) + ".moe.dn_al", RAD_F16, {kE, kH}));
        RAD_ARCH_TRY(lw(&L.w_moe_meta, "moe.meta",  std::string(lp) + ".moe.meta",  RAD_U32, {kE, 4}));

        /* Core controllers */
        if (L.core) {
            static const char* fn[4] = { "q", "k", "v", "mlp" };
            int i = l - 6;
            for (int j = 0; j < 4; ++j) {
                std::string cp = std::string(sp) + "." + fn[j] + "_message_gate.";
                RAD_ARCH_TRY(lw(&L.w_dx[j],      nm.f("c%d.d", j), cp + "down_proj.weight",         RAD_BF16, {kRank, 2 * kH}));
                RAD_ARCH_TRY(lw(&L.w_cgain[j],   nm.f("c%d.g", j), cp + "message_gate_proj.weight", RAD_BF16, {kH, kRank}));
                RAD_ARCH_TRY(lw(&L.w_cforget[j], nm.f("c%d.f", j), cp + "forget_gate_proj.weight",  RAD_BF16, {kH, kRank}));
                const char* mn = nm.f("blk.%d.msgq%d", l, j);
                RAD_ARCH_TRY(map_rows(b, mn, {{"side.message_input.query", i * 4 + j, 1}}));
                L.w_msg[j] = decl_w(b, mn, RAD_F32, {1, kH}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
                if (!L.w_msg[j]) return RAD_E_INVAL;
            }
        }
    }

    /* ---- Declare Ops ---- */
    auto ew = [&](const char* op, int64_t M, int64_t n, std::initializer_list<rad_buf> r, rad_buf w) {
        return rw(b, RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, M), RAD_INT("n", n), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS), r, {w});
    };
    auto copy_b = [&](rad_buf src, rad_buf dst) {
        return rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kH),
                                                  RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                            RAD_NOWEIGHTS), {src}, {dst});
    };
    auto mix = [&](int n_state, rad_buf cur, rad_weight q, rad_buf dst, rad_buf blk) {
        return rw(b, RAD_OP(b, "attn_res_mix", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kH),
                                                          RAD_INT("n_state", n_state), RAD_INT("n_query", 1),
                                                          RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(q)), {blk, cur}, {dst});
    };
    auto gemm = [&](int64_t N, int64_t K, rad_weight w, rad_buf src, rad_buf dst) {
        return rw(b, RAD_OP(b, "gemm_nt", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", N),
                                                     RAD_INT("K", K), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(w)), {src}, {dst});
    };
    auto rw_vec = [&](rad_op op, const std::vector<rad_buf>& r, const std::vector<rad_buf>& w) -> rad_op {
        if (!op) return 0;
        if (!r.empty() && rad_op_reads(b, op, r.data(), (int)r.size()) != RAD_OK) return 0;
        if (!w.empty() && rad_op_writes(b, op, w.data(), (int)w.size()) != RAD_OK) return 0;
        return op;
    };
    auto sconv = [&](rad_buf src, rad_weight w, rad_buf dst, int64_t n, int64_t heads, rad_buf dyn) {
        std::vector<rad_buf> r = { src };
        if (dyn) r.push_back(dyn);
        return rw_vec(RAD_OP(b, "sconv_res", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", n),
                                                        RAD_INT("width", kWidth), RAD_INT("heads", heads),
                                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(w)), r, {dst});
    };

    /* Global ops */
    {
        const rad_weight ew_arr[] = {
            m.w_emb_tier, m.w_emb_row, m.w_emb_t0, m.w_emb_q4_q, m.w_emb_q4_sc,
            m.w_emb_q3_q, m.w_emb_q3_sc, m.w_emb_tail_p, m.w_emb_tail_al, m.w_vocab_lut,
            m.w_emb_Q, m.w_emb_sg, m.w_emb_norm
        };
        const RadParam ps[] = { RAD_RANGE("M", 1, T) };
        m.op_embed = rw(b, rad_decl_op(b, "n2_embed", ps, 1, ew_arr, 13), {}, {m.b_s});
    }
    auto copy_plane_op = [&](rad_buf src, rad_buf dst, int64_t so, int64_t doff, int64_t ss, int64_t ds) {
        const RadParam ps[] = {
            RAD_RANGE("M", 1, T), RAD_INT("src_off", so), RAD_INT("dst_off", doff),
            RAD_INT("src_stride", ss), RAD_INT("dst_stride", ds)
        };
        return rw(b, rad_decl_op(b, "n2_copy_plane", ps, 5, nullptr, 0), {src}, {dst});
    };
    m.op_pre_copy      = copy_b(m.b_s, m.b_pre);
    m.op_bank_cur_copy = copy_b(m.b_s, m.b_bank1);
    m.op_bank_blk_copy = copy_plane_op(m.b_blk, m.b_bank0, 2 * T * kH, 0, kH, kH);
    m.op_reset_copy    = copy_b(m.b_pre, m.b_s);
    m.op_out_mix       = mix(kBlocks, m.b_s, m.w_out_q, m.b_yo, m.b_blk);
    {
        const rad_weight ws[] = { m.w_out_norm, m.w_hd_sg, m.w_hd_Q };
        const RadParam ps[] = { RAD_RANGE("M", 1, T) };
        m.op_out_norm_r51 = rw(b, rad_decl_op(b, "n2_rmsnorm_r51", ps, 1, ws, 3), {m.b_yo}, {m.b_yn, m.b_yn_rot});
    }
    m.op_gather_norm = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                                 RAD_INT("n", kH), RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS), {m.b_yn}, {m.b_hout});
    m.op_gather_rot  = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                                 RAD_INT("n", kH), RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS), {m.b_yn_rot}, {m.b_hout_rot});
    {
        const rad_weight ws[] = {
            m.w_hd_t1_pay, m.w_hd_t1_sc, m.w_hd_t2_pay, m.w_hd_t2_sc,
            m.w_hd_t3_pay, m.w_hd_t3_al, m.w_hd_t0, m.w_vocab_lut, m.w_hd_inv_perm
        };
        const RadParam ps[] = { RAD_RANGE("M", 1, g.max_logit_rows) };
        m.op_lmhead = rw(b, rad_decl_op(b, "n2_lmhead", ps, 1, ws, 9),
                         {m.b_hout, m.b_hout_rot}, {m.b_fwd_perm, m.b_logits});
    }

    const char* lora_path = rad_param_gets(meta->options, meta->n_options, "lora", "");
    m.lora_on = (lora_path && *lora_path != '\0');
    if (m.lora_on) {
        const RadParam plm[] = {
            RAD_RANGE("M", 1, T),
            RAD_STR("path", lora_path),
            RAD_INT("layer", 0),
            RAD_INT("proj", 5),
        };
        m.op_lora_lm = rw(b, rad_decl_op(b, "n2_lora_add", plm, 4, nullptr, 0),
                          {m.b_hout, m.b_logits}, {m.b_logits});
    }

    /* Fermion-KV ops for the 8 full-attention applications */
    for (int fl = 0; fl < 8; ++fl) {
        const int a_map[8] = { 5, 11, 17, 23, 29, 35, 41, 47 };
        int ip = phys_of(a_map[fl]);
        const RadParam ps[] = { RAD_RANGE("M", 1, T), RAD_INT("layer", fl), RAD_INT("max_blks", m.max_blks) };
        m.op_fkv_store[fl] = rw(b, rad_decl_op(b, "n2_fkv_store_seal", ps, 3, nullptr, 0),
                                {m.b_kc, m.b_vc},
                                {m.fkv_ksink, m.fkv_vsink, m.fkv_ktail, m.fkv_vtail,
                                 m.fkv_kpay, m.fkv_vpay, m.fkv_toksc, m.fkv_stats, m.fkv_sealed});
        const rad_weight rw_rel[] = { m.layers[(size_t)ip].w_rel };
        m.op_fkv_attn[fl] = rw(b, rad_decl_op(b, "n2_fkv_attn", ps, 3, rw_rel, 1),
                               {m.b_qc, m.b_rc, m.b_sink,
                                m.fkv_ksink, m.fkv_vsink, m.fkv_ktail, m.fkv_vtail,
                                m.fkv_kpay, m.fkv_vpay, m.fkv_toksc, m.fkv_stats, m.fkv_sealed},
                               {m.b_att});
    }

    /* Per-layer ops */
    for (int l = 0; l < kLayers; ++l) {
        Layer& L = m.layers[(size_t)l];
        if (l > 0) {
            for (int q = 0; q < L.n_mix; ++q)
                L.op_mix[q] = mix(L.n_state_attn, m.b_s, L.w_mix[q], m.b_y[q], m.b_blk);
        }
        auto decl_norm_r51 = [&](rad_buf src, rad_weight nw, int j) {
            const rad_weight ws[] = { nw, L.w_sg_attn, L.w_Q_attn };
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            return rw(b, rad_decl_op(b, "n2_rmsnorm_r51", ps, 1, ws, 3), {src}, {m.b_h[j], m.b_hrot[j]});
        };
        if (l == 0) {
            L.op_norm_r51[0] = decl_norm_r51(m.b_s, L.w_norm[0], 0);
        } else if (L.full) {
            for (int j = 0; j < 3; ++j) {
                L.op_norm_r51[j]     = decl_norm_r51(m.b_y[j],  L.w_norm[j], j);
                L.op_norm_r51_ctl[j] = decl_norm_r51(m.b_cy[j], L.w_norm[j], j);
            }
        } else {
            L.op_norm_r51[0] = decl_norm_r51(m.b_y[0], L.w_norm[0], 0);
            for (int j = 0; j < 3; ++j)
                L.op_norm_r51_ctl[j] = decl_norm_r51(m.b_cy[j], L.w_norm[0], j);
        }

        auto decl_nf4 = [&](rad_buf xrot, rad_weight pay, rad_weight sc, rad_weight ea, rad_weight eb,
                            rad_buf xunrot, rad_buf out) {
            std::vector<rad_weight> ws = { pay, sc };
            std::vector<rad_buf> r = { xrot };
            std::vector<rad_buf> w = { out };
            if (ea && eb) {
                ws.push_back(ea); ws.push_back(eb);
                r.push_back(xunrot);
                w.push_back(m.b_eora_u);
            }
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            return rw_vec(rad_decl_op(b, "n2_nf4_gemm", ps, 1, ws.data(), (int)ws.size()), r, w);
        };
        L.op_q  = decl_nf4(m.b_hrot[0], L.w_q_pay, L.w_q_sc, L.w_q_ea, L.w_q_eb, m.b_h[0], m.b_q);
        L.op_r  = decl_nf4(m.b_hrot[0], L.w_r_pay, L.w_r_sc, 0, 0, 0, m.b_r);
        L.op_og = decl_nf4(m.b_hrot[0], L.w_og_pay, L.w_og_sc, 0, 0, 0, m.b_og);
        if (m.lora_on) {
            auto decl_lora = [&](int proj, rad_buf x, rad_buf y) {
                const RadParam pl[] = {
                    RAD_RANGE("M", 1, T),
                    RAD_STR("path", lora_path),
                    RAD_INT("layer", l),
                    RAD_INT("proj", proj),
                };
                return rw(b, rad_decl_op(b, "n2_lora_add", pl, 4, nullptr, 0), {x, y}, {y});
            };
            L.op_lora[0] = decl_lora(0, m.b_h[0], m.b_q);
            L.op_lora[1] = decl_lora(1, m.b_h[1], m.b_k);
            L.op_lora[2] = decl_lora(2, m.b_h[2], m.b_v);
            L.op_lora[3] = decl_lora(3, m.b_ounrot, m.b_ao);
            L.op_lora[4] = decl_lora(4, m.b_h[0], m.b_og);
        }
        if (L.core) {
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            const rad_weight wk[] = { L.w_k_pay, L.w_k_sc };
            const rad_weight wv[] = { L.w_v_pay, L.w_v_sc };
            L.op_k = rw(b, rad_decl_op(b, "n2_nf5_gemm", ps, 1, wk, 2), {m.b_hrot[1]}, {m.b_k});
            L.op_v = rw(b, rad_decl_op(b, "n2_nf5_gemm", ps, 1, wv, 2), {m.b_hrot[2]}, {m.b_v});
        } else {
            L.op_k = decl_nf4(m.b_hrot[1], L.w_k_pay, L.w_k_sc, 0, 0, 0, m.b_k);
            L.op_v = decl_nf4(m.b_hrot[2], L.w_v_pay, L.w_v_sc, 0, 0, 0, m.b_v);
        }
        L.op_sink = gemm(kNH, kH, L.w_sink, m.b_h[0], m.b_sink);
        if (L.full) {
            L.op_dk = gemm(KVC, kH, L.w_dk, m.b_h[1], m.b_dk);
            L.op_dv = gemm(KVC, kH, L.w_dv, m.b_h[2], m.b_dv);
        }
        L.op_kconv = sconv(m.b_k, L.w_kconv, m.b_kcv, KVD, L.full ? kKVH : 0, L.full ? m.b_dk : 0);
        L.op_vconv = sconv(m.b_v, L.w_vconv, m.b_vcv, KVD, L.full ? kKVH : 0, L.full ? m.b_dv : 0);
        L.op_aconv = sconv(m.b_ao, L.w_aconv, m.b_ax, kH, 0, 0);
        L.op_mconv = sconv(m.b_mo, L.w_mconv, m.b_zc, kH, 0, 0);

        const double qclip = 22.627416997969522, rclip = 8.0, floorv = 8192.0, alpha = 0.1;
        if (L.full) {
            L.op_qclip = rw(b, RAD_OP(b, "l2_clip", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", NHD),
                                                               RAD_INT("group", kHD), RAD_F64("threshold", qclip),
                                                               RAD_STR("dtype", "bf16"), RAD_F64("floor", floorv),
                                                               RAD_F64("alpha", alpha)), RAD_WEIGHTS(L.w_qscale)),
                            {m.b_q}, {m.b_qc});
            L.op_rclip = rw(b, RAD_OP(b, "l2_clip", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", NR),
                                                               RAD_INT("group", kDR), RAD_F64("threshold", rclip),
                                                               RAD_STR("dtype", "bf16"), RAD_F64("floor", floorv),
                                                               RAD_F64("alpha", alpha)), RAD_WEIGHTS(L.w_rscale)),
                            {m.b_r}, {m.b_rc});
        } else {
            L.op_qclip = rw(b, RAD_OP(b, "l2_clip", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", NHD),
                                                               RAD_INT("group", kHD), RAD_F64("threshold", qclip),
                                                               RAD_STR("dtype", "bf16")), RAD_WEIGHTS(L.w_qscale)),
                            {m.b_q}, {m.b_qc});
            L.op_rclip = rw(b, RAD_OP(b, "l2_clip", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", NR),
                                                               RAD_INT("group", kDR), RAD_F64("threshold", rclip),
                                                               RAD_STR("dtype", "bf16")), RAD_WEIGHTS(L.w_rscale)),
                            {m.b_r}, {m.b_rc});
        }
        L.op_kclip = rw(b, RAD_OP(b, "l2_clip", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", KVD),
                                                           RAD_INT("group", kHD), RAD_F64("threshold", qclip),
                                                           RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                        {m.b_kcv}, {m.b_kc});
        L.op_vnorm = rw(b, RAD_OP(b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, T * kKVH), RAD_INT("n", kHD),
                                                           RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS), {m.b_vcv}, {m.b_vc});

        if (!L.full) {
            L.op_local_attn = rw(b, RAD_OP(b, "attn_paged_rel", RAD_PARAMS(RAD_RANGE("q_len", 1, T),
                                                                           RAD_INT("head_dim", kHD),
                                                                           RAD_INT("gqa", kNH / kKVH),
                                                                           RAD_INT("block_size", RAD_KV_BLOCK),
                                                                           RAD_INT("causal", 1),
                                                                           RAD_INT("window", kWin),
                                                                           RAD_STR("q_dtype", "bf16"),
                                                                           RAD_STR("kv_dtype", "i8"),
                                                                           RAD_INT("max_ctx", max_ctx),
                                                                           RAD_INT("n_head", kNH),
                                                                           RAD_INT("max_seqs", S),
                                                                           RAD_INT("d_rel", kDR),
                                                                           RAD_INT("extent", kWin)),
                                           RAD_WEIGHTS(L.w_rel)), {m.b_qc, m.b_rc, m.b_sink}, {m.b_att});
            const int64_t kv_bs = rad_kv_block_size(b, m.kv_local);
            L.op_local_store = rw(b, RAD_OP(b, "kv_store", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHD),
                                                                      RAD_INT("n_head_kv", kKVH),
                                                                      RAD_INT("block_size", kv_bs),
                                                                      RAD_STR("kv_dtype", "i8")), RAD_NOWEIGHTS),
                                  {m.b_kc, m.b_vc}, {});
        }
        {
            const rad_weight ws[] = { L.w_sg_o, L.w_Q_o };
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            L.op_gate_r51_o = rw(b, rad_decl_op(b, "n2_gate_r51_o", ps, 1, ws, 2),
                                 {m.b_att, m.b_og}, {m.b_ounrot, m.b_orot});
        }
        L.op_o = decl_nf4(m.b_orot, L.w_o_pay, L.w_o_sc, L.w_o_ea, L.w_o_eb, m.b_ounrot, m.b_ao);

        if (L.push_slot >= 0) {
            L.op_push_copy  = copy_plane_op(m.b_s, m.b_blk, 0, (int64_t)L.push_slot * T * kH, kH, kH);
            L.op_resid_copy = copy_b(m.b_ax, m.b_s);
        } else {
            L.op_attn_add = ew("add", T, kH, {m.b_s, m.b_ax}, m.b_s);
        }
        L.op_mlp_add = ew("add", T, kH, {m.b_s, m.b_zc}, m.b_s);

        L.op_mlp_mix = mix(L.n_state_mlp, m.b_s, L.w_mlp_q, m.b_mx, m.b_blk);
        {
            const rad_weight ws[] = { L.w_mlp_norm, L.w_sg_gu, L.w_Q_gu };
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            L.op_mlp_norm_r51     = rw(b, rad_decl_op(b, "n2_rmsnorm_r51", ps, 1, ws, 3), {m.b_mx},  {m.b_fm, m.b_fm_rot});
            L.op_mlp_norm_r51_ctl = rw(b, rad_decl_op(b, "n2_rmsnorm_r51", ps, 1, ws, 3), {m.b_cym}, {m.b_fm, m.b_fm_rot});
        }
        {
            const rad_weight ws[] = { L.w_router, L.w_rbias };
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            L.op_router = rw(b, rad_decl_op(b, "n2_router_topk", ps, 1, ws, 2), {m.b_fm}, {m.b_ids, m.b_wts});
        }
        {
            const rad_weight ws[] = { L.w_gu_pay, L.w_gu_al, L.w_moe_meta, m.w_exp_lut };
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            L.op_moe_gu = rw(b, rad_decl_op(b, "n2_moe_gu_hyb", ps, 1, ws, 4), {m.b_fm_rot, m.b_ids}, {m.b_gu});
        }
        {
            const rad_weight ws[] = { L.w_sg_dn, L.w_Q_dn };
            const RadParam ps[] = { RAD_RANGE("M", 1, T * kK) };
            L.op_situ_dn = rw(b, rad_decl_op(b, "n2_situ_r51_dn", ps, 1, ws, 2), {m.b_gu}, {m.b_dn_rot});
        }
        {
            const rad_weight ws[] = { L.w_dn_pay, L.w_dn_al, L.w_moe_meta, m.w_exp_lut };
            const RadParam ps[] = { RAD_RANGE("M", 1, T) };
            L.op_moe_dn = rw(b, rad_decl_op(b, "n2_moe_dn_hyb_reduce", ps, 1, ws, 4),
                             {m.b_dn_rot, m.b_ids, m.b_wts}, {m.b_mo});
        }

        if (L.core) {
            for (int j = 0; j < 4; ++j) {
                rad_buf x = j < 3 ? m.b_y[L.full ? j : 0] : m.b_mx;
                rad_buf y = j < 3 ? m.b_cy[j] : m.b_cym;
                rad_buf msg = m.b_msg[j];
                L.op_msg[j] = mix(1, m.b_bank1, L.w_msg[j], msg, m.b_bank0);
                /* Use libr4d's fused loop_ctl / loop_ctl_blend */
                const RadParam pf[] = { RAD_RANGE("M", 1, std::min<int64_t>(T, 16)), RAD_INT("n", kH),
                                        RAD_INT("rank", kRank), RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16") };
                const rad_weight wf[] = { L.w_dx[j], L.w_cgain[j], L.w_cforget[j] };
                L.op_ctl_fused[j] = rw(b, rad_decl_op(b, "loop_ctl", pf, 5, wf, 3), {x, msg}, {y});

                L.ctl[j][0] = rw(b, RAD_OP(b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kH),
                                                                    RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                                           RAD_NOWEIGHTS), {x}, {m.b_gxm});
                L.ctl[j][1] = rw(b, RAD_OP(b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kH),
                                                                    RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                                           RAD_NOWEIGHTS), {msg}, {m.b_gxm});
                L.ctl[j][2] = gemm(kRank, 2 * kH, L.w_dx[j], m.b_gxm, m.b_g1);
                L.ctl[j][3] = gemm(kH, kRank, L.w_cgain[j], m.b_g1, m.b_gp);
                L.ctl[j][5] = gemm(kH, kRank, L.w_cforget[j], m.b_g1, m.b_fp);
                const RadParam pb[] = { RAD_RANGE("M", 1, T), RAD_INT("n", kH), RAD_STR("dtype", "bf16") };
                L.op_ctl_blend[j] = rw(b, rad_decl_op(b, "loop_ctl_blend", pb, 3, nullptr, 0),
                                       {x, msg, m.b_gp, m.b_fp}, {y});
            }
        }
    }

    /* ---- EAGLE-3 v2 Drafter (RAD_DRAFT_SERIAL) ---- */
    if (ctx->max_spec > 0 && rad_ctx_draft_head(ctx) &&
        rad_meta_geti(meta, "neutrino2_draft.num_hidden_layers", 0) == kE3L) {
        m.e3_on = true;
        m.e3_depth = ctx->max_spec;
        auto dg = grp_layer(kLayers);

        for (int i = 0; i < 4; ++i)
            RAD_ARCH_TRY(map_w(&m.w_e3_tn[i], nm.f("e3.tn%d", i), nm.ckpt("draft.tap_norm.%d", i), RAD_F32, {kH}, dg));
        RAD_ARCH_TRY(map_w(&m.w_e3_fcw,       "e3.fcw",      "draft.fuse_ch_weight",    RAD_F32, {4, 4, kH}, dg));
        RAD_ARCH_TRY(map_w(&m.w_e3_bias,      "e3.bias",     "draft.step_bias",         RAD_F32, {kH}, dg));
        RAD_ARCH_TRY(map_w(&m.w_e3_gtgt,      "e3.gtgt",     "draft.gate_tgt",          RAD_F32, {kH}, dg));
        RAD_ARCH_TRY(map_w(&m.w_e3_grec,      "e3.grec",     "draft.gate_rec",          RAD_F32, {kH}, dg));
        RAD_ARCH_TRY(map_w(&m.w_e3_in_dflare, "e3.indfl",    "draft.input_dflare_norm", RAD_F32, {kH}, dg));
        RAD_ARCH_TRY(map_w(&m.w_e3_rec_norm,  "e3.recnorm",  "draft.rec_norm",          RAD_F32, {kH}, dg));
        RAD_ARCH_TRY(map_w(&m.w_e3_norm,      "e3.norm",     "draft.norm.weight",       RAD_F32, {kH}, dg));

        m.b_taps   = decl_b(b, nm.f("e3.taps"),   RAD_BF16, {T, 4 * kH}, RAD_BUF_PERSIST);
        m.b_e3_prev = decl_b(b, nm.f("e3.prev"),  RAD_BF16, {S, kH}, RAD_BUF_PERSIST);
        m.b_e3_fused = decl_b(b, nm.f("e3.fused"), RAD_BF16, {T, kH});
        m.b_e3_kc  = decl_b(b, nm.f("e3.kc"),     RAD_BF16, {T, KVD});
        m.b_e3_vc  = decl_b(b, nm.f("e3.vc"),     RAD_BF16, {T, KVD});
        m.b_e3_ids = decl_b(b, nm.f("e3.ids"),    RAD_I32,  {S}, RAD_BUF_PERSIST);
        m.b_e3_pos = decl_b(b, nm.f("e3.pos"),    RAD_I32,  {S}, RAD_BUF_PERSIST);
        m.b_e3_tap_idx = decl_b(b, nm.f("e3.tidx"), RAD_I32, {S}, RAD_BUF_PERSIST);
        m.b_e3_emb = decl_b(b, nm.f("e3.emb"),    RAD_BF16, {S, kH});
        m.b_e3_cin = decl_b(b, nm.f("e3.cin"),    RAD_BF16, {S, kH});
        m.b_e3_h   = decl_b(b, nm.f("e3.h"),      RAD_BF16, {S, kH});
        m.b_e3_hn  = decl_b(b, nm.f("e3.hn"),     RAD_BF16, {S, kH});
        m.b_e3_q   = decl_b(b, nm.f("e3.q"),      RAD_BF16, {S, NHD});
        m.b_e3_k   = decl_b(b, nm.f("e3.k"),      RAD_BF16, {S, KVD});
        m.b_e3_v   = decl_b(b, nm.f("e3.v"),      RAD_BF16, {S, KVD});
        m.b_e3_att = decl_b(b, nm.f("e3.att"),    RAD_BF16, {S, NHD});
        m.b_e3_gate = decl_b(b, nm.f("e3.gate"),  RAD_BF16, {S, kE3I});
        m.b_e3_up   = decl_b(b, nm.f("e3.up"),    RAD_BF16, {S, kE3I});
        m.b_e3_act  = decl_b(b, nm.f("e3.act"),   RAD_BF16, {S, kE3I});
        m.b_e3_out_n = decl_b(b, nm.f("e3.outn"), RAD_BF16, {S, kH});
        m.b_e3_out_r = decl_b(b, nm.f("e3.outr"), RAD_F16,  {S, kH});

        for (int ti = 0; ti < 4; ++ti)
            m.op_tap_copy[ti] = copy_plane_op(ti < 3 ? m.b_s : m.b_yn, m.b_taps, 0, (int64_t)ti * kH, kH, 4 * kH);
        {
            const RadParam ps[] = { RAD_RANGE("M", 1, S) };
            m.op_e3_gather_tok = rw(b, rad_decl_op(b, "n2_gather_i32", ps, 1, nullptr, 0), {}, {m.b_e3_ids});
            m.op_e3_gather_pos = rw(b, rad_decl_op(b, "n2_gather_i32", ps, 1, nullptr, 0), {}, {m.b_e3_pos});
            m.op_e3_gather_tap = rw(b, rad_decl_op(b, "n2_gather_i32", ps, 1, nullptr, 0), {}, {m.b_e3_tap_idx});
        }
        {
            const rad_weight ew_arr[] = {
                m.w_emb_tier, m.w_emb_row, m.w_emb_t0, m.w_emb_q4_q, m.w_emb_q4_sc,
                m.w_emb_q3_q, m.w_emb_q3_sc, m.w_emb_tail_p, m.w_emb_tail_al, m.w_vocab_lut,
                m.w_emb_Q, m.w_emb_sg, m.w_emb_norm
            };
            const RadParam ps[] = { RAD_RANGE("M", 1, S) };
            m.op_e3_embed = rw(b, rad_decl_op(b, "n2_embed", ps, 1, ew_arr, 13), {m.b_e3_ids}, {m.b_e3_emb});
        }
        {
            const rad_weight ws[] = { m.w_e3_tn[0], m.w_e3_tn[1], m.w_e3_tn[2], m.w_e3_tn[3], m.w_e3_fcw, m.w_e3_in_dflare };
            const RadParam ps[] = { RAD_RANGE("M", 1, S), RAD_INT("slot", 3) };
            m.op_e3_fuse_in = rw(b, rad_decl_op(b, "n2_e3_fuse_tap", ps, 2, ws, 6), {m.b_taps, m.b_e3_tap_idx}, {m.b_e3_cin});
        }
        {
            const rad_weight ws0[] = { m.w_e3_bias, m.w_e3_gtgt };
            const rad_weight wsk[] = { m.w_e3_bias, m.w_e3_grec, m.w_e3_rec_norm };
            const RadParam ps[] = { RAD_RANGE("M", 1, S) };
            m.op_e3_step0 = rw(b, rad_decl_op(b, "n2_e3_step_in", ps, 1, ws0, 2), {m.b_e3_emb, m.b_e3_cin}, {m.b_e3_h});
            m.op_e3_stepk = rw(b, rad_decl_op(b, "n2_e3_step_in", ps, 1, wsk, 3), {m.b_e3_emb, m.b_e3_prev}, {m.b_e3_h});
        }
        {
            const RadParam ps[] = { RAD_RANGE("M", 1, S) };
            m.op_e3_swiglu = rw(b, rad_decl_op(b, "n2_e3_swiglu", ps, 1, nullptr, 0), {m.b_e3_gate, m.b_e3_up}, {m.b_e3_act});
        }
        m.op_e3_save_prev = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", kH),
                                                               RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                                         RAD_NOWEIGHTS), {m.b_e3_h}, {m.b_e3_prev});
        {
            const rad_weight ws[] = { m.w_e3_norm, m.w_hd_sg, m.w_hd_Q };
            const RadParam ps[] = { RAD_RANGE("M", 1, S) };
            m.op_e3_final_norm_r51 = rw(b, rad_decl_op(b, "n2_rmsnorm_r51", ps, 1, ws, 3),
                                        {m.b_e3_h}, {m.b_e3_out_n, m.b_e3_out_r});
        }
        {
            /* Sub-vocab 32,826 LM head (Tier 1 + Tier 0 only!) */
            const rad_weight ws[] = { m.w_hd_t1_pay, m.w_hd_t1_sc, m.w_hd_t0, m.w_vocab_lut, m.w_hd_inv_perm };
            const RadParam ps[] = { RAD_RANGE("M", 1, S) };
            m.op_e3_lmhead = rw(b, rad_decl_op(b, "n2_lmhead", ps, 1, ws, 5),
                                {m.b_e3_out_n, m.b_e3_out_r}, {m.b_fwd_perm, m.b_logits});
        }

        for (int l = 0; l < kE3L; ++l) {
            E3Layer& E = m.e3_layers[l];
            auto elg = grp_layer(kLayers + l);
            auto ew_map = [&](rad_weight* dst, const char* rn, const char* ck, uint32_t dt,
                              std::initializer_list<int64_t> shp) -> int {
                return map_w(dst, nm.f("e3.%d.%s", l, rn), nm.ckpt("draft.E%d.%s", l, ck), dt, shp, elg);
            };
            RAD_ARCH_TRY(ew_map(&E.w_dflare_norm, "dfl",  "dflare_norm", RAD_F32, {kH}));
            RAD_ARCH_TRY(ew_map(&E.w_in_norm,     "in",   "in_norm",     RAD_F32, {kH}));
            RAD_ARCH_TRY(ew_map(&E.w_post_norm,   "post", "post_norm",   RAD_F32, {kH}));
            RAD_ARCH_TRY(ew_map(&E.w_q_norm,      "qn",   "q_norm",      RAD_F32, {kHD}));
            RAD_ARCH_TRY(ew_map(&E.w_k_norm,      "kn",   "k_norm",      RAD_F32, {kHD}));
            RAD_ARCH_TRY(ew_map(&E.w_k_norm_ctx,  "knc",  "k_norm_ctx",  RAD_F32, {kHD}));
            RAD_ARCH_TRY(ew_map(&E.w_q_pay,  "qp",  "attn.q_proj.pay",     RAD_U8,  {3538944}));
            RAD_ARCH_TRY(ew_map(&E.w_q_sc,   "qs",  "attn.q_proj.sc",      RAD_F16, {55296}));
            RAD_ARCH_TRY(ew_map(&E.w_k_pay,  "kp",  "attn.k_proj.pay",     RAD_U8,  {1179648}));
            RAD_ARCH_TRY(ew_map(&E.w_k_sc,   "ks",  "attn.k_proj.sc",      RAD_F16, {18432}));
            RAD_ARCH_TRY(ew_map(&E.w_v_pay,  "vp",  "attn.v_proj.pay",     RAD_U8,  {1179648}));
            RAD_ARCH_TRY(ew_map(&E.w_v_sc,   "vs",  "attn.v_proj.sc",      RAD_F16, {18432}));
            RAD_ARCH_TRY(ew_map(&E.w_kc_pay, "kcp", "attn.k_proj_ctx.pay", RAD_U8,  {1179648}));
            RAD_ARCH_TRY(ew_map(&E.w_kc_sc,  "kcs", "attn.k_proj_ctx.sc",  RAD_F16, {18432}));
            RAD_ARCH_TRY(ew_map(&E.w_vc_pay, "vcp", "attn.v_proj_ctx.pay", RAD_U8,  {1179648}));
            RAD_ARCH_TRY(ew_map(&E.w_vc_sc,  "vcs", "attn.v_proj_ctx.sc",  RAD_F16, {18432}));
            RAD_ARCH_TRY(ew_map(&E.w_o_pay,  "op",  "attn.o_proj.pay",     RAD_U8,  {3538944}));
            RAD_ARCH_TRY(ew_map(&E.w_o_sc,   "os",  "attn.o_proj.sc",      RAD_F16, {55296}));
            RAD_ARCH_TRY(ew_map(&E.w_g_pay,  "gp",  "mlp.gate_proj.pay",   RAD_U8,  {10616832}));
            RAD_ARCH_TRY(ew_map(&E.w_g_sc,   "gs",  "mlp.gate_proj.sc",    RAD_F16, {165888}));
            RAD_ARCH_TRY(ew_map(&E.w_u_pay,  "up",  "mlp.up_proj.pay",     RAD_U8,  {10616832}));
            RAD_ARCH_TRY(ew_map(&E.w_u_sc,   "us",  "mlp.up_proj.sc",      RAD_F16, {165888}));
            RAD_ARCH_TRY(ew_map(&E.w_d_pay,  "dp",  "mlp.down_proj.pay",   RAD_U8,  {10616832}));
            RAD_ARCH_TRY(ew_map(&E.w_d_sc,   "ds",  "mlp.down_proj.sc",    RAD_F16, {165888}));

            E.b_ctx_k  = decl_b(b, nm.f("e3.%d.ck", l), RAD_F16, {S, kE3Win[l], kKVH, kHD}, RAD_BUF_PERSIST);
            E.b_ctx_v  = decl_b(b, nm.f("e3.%d.cv", l), RAD_F16, {S, kE3Win[l], kKVH, kHD}, RAD_BUF_PERSIST);
            E.b_self_k = decl_b(b, nm.f("e3.%d.sk", l), RAD_F16, {S, 16, kKVH, kHD}, RAD_BUF_PERSIST);
            E.b_self_v = decl_b(b, nm.f("e3.%d.sv", l), RAD_F16, {S, 16, kKVH, kHD}, RAD_BUF_PERSIST);

            {
                const rad_weight ws[] = { m.w_e3_tn[0], m.w_e3_tn[1], m.w_e3_tn[2], m.w_e3_tn[3], m.w_e3_fcw, E.w_dflare_norm };
                const RadParam ps[] = { RAD_RANGE("M", 1, T), RAD_INT("slot", l) };
                E.op_fuse = rw(b, rad_decl_op(b, "n2_e3_fuse_tap", ps, 2, ws, 6), {m.b_taps}, {m.b_e3_fused});
            }
            auto e3_nf4 = [&](int64_t max_m, rad_buf x, rad_weight pay, rad_weight sc, rad_buf resid, rad_buf out) {
                const rad_weight ws[] = { pay, sc };
                const RadParam ps[] = { RAD_RANGE("M", 1, max_m) };
                std::vector<rad_buf> r = { x };
                if (resid) r.push_back(resid);
                return rw_vec(rad_decl_op(b, "n2_nf4_gemm", ps, 1, ws, 2), r, {out});
            };
            E.op_kc = e3_nf4(T, m.b_e3_fused, E.w_kc_pay, E.w_kc_sc, 0, m.b_e3_kc);
            E.op_vc = e3_nf4(T, m.b_e3_fused, E.w_vc_pay, E.w_vc_sc, 0, m.b_e3_vc);
            {
                const rad_weight ws[] = { E.w_k_norm_ctx };
                const RadParam ps[] = { RAD_RANGE("M", 1, T), RAD_INT("win", kE3Win[l]) };
                E.op_ctx_store = rw(b, rad_decl_op(b, "n2_e3_ctx_kv_store", ps, 2, ws, 1),
                                    {m.b_e3_kc, m.b_e3_vc}, {E.b_ctx_k, E.b_ctx_v});
            }
            {
                const RadParam ps[] = { RAD_RANGE("M", 1, S) };
                E.op_in_norm   = rw(b, rad_decl_op(b, "n2_e3_rmsnorm", ps, 1, &E.w_in_norm, 1), {m.b_e3_h}, {m.b_e3_hn});
                E.op_post_norm = rw(b, rad_decl_op(b, "n2_e3_rmsnorm", ps, 1, &E.w_post_norm, 1), {m.b_e3_h}, {m.b_e3_hn});
            }
            E.op_q    = e3_nf4(S, m.b_e3_hn,  E.w_q_pay, E.w_q_sc, 0, m.b_e3_q);
            E.op_k    = e3_nf4(S, m.b_e3_hn,  E.w_k_pay, E.w_k_sc, 0, m.b_e3_k);
            E.op_v    = e3_nf4(S, m.b_e3_hn,  E.w_v_pay, E.w_v_sc, 0, m.b_e3_v);
            E.op_o    = e3_nf4(S, m.b_e3_att, E.w_o_pay, E.w_o_sc, m.b_e3_h, m.b_e3_h);
            E.op_gate = e3_nf4(S, m.b_e3_hn,  E.w_g_pay, E.w_g_sc, 0, m.b_e3_gate);
            E.op_up   = e3_nf4(S, m.b_e3_hn,  E.w_u_pay, E.w_u_sc, 0, m.b_e3_up);
            E.op_down = e3_nf4(S, m.b_e3_act, E.w_d_pay, E.w_d_sc, m.b_e3_h, m.b_e3_h);

            E.op_attn_step.resize((size_t)m.e3_depth);
            for (int sk = 0; sk < m.e3_depth; ++sk) {
                const rad_weight ws[] = { E.w_q_norm, E.w_k_norm };
                const RadParam ps[] = { RAD_RANGE("M", 1, S), RAD_INT("win", kE3Win[l]), RAD_INT("step_k", sk) };
                E.op_attn_step[(size_t)sk] = rw(b, rad_decl_op(b, "n2_e3_attn", ps, 3, ws, 2),
                                                {m.b_e3_q, m.b_e3_k, m.b_e3_v, E.b_ctx_k, E.b_ctx_v},
                                                {E.b_self_k, E.b_self_v, m.b_e3_att});
            }
        }

        RadDrafterDecl dd{};
        dd.name = "neutrino2-eagle3";
        dd.kind = RAD_DRAFT_SERIAL;
        dd.depth = m.e3_depth;
        dd.proposal = 0; /* sampler reads m.b_logits directly */
        RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
    }

    return RAD_OK;
}

/* ================================================================== Runtime Step */

static void issue_sconv(RadCtx* c, const RadBatch* batch, rad_op op, rad_weight w,
                        rad_kvgroup cg, int a, rad_buf x, rad_buf dyn, rad_buf y) {
    const int64_t T = batch->n_tok, S = batch->n_seq;
    const RadKVGroupBatch* cv = kv_batch(batch, cg);
    const int32_t* idx = cv ? cv->state_index : nullptr;
    int64_t D = 0, DT = 0;
    batch_split(batch, &D, &DT);
    const int64_t P = S - D;
    if (D > 0)
        RAD_ISSUE_N(c, op, DT, brows(x, DT), RAD_W(w), kv_cache(cg, a),
                    praw(batch->cu_seqlens, RAD_I32, D + 1), dyn ? brows(dyn, DT) : RAD_NONE,
                    praw(idx, RAD_I32, D), praw(batch->ctx_lens, RAD_I32, D),
                    praw(batch->num_accepted, RAD_I32, D), brows(y, DT));
    if (P > 0)
        RAD_ISSUE_N(c, op, T, brows(x, T), RAD_W(w), kv_cache(cg, a),
                    praw(batch->cu_seqlens + D, RAD_I32, P + 1), dyn ? brows(dyn, T) : RAD_NONE,
                    praw(idx ? idx + D : nullptr, RAD_I32, P), praw(batch->ctx_lens + D, RAD_I32, P),
                    RAD_NONE, brows(y, T));
}

static void run_control(RadCtx* c, const Model& m, const Layer& L, int j,
                        rad_buf x, rad_buf msg, rad_buf y, int64_t T) {
    if (T <= 16 && L.op_ctl_fused[j]) {
        RAD_ISSUE_N(c, L.op_ctl_fused[j], T, brows(x, T), brows(msg, T),
                    RAD_W(L.w_dx[j]), RAD_W(L.w_cgain[j]), RAD_W(L.w_cforget[j]), brows(y, T));
        return;
    }
    RAD_ISSUE_N(c, L.ctl[j][0], T, brows(x, T), RAD_NONE, bcol(m.b_gxm, 0, kH, T));
    RAD_ISSUE_N(c, L.ctl[j][1], T, brows(msg, T), RAD_NONE, bcol(m.b_gxm, kH, kH, T));
    RAD_ISSUE_N(c, L.ctl[j][2], T, brows(m.b_gxm, T), RAD_W(L.w_dx[j]), brows(m.b_g1, T));
    RAD_ISSUE_N(c, L.ctl[j][3], T, brows(m.b_g1, T), RAD_W(L.w_cgain[j]), brows(m.b_gp, T));
    RAD_ISSUE_N(c, L.ctl[j][5], T, brows(m.b_g1, T), RAD_W(L.w_cforget[j]), brows(m.b_fp, T));
    RAD_ISSUE_N(c, L.op_ctl_blend[j], T, brows(x, T), brows(msg, T),
                brows(m.b_gp, T), brows(m.b_fp, T), brows(y, T));
}

static void run_layer(RadCtx* c, const Model& m, const RadBatch* batch, int a, bool control) {
    const int ip = phys_of(a);
    const Layer& L = m.layers[(size_t)ip];
    const int64_t T = batch->n_tok;
    const int64_t MT = m.g.max_tok;
    const int64_t n_seq = batch->n_seq;
    const RadKVGroupBatch* cv_ref = kv_batch(batch, m.cv_a);
    const int32_t* sidx = cv_ref ? cv_ref->state_index : nullptr;

    /* 1. Attention input mix + controller + fused RMSNorm+R51 */
    if (ip == 0) {
        RAD_ISSUE_N(c, L.op_norm_r51[0], T, brows(m.b_s, T),
                    RAD_W(L.w_norm[0]), RAD_W(L.w_sg_attn), RAD_W(L.w_Q_attn),
                    brows(m.b_h[0], T), brows(m.b_hrot[0], T));
    } else {
        for (int q = 0; q < L.n_mix; ++q)
            RAD_ISSUE_N(c, L.op_mix[q], T, RAD_B_N(m.b_blk, 0, L.n_state_attn), brows(m.b_s, T),
                        RAD_NONE, RAD_W(L.w_mix[q]), RAD_NONE, brows(m.b_y[q], T));
        if (control) {
            for (int j = 0; j < 4; ++j)
                RAD_ISSUE_N(c, L.op_msg[j], T, RAD_B_N(m.b_bank0, 0, 1), brows(m.b_bank1, T),
                            RAD_NONE, RAD_W(L.w_msg[j]), RAD_NONE, brows(m.b_msg[j], T));
            for (int j = 0; j < 3; ++j) {
                rad_buf src = m.b_y[L.full ? j : 0];
                run_control(c, m, L, j, src, m.b_msg[j], m.b_cy[j], T);
                RAD_ISSUE_N(c, L.op_norm_r51_ctl[j], T, brows(m.b_cy[j], T),
                            RAD_W(L.w_norm[L.full ? j : 0]), RAD_W(L.w_sg_attn), RAD_W(L.w_Q_attn),
                            brows(m.b_h[j], T), brows(m.b_hrot[j], T));
            }
        } else {
            for (int j = 0; j < L.n_mix; ++j)
                RAD_ISSUE_N(c, L.op_norm_r51[j], T, brows(m.b_y[j], T),
                            RAD_W(L.w_norm[j]), RAD_W(L.w_sg_attn), RAD_W(L.w_Q_attn),
                            brows(m.b_h[j], T), brows(m.b_hrot[j], T));
        }
    }

    const int ik = (L.full || control) ? 1 : 0;
    const int iv = (L.full || control) ? 2 : 0;

    /* 2. Q, K, V, R, OG, Sink, dynamic taps */
    RAD_ISSUE_N(c, L.op_q, T, brows(m.b_hrot[0], T), RAD_W(L.w_q_pay), RAD_W(L.w_q_sc), RAD_NONE,
                L.core ? RAD_W(L.w_q_ea) : RAD_NONE, L.core ? RAD_W(L.w_q_eb) : RAD_NONE,
                brows(m.b_q, T), L.core ? brows(m.b_h[0], T) : RAD_NONE, L.core ? brows(m.b_eora_u, T) : RAD_NONE);
    if (L.core) {
        RAD_ISSUE_N(c, L.op_k, T, brows(m.b_hrot[ik], T), RAD_W(L.w_k_pay), RAD_W(L.w_k_sc), brows(m.b_k, T));
        RAD_ISSUE_N(c, L.op_v, T, brows(m.b_hrot[iv], T), RAD_W(L.w_v_pay), RAD_W(L.w_v_sc), brows(m.b_v, T));
    } else {
        RAD_ISSUE_N(c, L.op_k, T, brows(m.b_hrot[ik], T), RAD_W(L.w_k_pay), RAD_W(L.w_k_sc),
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_k, T), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, L.op_v, T, brows(m.b_hrot[iv], T), RAD_W(L.w_v_pay), RAD_W(L.w_v_sc),
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_v, T), RAD_NONE, RAD_NONE);
    }
    RAD_ISSUE_N(c, L.op_r,  T, brows(m.b_hrot[0], T), RAD_W(L.w_r_pay),  RAD_W(L.w_r_sc),
                RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_r, T), RAD_NONE, RAD_NONE);
    RAD_ISSUE_N(c, L.op_og, T, brows(m.b_hrot[0], T), RAD_W(L.w_og_pay), RAD_W(L.w_og_sc),
                RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_og, T), RAD_NONE, RAD_NONE);
    if (m.lora_on) {
        RAD_ISSUE_N(c, L.op_lora[0], T, brows(m.b_h[0],  T), brows(m.b_q,  T));
        RAD_ISSUE_N(c, L.op_lora[1], T, brows(m.b_h[ik], T), brows(m.b_k,  T));
        RAD_ISSUE_N(c, L.op_lora[2], T, brows(m.b_h[iv], T), brows(m.b_v,  T));
        RAD_ISSUE_N(c, L.op_lora[4], T, brows(m.b_h[0],  T), brows(m.b_og, T));
    }
    RAD_ISSUE_N(c, L.op_sink, T, brows(m.b_h[0], T), RAD_W(L.w_sink), brows(m.b_sink, T));
    if (L.full) {
        RAD_ISSUE_N(c, L.op_dk, T, brows(m.b_h[ik], T), RAD_W(L.w_dk), brows(m.b_dk, T));
        RAD_ISSUE_N(c, L.op_dv, T, brows(m.b_h[iv], T), RAD_W(L.w_dv), brows(m.b_dv, T));
    }

    /* 3. K/V short convs + L2 clips + V norm */
    issue_sconv(c, batch, L.op_kconv, L.w_kconv, m.cv_k, a, m.b_k, L.full ? m.b_dk : 0, m.b_kcv);
    issue_sconv(c, batch, L.op_vconv, L.w_vconv, m.cv_v, a, m.b_v, L.full ? m.b_dv : 0, m.b_vcv);
    if (L.full) {
        RAD_ISSUE_N(c, L.op_qclip, T, brows(m.b_q, T), RAD_W(L.w_qscale), praw(batch->positions, RAD_I32, T), brows(m.b_qc, T));
        RAD_ISSUE_N(c, L.op_rclip, T, brows(m.b_r, T), RAD_W(L.w_rscale), praw(batch->positions, RAD_I32, T), brows(m.b_rc, T));
    } else {
        RAD_ISSUE_N(c, L.op_qclip, T, brows(m.b_q, T), RAD_W(L.w_qscale), RAD_NONE, brows(m.b_qc, T));
        RAD_ISSUE_N(c, L.op_rclip, T, brows(m.b_r, T), RAD_W(L.w_rscale), RAD_NONE, brows(m.b_rc, T));
    }
    RAD_ISSUE_N(c, L.op_kclip, T, brows(m.b_kcv, T), RAD_NONE, RAD_NONE, brows(m.b_kc, T));
    RAD_ISSUE_N(c, L.op_vnorm, T * kKVH, brows(m.b_vcv, T), RAD_NONE, brows(m.b_vc, T));

    /* 4. Attention: Fermion-KV K4V2 (8 full layers) or paged local window i8 (40 local layers) */
    int fl = full_idx_of(a);
    if (fl >= 0) {
        RAD_ISSUE_N(c, m.op_fkv_store[fl], T, brows(m.b_kc, T), brows(m.b_vc, T),
                    praw(batch->cu_seqlens, RAD_I32, n_seq + 1), praw(batch->positions, RAD_I32, T),
                    praw(sidx, RAD_I32, n_seq),
                    RAD_B(m.fkv_ksink), RAD_B(m.fkv_vsink), RAD_B(m.fkv_ktail), RAD_B(m.fkv_vtail),
                    RAD_B(m.fkv_kpay), RAD_B(m.fkv_vpay), RAD_B(m.fkv_toksc), RAD_B(m.fkv_stats), RAD_B(m.fkv_sealed));
        RAD_ISSUE_N(c, m.op_fkv_attn[fl], T, brows(m.b_qc, T), brows(m.b_rc, T), RAD_W(L.w_rel), brows(m.b_sink, T),
                    praw(batch->cu_seqlens, RAD_I32, n_seq + 1), praw(batch->positions, RAD_I32, T),
                    praw(sidx, RAD_I32, n_seq),
                    RAD_B(m.fkv_ksink), RAD_B(m.fkv_vsink), RAD_B(m.fkv_ktail), RAD_B(m.fkv_vtail),
                    RAD_B(m.fkv_kpay), RAD_B(m.fkv_vpay), RAD_B(m.fkv_toksc), RAD_B(m.fkv_stats), RAD_B(m.fkv_sealed),
                    brows(m.b_att, T));
    } else {
        const RadKVGroupBatch* kvb = kv_batch(batch, m.kv_local);
        RAD_ISSUE_N(c, L.op_local_store, T, brows(m.b_kc, T), brows(m.b_vc, T),
                    praw(kvb ? kvb->slot_mapping : nullptr, RAD_I32, T), kv_cache(m.kv_local, a));
        RAD_ISSUE_N(c, L.op_local_attn, batch->max_q_len, brows(m.b_qc, T), kv_cache(m.kv_local, a),
                    praw2(kvb ? kvb->block_table : nullptr, RAD_I32, n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(kvb ? kvb->seqused : nullptr, RAD_I32, n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, n_seq + 1), brows(m.b_rc, T), RAD_W(L.w_rel),
                    brows(m.b_sink, T), brows(m.b_att, T));
    }

    /* 5. Output gate + R51_o + O projection + sconv + residual/block-push */
    RAD_ISSUE_N(c, L.op_gate_r51_o, T, brows(m.b_att, T), brows(m.b_og, T),
                RAD_W(L.w_sg_o), RAD_W(L.w_Q_o), brows(m.b_ounrot, T), brows(m.b_orot, T));
    RAD_ISSUE_N(c, L.op_o, T, brows(m.b_orot, T), RAD_W(L.w_o_pay), RAD_W(L.w_o_sc), RAD_NONE,
                L.core ? RAD_W(L.w_o_ea) : RAD_NONE, L.core ? RAD_W(L.w_o_eb) : RAD_NONE,
                brows(m.b_ao, T), L.core ? brows(m.b_ounrot, T) : RAD_NONE, L.core ? brows(m.b_eora_u, T) : RAD_NONE);
    if (m.lora_on) {
        RAD_ISSUE_N(c, L.op_lora[3], T, brows(m.b_ounrot, T), brows(m.b_ao, T));
    }
    issue_sconv(c, batch, L.op_aconv, L.w_aconv, m.cv_a, a, m.b_ao, 0, m.b_ax);
    if (L.push_slot >= 0) {
        RAD_ISSUE_N(c, L.op_push_copy, T, brows(m.b_s, T), RAD_B(m.b_blk));
        RAD_ISSUE_N(c, L.op_resid_copy, T, brows(m.b_ax, T), brows(m.b_s, T));
    } else {
        RAD_ISSUE(c, L.op_attn_add, brows(m.b_s, T), brows(m.b_ax, T), brows(m.b_s, T));
    }

    /* 6. MLP: mix + controller + fused RMSNorm+R51_gu + router + MoE hyb + sconv + residual */
    RAD_ISSUE_N(c, L.op_mlp_mix, T, RAD_B_N(m.b_blk, 0, L.n_state_mlp), brows(m.b_s, T),
                RAD_NONE, RAD_W(L.w_mlp_q), RAD_NONE, brows(m.b_mx, T));
    if (control) run_control(c, m, L, 3, m.b_mx, m.b_msg[3], m.b_cym, T);
    RAD_ISSUE_N(c, control ? L.op_mlp_norm_r51_ctl : L.op_mlp_norm_r51, T,
                brows(control ? m.b_cym : m.b_mx, T),
                RAD_W(L.w_mlp_norm), RAD_W(L.w_sg_gu), RAD_W(L.w_Q_gu),
                brows(m.b_fm, T), brows(m.b_fm_rot, T));
    RAD_ISSUE_N(c, L.op_router, T, brows(m.b_fm, T), RAD_W(L.w_router), RAD_W(L.w_rbias),
                brows(m.b_ids, T), brows(m.b_wts, T));
    RAD_ISSUE_N(c, L.op_moe_gu, T, brows(m.b_fm_rot, T), brows(m.b_ids, T),
                RAD_W(L.w_gu_pay), RAD_W(L.w_gu_al), RAD_W(L.w_moe_meta), RAD_W(m.w_exp_lut),
                brows(m.b_gu, T * kK));
    RAD_ISSUE_N(c, L.op_situ_dn, T * kK, brows(m.b_gu, T * kK), RAD_W(L.w_sg_dn), RAD_W(L.w_Q_dn),
                brows(m.b_dn_rot, T * kK));
    RAD_ISSUE_N(c, L.op_moe_dn, T, brows(m.b_dn_rot, T * kK), brows(m.b_ids, T), brows(m.b_wts, T),
                RAD_W(L.w_dn_pay), RAD_W(L.w_dn_al), RAD_W(L.w_moe_meta), RAD_W(m.w_exp_lut),
                brows(m.b_mo, T));
    issue_sconv(c, batch, L.op_mconv, L.w_mconv, m.cv_m, a, m.b_mo, 0, m.b_zc);
    RAD_ISSUE(c, L.op_mlp_add, brows(m.b_s, T), brows(m.b_zc, T), brows(m.b_s, T));
}

static void run_e3_layers(RadCtx* c, const Model& m, int64_t S, int step_k,
                          const int32_t* pos_ptr, const int32_t* sidx) {
    for (int l = 0; l < kE3L; ++l) {
        const E3Layer& E = m.e3_layers[l];
        RAD_ISSUE_N(c, E.op_in_norm, S, brows(m.b_e3_h, S), RAD_W(E.w_in_norm), brows(m.b_e3_hn, S));
        RAD_ISSUE_N(c, E.op_q, S, brows(m.b_e3_hn, S), RAD_W(E.w_q_pay), RAD_W(E.w_q_sc),
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_e3_q, S), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, E.op_k, S, brows(m.b_e3_hn, S), RAD_W(E.w_k_pay), RAD_W(E.w_k_sc),
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_e3_k, S), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, E.op_v, S, brows(m.b_e3_hn, S), RAD_W(E.w_v_pay), RAD_W(E.w_v_sc),
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_e3_v, S), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, E.op_attn_step[(size_t)step_k], S,
                    brows(m.b_e3_q, S), brows(m.b_e3_k, S), brows(m.b_e3_v, S),
                    RAD_W(E.w_q_norm), RAD_W(E.w_k_norm),
                    praw(pos_ptr, RAD_I32, S), praw(sidx, RAD_I32, S),
                    RAD_B(E.b_ctx_k), RAD_B(E.b_ctx_v), RAD_B(E.b_self_k), RAD_B(E.b_self_v),
                    brows(m.b_e3_att, S));
        RAD_ISSUE_N(c, E.op_o, S, brows(m.b_e3_att, S), RAD_W(E.w_o_pay), RAD_W(E.w_o_sc),
                    brows(m.b_e3_h, S), RAD_NONE, RAD_NONE, brows(m.b_e3_h, S), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, E.op_post_norm, S, brows(m.b_e3_h, S), RAD_W(E.w_post_norm), brows(m.b_e3_hn, S));
        RAD_ISSUE_N(c, E.op_gate, S, brows(m.b_e3_hn, S), RAD_W(E.w_g_pay), RAD_W(E.w_g_sc),
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_e3_gate, S), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, E.op_up, S, brows(m.b_e3_hn, S), RAD_W(E.w_u_pay), RAD_W(E.w_u_sc),
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_e3_up, S), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, m.op_e3_swiglu, S, brows(m.b_e3_gate, S), brows(m.b_e3_up, S), brows(m.b_e3_act, S));
        RAD_ISSUE_N(c, E.op_down, S, brows(m.b_e3_act, S), RAD_W(E.w_d_pay), RAD_W(E.w_d_sc),
                    brows(m.b_e3_h, S), RAD_NONE, RAD_NONE, brows(m.b_e3_h, S), RAD_NONE, RAD_NONE);
    }
    RAD_ISSUE_N(c, m.op_e3_save_prev, S, brows(m.b_e3_h, S), brows(m.b_e3_prev, S));
    RAD_ISSUE_N(c, m.op_e3_final_norm_r51, S, brows(m.b_e3_h, S),
                RAD_W(m.w_e3_norm), RAD_W(m.w_hd_sg), RAD_W(m.w_hd_Q),
                brows(m.b_e3_out_n, S), brows(m.b_e3_out_r, S));
    RAD_ISSUE_N(c, m.op_e3_lmhead, S, brows(m.b_e3_out_n, S), brows(m.b_e3_out_r, S),
                RAD_W(m.w_hd_t1_pay), RAD_W(m.w_hd_t1_sc),
                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                RAD_W(m.w_hd_t0), RAD_W(m.w_vocab_lut), RAD_W(m.w_hd_inv_perm),
                RAD_B(m.b_fwd_perm), brows(m.b_logits, S));
}

static void run_e3_step(RadCtx* c, const Model& m, const RadBatch* batch) {
    const RadKVGroupBatch* cv_ref = kv_batch(batch, m.cv_a);
    const int32_t* sidx = cv_ref ? cv_ref->state_index : nullptr;

    if (batch->draft_pass < 0) {
        /* History pass: populate E0, E1, E2 context KV caches from captured target taps */
        const int64_t T = batch->n_tok;
        const int64_t n_seq = batch->n_seq;
        for (int l = 0; l < kE3L; ++l) {
            const E3Layer& E = m.e3_layers[l];
            RAD_ISSUE_N(c, E.op_fuse, T, RAD_B(m.b_taps),
                        batch->out_ids ? praw(batch->out_ids, RAD_I32, T) : RAD_NONE,
                        RAD_W(m.w_e3_tn[0]), RAD_W(m.w_e3_tn[1]), RAD_W(m.w_e3_tn[2]), RAD_W(m.w_e3_tn[3]),
                        RAD_W(m.w_e3_fcw), RAD_W(E.w_dflare_norm), brows(m.b_e3_fused, T));
            RAD_ISSUE_N(c, E.op_kc, T, brows(m.b_e3_fused, T), RAD_W(E.w_kc_pay), RAD_W(E.w_kc_sc),
                        RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_e3_kc, T), RAD_NONE, RAD_NONE);
            RAD_ISSUE_N(c, E.op_vc, T, brows(m.b_e3_fused, T), RAD_W(E.w_vc_pay), RAD_W(E.w_vc_sc),
                        RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_e3_vc, T), RAD_NONE, RAD_NONE);
            RAD_ISSUE_N(c, E.op_ctx_store, T, brows(m.b_e3_kc, T), brows(m.b_e3_vc, T), RAD_W(E.w_k_norm_ctx),
                        praw(batch->cu_seqlens, RAD_I32, n_seq + 1), praw(batch->positions, RAD_I32, T),
                        praw(sidx, RAD_I32, n_seq), RAD_B(E.b_ctx_k), RAD_B(E.b_ctx_v));
        }

        /* Round 1 (EAGLE-3 step 0) if n_draft_out > 0 */
        const int64_t S = batch->n_draft_out;
        if (S <= 0) return;
        RAD_ISSUE_N(c, m.op_e3_gather_tok, S, praw(batch->token_ids, RAD_I32, T),
                    praw(batch->draft_out_ids, RAD_I32, S), brows(m.b_e3_ids, S));
        RAD_ISSUE_N(c, m.op_e3_gather_pos, S, praw(batch->positions, RAD_I32, T),
                    praw(batch->draft_out_ids, RAD_I32, S), brows(m.b_e3_pos, S));
        RAD_ISSUE_N(c, m.op_e3_embed, S, brows(m.b_e3_ids, S),
                    RAD_W(m.w_emb_tier), RAD_W(m.w_emb_row), RAD_W(m.w_emb_t0),
                    RAD_W(m.w_emb_q4_q), RAD_W(m.w_emb_q4_sc), RAD_W(m.w_emb_q3_q), RAD_W(m.w_emb_q3_sc),
                    RAD_W(m.w_emb_tail_p), RAD_W(m.w_emb_tail_al), RAD_W(m.w_vocab_lut),
                    RAD_W(m.w_emb_Q), RAD_W(m.w_emb_sg), RAD_W(m.w_emb_norm), brows(m.b_e3_emb, S));
        /* Gather target tap indices for draft_out_ids: map through out_ids[draft_out_ids] when present */
        if (batch->out_ids) {
            RAD_ISSUE_N(c, m.op_e3_gather_tap, S, praw(batch->out_ids, RAD_I32, T),
                        praw(batch->draft_out_ids, RAD_I32, S), brows(m.b_e3_tap_idx, S));
            RAD_ISSUE_N(c, m.op_e3_fuse_in, S, RAD_B(m.b_taps),
                        brows(m.b_e3_tap_idx, S),
                        RAD_W(m.w_e3_tn[0]), RAD_W(m.w_e3_tn[1]), RAD_W(m.w_e3_tn[2]), RAD_W(m.w_e3_tn[3]),
                        RAD_W(m.w_e3_fcw), RAD_W(m.w_e3_in_dflare), brows(m.b_e3_cin, S));
        } else {
            RAD_ISSUE_N(c, m.op_e3_fuse_in, S, RAD_B(m.b_taps),
                        praw(batch->draft_out_ids, RAD_I32, S),
                        RAD_W(m.w_e3_tn[0]), RAD_W(m.w_e3_tn[1]), RAD_W(m.w_e3_tn[2]), RAD_W(m.w_e3_tn[3]),
                        RAD_W(m.w_e3_fcw), RAD_W(m.w_e3_in_dflare), brows(m.b_e3_cin, S));
        }
        RAD_ISSUE_N(c, m.op_e3_step0, S, brows(m.b_e3_emb, S), brows(m.b_e3_cin, S),
                    RAD_W(m.w_e3_bias), RAD_W(m.w_e3_gtgt), RAD_NONE, brows(m.b_e3_h, S));
        run_e3_layers(c, m, S, 0, static_cast<const int32_t*>(rad_buf_ptr(c, m.b_e3_pos)), sidx);
        return;
    }

    /* Draft round r = batch->draft_pass > 1 -> step_k = r - 1 */
    const int step_k = batch->draft_pass - 1;
    const int64_t S = batch->n_tok;
    RAD_ISSUE_N(c, m.op_e3_embed, S, praw(batch->token_ids, RAD_I32, S),
                RAD_W(m.w_emb_tier), RAD_W(m.w_emb_row), RAD_W(m.w_emb_t0),
                RAD_W(m.w_emb_q4_q), RAD_W(m.w_emb_q4_sc), RAD_W(m.w_emb_q3_q), RAD_W(m.w_emb_q3_sc),
                RAD_W(m.w_emb_tail_p), RAD_W(m.w_emb_tail_al), RAD_W(m.w_vocab_lut),
                RAD_W(m.w_emb_Q), RAD_W(m.w_emb_sg), RAD_W(m.w_emb_norm), brows(m.b_e3_emb, S));
    RAD_ISSUE_N(c, m.op_e3_stepk, S, brows(m.b_e3_emb, S), brows(m.b_e3_prev, S),
                RAD_W(m.w_e3_bias), RAD_W(m.w_e3_grec), RAD_W(m.w_e3_rec_norm), brows(m.b_e3_h, S));
    run_e3_layers(c, m, S, step_k, batch->positions, sidx);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    if (batch->draft_pass != 0) {
        if (!m.e3_on) {
            rad_step_fail(c, "neutrino2: draft pass requested but EAGLE-3 drafter is not active");
            return;
        }
        run_e3_step(c, m, batch);
        return;
    }

    const int64_t T = batch->n_tok;
    const int64_t MT = m.g.max_tok;

    /* 1. 4-tier Embed + R51_inv + embed_norm */
    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T),
                RAD_W(m.w_emb_tier), RAD_W(m.w_emb_row), RAD_W(m.w_emb_t0),
                RAD_W(m.w_emb_q4_q), RAD_W(m.w_emb_q4_sc), RAD_W(m.w_emb_q3_q), RAD_W(m.w_emb_q3_sc),
                RAD_W(m.w_emb_tail_p), RAD_W(m.w_emb_tail_al), RAD_W(m.w_vocab_lut),
                RAD_W(m.w_emb_Q), RAD_W(m.w_emb_sg), RAD_W(m.w_emb_norm), brows(m.b_s, T));

    /* 2. 48 layer applications (prelude 0..5, core 6..17 x3, coda 18..23) */
    for (int a = 0; a < kApps; ++a) {
        if (a == 6)
            RAD_ISSUE_N(c, m.op_pre_copy, T, brows(m.b_s, T), brows(m.b_pre, T));
        if (a == 18 || a == 30) {
            RAD_ISSUE_N(c, m.op_bank_cur_copy, T, brows(m.b_s, T), brows(m.b_bank1, T));
            RAD_ISSUE_N(c, m.op_bank_blk_copy, T, RAD_B(m.b_blk), RAD_B(m.b_bank0));
            RAD_ISSUE_N(c, m.op_reset_copy, T, brows(m.b_pre, T), brows(m.b_s, T));
        }
        const bool control = (a >= 18 && a < 42);
        run_layer(c, m, batch, a, control);

        /* EAGLE-3 v2 tap capture: post-layer 17, 29, 41 (BEFORE pass-boundary reset!) */
        if (m.e3_on && (a == 17 || a == 29 || a == 41)) {
            int ti = (a == 17) ? 0 : (a == 29 ? 1 : 2);
            RAD_ISSUE_N(c, m.op_tap_copy[ti], T, brows(m.b_s, T), RAD_B(m.b_taps));
        }
    }

    /* 3. Final block-attn-res mix + RMSNorm + R51_head */
    RAD_ISSUE_N(c, m.op_out_mix, T, RAD_B_N(m.b_blk, 0, kBlocks), brows(m.b_s, T),
                RAD_NONE, RAD_W(m.w_out_q), RAD_NONE, brows(m.b_yo, T));
    RAD_ISSUE_N(c, m.op_out_norm_r51, T, brows(m.b_yo, T),
                RAD_W(m.w_out_norm), RAD_W(m.w_hd_sg), RAD_W(m.w_hd_Q),
                brows(m.b_yn, T), brows(m.b_yn_rot, T));
    if (m.e3_on) {
        RAD_ISSUE_N(c, m.op_tap_copy[3], T, brows(m.b_yn, T), RAD_B(m.b_taps));
    }

    /* 4. Gather logit rows + 4-tier LM head + softcap 30.0 */
    const int64_t n_out = batch->n_out;
    if (n_out <= 0) return;
    RAD_ISSUE_N(c, m.op_gather_norm, n_out, brows(m.b_yn, T),
                praw(batch->out_ids, RAD_I32, n_out), brows(m.b_hout, n_out));
    RAD_ISSUE_N(c, m.op_gather_rot, n_out, brows(m.b_yn_rot, T),
                praw(batch->out_ids, RAD_I32, n_out), brows(m.b_hout_rot, n_out));
    RAD_ISSUE_N(c, m.op_lmhead, n_out, brows(m.b_hout, n_out), brows(m.b_hout_rot, n_out),
                RAD_W(m.w_hd_t1_pay), RAD_W(m.w_hd_t1_sc),
                RAD_W(m.w_hd_t2_pay), RAD_W(m.w_hd_t2_sc),
                RAD_W(m.w_hd_t3_pay), RAD_W(m.w_hd_t3_al),
                RAD_W(m.w_hd_t0), RAD_W(m.w_vocab_lut), RAD_W(m.w_hd_inv_perm),
                RAD_B(m.b_fwd_perm), brows(m.b_logits, n_out));
    if (m.lora_on) {
        RAD_ISSUE_N(c, m.op_lora_lm, n_out, brows(m.b_hout, n_out), brows(m.b_logits, n_out));
    }
}

static const RadOptionSpec opt_lora = {
    "lora", RAD_OPT_STRING, "", nullptr, 0, "Optional combined N2LORA01 adapter path"
};

static const RadChatFormat* chat_format(const RadModelMeta*) {
    static const RadChatFormat f = [] {
        RadChatFormat c{};
        c.struct_size         = (uint32_t)sizeof(RadChatFormat);
        c.name                = "plugin:neutrino2";
        c.reasoning_open      = "<|content_thinking|>";
        c.reasoning_close     = "<|end_message|>";
        c.reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT;
        c.reasoning_anywhere  = 1;
        c.content_open        = "<|content_text|>";
        c.content_close       = "<|end_message|>";
        c.message_open        = "<|message_model|>";
        c.name_prefix         = "<|message_model|>";
        c.name_suffix         = "<|content_invoke_tool_json|>";
        c.call_end            = "<|end_message|>";
        c.args_form           = RAD_CHAT_ARGS_OBJECT;
        c.object_args_key     = "args";
        return c;
    }();
    return &f;
}

} // namespace neutrino2

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_CHAT_FORMAT(neutrino2)
RAD_ARCH_PROBE(neutrino2)
RAD_ARCH_PLUGIN_CLAIMS(neutrino2, "0.1.0", "Fermion Neutrino-2 native FV51 + Fermion-KV + EAGLE-3 v2",
                       { "neutrino2", "", 0, 0 })
extern "C" int rad_plugin_option_count(void) { return 1; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) { return i == 0 ? &neutrino2::opt_lora : nullptr; }
