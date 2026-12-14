// Reuse the pinned dense decoder's declarations and linear kernels. The logical
// depth is 44 for KV planning, but only the first 22 layers own parameters.
#define RAD_ARCH_NO_EXPORTS
#define LLAMA_NS nanbeige_base
#include <llama_fp8/llama_fp8.cpp>

namespace nanbeige {
using namespace rad::arch;
constexpr int depth = 22;
static rad_op middle[MAX_SLOTS];
struct Tap {
    rad_buf residual;
    rad_op add;
};
static Tap taps[MAX_SLOTS];

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    // Preserve the existing plain decoder's launch policy.
    if (dflash_kind(meta) != 2) return RAD_OK;
    return nanbeige_base::probe(meta, out);
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!meta || !ctx || meta->n_layers != 2 * depth || ctx->world_size != 1 ||
        rad_meta_geti(meta, "num_loops", 0) != 2 ||
        rad_meta_geti(meta, "skip_loop_final_norm", 1)) return RAD_E_UNSUPPORTED;
    auto physical = *meta;
    physical.n_layers = depth;
    // The shared decoder only sees 22 layers. Defer speculative wiring until
    // all 44 target KV slots exist, or the draft would overlap the second pass.
    auto trunk = *ctx;
    trunk.draft_head_off = 1;
    RAD_ARCH_TRY(nanbeige_base::declare(b, &physical, &trunk));
    const auto slot = rad_build_slot(ctx);
    auto& m = nanbeige_base::g_model[slot];
    m.layers.resize(2 * depth);
    for (int i = depth; i < 2 * depth; ++i) {
        RAD_ARCH_TRY(rad_bind_layer_kv(b, i, m.kv_full));
        m.layers[i] = m.layers[i - depth];
        m.layers[i].attn.layer = i;
    }
    // Feed the normalized residual into pass two, including during prefill.
    middle[slot] = rw(b, RAD_OP(b, "rmsnorm",
        RAD_PARAMS(RAD_RANGE("M", 1, m.g.max_tok), RAD_INT("n", m.g.n_embd),
                   RAD_F64("eps", m.g.eps), RAD_F64("wadd", 0.0), RAD_STR("dtype", m.g.dtype)),
        RAD_WEIGHTS(m.w_out_norm)), {m.b_x}, {m.b_x});
    if (!middle[slot]) return RAD_E_INVAL;
    if (!rad_ctx_draft_head(ctx) || !dflash_kind(meta)) return RAD_OK;
    if (dflash_kind(meta) != 2 || dflash_block(meta) != 8 ||
        rad_meta_geti(meta, "draft.num_target_layers", 0) != 2 * depth)
        return RAD_E_UNSUPPORTED;
    const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", "");
    m.n_taps = parse_layer_ids(ids, 2 * depth, m.tap_layer, m.MAX_TAPS);
    if (m.n_taps != 5) return RAD_E_UNSUPPORTED;
    auto& t = taps[slot];
    const auto& g = m.g;
    m.b_dfsrc = decl_b(b, m.nm.f("draft_src"), g.act_dtype, {g.max_tok, m.n_taps * g.n_embd});
    t.residual = decl_b(b, m.nm.f("tap_residual"), g.act_dtype, {g.max_tok, g.n_embd});
    // Declared after the trunk but written throughout it. Neither may alias its buffers.
    RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_dfsrc));
    RAD_ARCH_TRY(rad_buf_concurrent(b, t.residual));
    t.add = add_op(b, g.max_tok, g.n_embd, g.dtype, m.b_x, m.a_h.x, t.residual);
    m.op_tap = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, t.residual, m.b_dfsrc);
    if (!t.add || !m.op_tap) return RAD_E_INVAL;
    return nanbeige_base::declare_dflash2(b, meta, ctx, m, 2 * depth);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = nanbeige_base::g_model[rad_slot(c)];
    if (batch->draft_pass) return nanbeige_base::step(c, batch);
    const auto T = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    for (int i = 0; i < 2 * depth; ++i) {
        if (i == depth)
            RAD_ISSUE(c, middle[rad_slot(c)], brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.b_x, T));
        m.layers[i].attn.step(c, batch);
        m.layers[i].mlp.step(c, batch);
        for (int j = 0; j < m.n_taps; ++j) {
            if (m.tap_layer[j] != i) continue;
            const auto& t = taps[rad_slot(c)];
            // Most blocks defer their MLP residual add to the next norm.
            // Materialize it only for the tap, leaving the trunk unchanged.
            rad_buf src = m.b_x;
            if (!m.layers[i].mlp.op_add) {
                RAD_ISSUE(c, t.add, brows(m.b_x, T), brows(m.a_h.x, T), brows(t.residual, T));
                src = t.residual;
            }
            RAD_ISSUE(c, m.op_tap, brows(src, T),
                      bcol(m.b_dfsrc, j * m.g.n_embd, m.g.n_embd, T));
        }
    }
    if (!batch->n_out) return;
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.a_h.x, T));
    RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.a_h.x, T),
                praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
    RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out),
                RAD_W(m.w_lm_head), brows(m.b_logits, batch->n_out));
}
}
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(nanbeige)
RAD_ARCH_PLUGIN_CLAIMS(nanbeige, "0.2.0", "Nanbeige 4.3 3B two-pass decoder",
                       { "nanbeige", "", 0, 0 })
