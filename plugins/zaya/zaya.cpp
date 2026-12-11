/* Zyphra ZAYA1.5, single-rank BF16. The optional diffusion canvas shares the causal trunk. */
#include <arch/rad_arch.h>
#include <array>
#include <vector>
#include "zaya_math.h"
#include "zaya_sf.h"

namespace zaya {
using namespace rad::arch;
using namespace zaya_math;
using namespace zaya_sf;

struct Linear { rad_op op{}; rad_weight w{}; };
struct Norm { rad_op op{}; rad_weight w{}; };
struct Residual { rad_op op{}; rad_weight hs{}, hb{}, rs{}, rb{}; };
struct Layer {
    Norm input, post;
    Residual attn_add, moe_add;
    Linear q, k, vc, vd, o, r0, r1, r2, r3;
    Norm rn;
    rad_weight dw{}, db{}, gw{}, gb{}, temp{}, rb0{}, rb1{}, rb2{}, depth{}, balance{};
    rad_op cast_in{}, cast_post{}, cca{}, rope_q{}, rope_k{}, store{}, attn{}, canvas_attn{}, route_in{}, gelu1{}, gelu2{}, pick{};
    rad_op scatter{}, gu{}, act{}, down{}, gather{};
    std::array<rad_weight, Experts> wgu{}, wdown{};
};
struct SingleForward {
    bool on = false;
    rad_buf ids{}, pos{}, anchors{}, bases{}, saved{}, saved_bases{}, hidden{}, logits{};
    rad_buf proposals{}, candidate_scores{}, candidate_ids{}, partials{};
    int64_t max_attention_tiles{};
    rad_weight output{}, pred{}, succ{};
    rad_op stage{}, save{}, gather{}, norm{}, lm{}, topk{}, markov{};
};

struct Model {
    Names names{""};
    Geom g{};
    SingleForward draft;
    std::vector<Layer> layers;
    rad_kvgroup attn{}, history{};
    rad_buf residual{}, x{}, h{}, q_raw{}, k_raw{}, vc{}, vd{}, q{}, k{}, v{}, a{}, arm{};
    rad_buf router{}, prev{}, rtmp{}, rlog{}, ids{}, probs{}, sorted{}, offsets{}, counts{};
    rad_buf gu{}, ff{}, down{}, h_out{}, logits{};
    rad_weight embed{};
    rad_op embedding{}, cast_out{}, gather_out{}, lm{};
    Norm norm;
    Residual input;
};
static Model models[MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || rad_build_slot(ctx) >= MAX_SLOTS) return RAD_E_INVAL;
    Model& m = models[rad_build_slot(ctx)];
    m = Model{};
    Geom& g = m.g;
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    if (g.world != 1 || (ctx->max_spec != 0 && ctx->max_spec != Drafts) ||
        g.n_embd != 2048 || g.n_layer != 40 || g.head_dim != H || g.n_head != QH ||
        g.n_head_kv != KH || g.n_vocab != 262272 ||
        rad_meta_geti(meta, "cca_time0", 0) != 2 || rad_meta_geti(meta, "cca_time1", 0) != 2 ||
        rad_meta_geti(meta, "router_hidden_size", 0) != 256 ||
        rad_meta_geti(meta, "num_experts", 0) != Experts ||
        rad_meta_geti(meta, "num_experts_per_tok", 0) != 1 ||
        rad_meta_geti(meta, "moe_intermediate_size", 0) != 2048 ||
        rad_meta_geti(meta, "sliding_window", 0) > 0) {
        fprintf(stderr, "radiance: zaya: ZAYA1.5-8B needs TP1 and draft depth 0 or 7\n");
        return RAD_E_UNSUPPORTED;
    }
    auto& d=m.draft;
    d.on=ctx->max_spec==Drafts;
    if (d.on && (rad_meta_geti(meta,"single_forward.block_size",0)!=Canvas ||
                 rad_meta_geti(meta,"single_forward.mask_token_id",-1)!=Mask ||
                 rad_meta_geti(meta,"single_forward.markov_rank",0)!=MarkovRank)) {
        fprintf(stderr,"radiance: zaya: expected the original ZAYA1.5 draft canvas metadata\n");
        return RAD_E_UNSUPPORTED;
    }
    const char* encoding=rad_meta_gets(meta,"zaya.expert_encoding","");
    const bool packed_experts=!std::strcmp(encoding,"iq4_nl");
    if (*encoding && !packed_experts) return RAD_E_UNSUPPORTED;
    RadEncoding iq4{};
    rad_enc_copy_str(iq4.scheme,"affine");
    rad_enc_add_plane(&iq4,"codes",RAD_U4,1,1);
    rad_enc_add_table(&iq4,"table",RAD_I8,1,16);
    rad_enc_add_plane(&iq4,"scale",RAD_F16,1,32);
    const auto plain_expert=rad_enc_plain(RAD_BF16);
    const int64_t CausalRows=g.max_tok;
    if (d.on) g.max_tok+=Canvas*g.max_seqs;
    const int64_t E=g.n_embd, T=g.max_tok, F=2048, R=256, O=g.max_logit_rows;
    m.names = Names(ctx->scope);
    Names& nm=m.names;
    g.kv_dtype = "bf16";
    RadKVGroupDecl paged{};
    paged.kind=RAD_KV_FULL; paged.dtype=RAD_BF16; paged.n_head_kv=KH; paged.head_dim=H;
    m.attn=rad_decl_kv_group(b,nm.f("kv.attention"),&paged);
    RadKVGroupDecl hist{};
    hist.kind=RAD_KV_CONV; hist.dtype=RAD_BF16; hist.n_head_kv=1; hist.head_dim=History; hist.conv_width=3;
    m.history=rad_decl_kv_group(b,nm.f("kv.cca"),&hist);
    if (!m.attn || !m.history) return RAD_E_INVAL;
    auto buf = [&](const char* name, int64_t n, uint32_t dtype=RAD_BF16, int64_t rows=0) {
        return decl_b(b,nm.f("%s",name),dtype,{rows?rows:T,n});
    };
    m.residual=buf("residual",E,RAD_F32); m.x=buf("rounded_residual",E);
    m.h=buf("normalized",E); m.arm=buf("arm",E);
    m.q_raw=buf("q_raw",Q); m.k_raw=buf("k_raw",K);
    m.vc=buf("v_current",HalfV); m.vd=buf("v_delayed",HalfV);
    m.q=buf("query",Q); m.k=buf("key",K); m.v=buf("value",K); m.a=buf("attention",Q);
    m.router=buf("router",R); m.prev=buf("router_prev",R); m.rtmp=buf("router_tmp",R);
    m.rlog=buf("router_logits",Classes);
    m.ids=buf("expert_ids",1,RAD_I32); m.probs=buf("expert_probs",1,RAD_F32);
    m.sorted=decl_b(b,nm.f("sorted"),RAD_I32,{T});
    m.offsets=decl_b(b,nm.f("expert_offsets"),RAD_I32,{Experts+1});
    m.counts=decl_b(b,nm.f("expert_counts"),RAD_I32,{Experts});
    m.gu=buf("experts_gate_up",2*F); m.ff=buf("experts_gated",F); m.down=buf("experts_down",E);
    m.h_out=buf("output_hidden",E,RAD_BF16,O); m.logits=buf("logits",g.n_vocab,RAD_F32,O);
    RAD_ARCH_TRY(rad_declare_logits(b,m.logits));
    if (d.on) {
        const auto S=g.max_seqs;
        d.ids=decl_b(b,nm.f("sf.ids"),RAD_I32,{T});
        d.pos=decl_b(b,nm.f("sf.pos"),RAD_I32,{T});
        d.anchors=decl_b(b,nm.f("sf.anchor_rows"),RAD_I32,{S});
        d.bases=decl_b(b,nm.f("sf.anchor_positions"),RAD_I32,{S});
        d.max_attention_tiles=(g.max_ctx+Canvas+AttentionTile-1)/AttentionTile;
        d.partials=decl_b(b,nm.f("sf.attention_partials"),RAD_F32,
                         {d.max_attention_tiles,S,Canvas,QH,H+2});
        d.saved=decl_b(b,nm.f("sf.saved_hidden"),RAD_BF16,{S,Canvas,E},RAD_BUF_PERSIST);
        d.saved_bases=decl_b(b,nm.f("sf.saved_positions"),RAD_I32,{S},RAD_BUF_PERSIST);
        d.hidden=decl_b(b,nm.f("sf.proposal_hidden"),RAD_BF16,{S*Drafts,E});
        d.logits=decl_b(b,nm.f("sf.proposal_logits"),RAD_F32,{S*Drafts,g.n_vocab});
        d.proposals=decl_b(b,nm.f("sf.proposals"),RAD_I32,{S,Drafts},RAD_BUF_PERSIST);
        d.candidate_scores=decl_b(b,nm.f("sf.candidate_scores"),RAD_F32,{S*Drafts,32});
        d.candidate_ids=decl_b(b,nm.f("sf.candidate_ids"),RAD_I32,{S*Drafts,32});
        RadDrafterDecl declaration{};
        declaration.name="zaya-single-forward";
        declaration.kind=RAD_DRAFT_BLOCK;
        declaration.depth=Drafts;
        declaration.mask_token=Mask;
        declaration.block=Drafts+1;
        declaration.proposal=d.proposals;
        declaration.proposal_pitch=Drafts;
        RAD_ARCH_TRY(rad_declare_drafter(b,&declaration));
        d.stage=rw(b,RAD_OP(b,"zaya_sf_stage",RAD_PARAMS(RAD_RANGE("M",1,T)),RAD_NOWEIGHTS),
                   {},{d.ids,d.pos,d.anchors,d.bases});
    }
    auto weight = [&](const char* name, const char* src, int l, std::initializer_list<int64_t> shape,
                      uint32_t dt=RAD_BF16, int expert=-1, int access=RAD_ACCESS_PER_TOKEN, int slot=0)->rad_weight {
        const char* logical=l<0?nm.f("%s",name):nm.f("blk.%d.%s",l,name);
        const char* checkpoint=l<0?nm.ckpt("%s",src):nm.ckpt("model.layers.%d.%s",l,src);
        int rc=expert<0?map_copy(b,logical,checkpoint):map_slice(b,logical,checkpoint,expert);
        if (rc<0) return 0;
        const auto group=l<0?grp_model():(expert<0?grp_layer(l):grp_expert_slot(l,expert,slot));
        if (expert>=0) {
            RadEncoding actual{};
            if (rad_weight_encoding(b,logical,&actual,nullptr,nullptr)>=0 &&
                !rad_enc_equal(&actual,packed_experts?&iq4:&plain_expert)) {
                fprintf(stderr,"radiance: zaya: unexpected expert encoding for %s\n",logical);
                return 0;
            }
            if (packed_experts) dt=RAD_U4;
        }
        return decl_w(b,logical,dt,shape,access,RAD_SHARD_NONE,group);
    };
    auto lin = [&](const char* name,int l,int64_t n,int64_t k,rad_buf in,rad_buf out) {
        auto w=weight(name,name,l,{n,k});
        return Linear{decl_gemm_nt(b,g,n,k,w,in,out),w};
    };
    auto norm = [&](const char* name,int l,int64_t n,int64_t rows,rad_buf in,rad_buf out) {
        auto w=weight(name,name,l,{n},RAD_F32);
        auto op=rw(b,RAD_OP(b,"rmsnorm",
            RAD_PARAMS(RAD_RANGE("M",1,rows),RAD_INT("n",n),RAD_STR("dtype","bf16"),RAD_F64("eps",g.eps)),
            RAD_WEIGHTS(w)),{in},{out});
        return Norm{op,w};
    };
    auto affine = [&](const char* stem,int l,rad_buf in) {
        Residual r;
        if (l<0) {
            r.hs=weight("input_scale","model.input_hidden_states_scale",l,{E});
            r.hb=weight("input_bias","model.input_hidden_states_bias",l,{E});
            r.op=rw(b,RAD_OP(b,"zaya_residual",RAD_PARAMS(RAD_RANGE("M",1,T)),RAD_WEIGHTS(r.hs,r.hb)),
                    {in},{m.residual});
        } else {
            auto w=[&](const char* tail) {
                const char* name=nm.ckpt("%s.%s",stem,tail);
                return weight(name,name,l,{E});
            };
            r.hs=w("hidden_states_scale"); r.hb=w("hidden_states_bias");
            r.rs=w("residual_scale"); r.rb=w("residual_bias");
            r.op=rw(b,RAD_OP(b,"zaya_residual",RAD_PARAMS(RAD_RANGE("M",1,T)),
                        RAD_WEIGHTS(r.hs,r.hb,r.rs,r.rb)),{in,m.residual},{m.residual});
        }
        return r;
    };

    m.embed=weight("token_embd.weight","model.embed_tokens.weight",-1,{g.n_vocab,E},
                   RAD_BF16,-1,RAD_ACCESS_VOCAB);
    m.embedding=rw(b,RAD_OP(b,"embed_lookup",RAD_PARAMS(RAD_RANGE("M",1,T),RAD_INT("n_embd",E),
        RAD_INT("n_vocab",g.n_vocab),RAD_STR("dtype","bf16")),RAD_WEIGHTS(m.embed)),d.on?std::initializer_list<rad_buf>{d.ids}:std::initializer_list<rad_buf>{},{m.x});
    m.input=affine("",-1,m.x);
    auto cast = [&] { return rw(b,RAD_OP(b,"cast",RAD_PARAMS(RAD_RANGE("M",1,T),RAD_INT("n",E),
        RAD_STR("from","f32"),RAD_STR("to","bf16")),RAD_NOWEIGHTS),{m.residual},{m.x}); };
    m.layers.resize(g.n_layer);
    for (int l=0;l<g.n_layer;++l) {
        auto& p=m.layers[l];
        RAD_ARCH_TRY(rad_bind_layer_kv(b,l,m.attn));
        RAD_ARCH_TRY(rad_bind_layer_kv(b,l,m.history));
        p.cast_in=cast();
        p.input=norm("input_layernorm.weight",l,E,T,m.x,m.h);
        p.q=lin("self_attn.qkv_proj.q_proj.weight",l,Q,E,m.h,m.q_raw);
        p.k=lin("self_attn.qkv_proj.k_proj.weight",l,K,E,m.h,m.k_raw);
        p.vc=lin("self_attn.qkv_proj.v_proj_current.weight",l,HalfV,E,m.h,m.vc);
        p.vd=lin("self_attn.qkv_proj.v_proj_delayed.weight",l,HalfV,E,m.h,m.vd);
        p.dw=weight("self_attn.qkv_proj.conv_qk_depthwise.weight","self_attn.qkv_proj.conv_qk_depthwise.weight",l,{C,1,2});
        p.db=weight("self_attn.qkv_proj.conv_qk_depthwise.bias","self_attn.qkv_proj.conv_qk_depthwise.bias",l,{C});
        p.gw=weight("self_attn.qkv_proj.conv_qk_grouped.weight","self_attn.qkv_proj.conv_qk_grouped.weight",l,{C,H,2});
        p.gb=weight("self_attn.qkv_proj.conv_qk_grouped.bias","self_attn.qkv_proj.conv_qk_grouped.bias",l,{C});
        p.temp=weight("self_attn.qk_norm.temp","self_attn.qk_norm.temp",l,{KH});
        p.cca=rw(b,RAD_OP(b,d.on?"zaya_sf_cca":"zaya_cca",RAD_PARAMS(RAD_RANGE("M",1,T)),
                    RAD_WEIGHTS(p.dw,p.db,p.gw,p.gb,p.temp)),
                    d.on ? std::initializer_list<rad_buf>{m.q_raw,m.k_raw,m.vc,m.vd,d.anchors}
                         : std::initializer_list<rad_buf>{m.q_raw,m.k_raw,m.vc,m.vd},
                    {m.q,m.k,m.v});
        p.rope_q=rw(b,decl_rope(b,g,T,H,QH,0,H/2,"neox","rope_rows"),
                    d.on ? std::initializer_list<rad_buf>{m.q,d.pos} : std::initializer_list<rad_buf>{m.q},
                    {m.q});
        p.rope_k=rw(b,decl_rope(b,g,T,H,KH,0,H/2,"neox","rope_rows"),
                    d.on ? std::initializer_list<rad_buf>{m.k,d.pos} : std::initializer_list<rad_buf>{m.k},
                    {m.k});
        p.attn=rw(b,RAD_OP(b,"attn_paged",RAD_PARAMS(RAD_RANGE("q_len",1,CausalRows),RAD_INT("head_dim",H),
            RAD_INT("gqa",g.gqa()),RAD_INT("causal",1),RAD_INT("window",0),RAD_INT("n_head",QH),
            RAD_INT("block_size",RAD_KV_BLOCK),RAD_INT("max_seqs",g.max_seqs),RAD_INT("max_ctx",g.max_ctx),
            RAD_STR("q_dtype","bf16"),RAD_STR("kv_dtype","bf16")),RAD_NOWEIGHTS),{m.q},{m.a});
        p.store=rw(b,RAD_OP(b,"kv_store",RAD_PARAMS(RAD_RANGE("M",1,T),RAD_INT("head_dim",H),
            RAD_INT("n_head_kv",KH),RAD_INT("block_size",rad_kv_block_size(b,m.attn)),
            RAD_STR("kv_dtype","bf16")),RAD_NOWEIGHTS),{m.k,m.v},{});
        if (d.on)
            p.canvas_attn=rw(b,RAD_OP(b,"zaya_sf_attention",RAD_PARAMS(RAD_RANGE("M",1,T)),RAD_NOWEIGHTS),
                             {m.q,m.k,m.v,d.bases,m.a},{d.partials,m.a});
        p.o=lin("self_attn.o_proj.weight",l,E,Q,m.a,m.arm);
        p.attn_add=affine("post_attention_residual_scale",l,m.arm);
        p.cast_post=cast();
        p.post=norm("post_attention_layernorm.weight",l,E,T,m.x,m.h);
        p.r0=lin("mlp.gate.down_proj.weight",l,R,E,m.h,m.router);
        auto router_w=[&](const char* src,int64_t n,uint32_t dtype=RAD_BF16) {return weight(src,src,l,{n},dtype);};
        p.rb0=router_w("mlp.gate.down_proj.bias",R);
        p.depth=l?router_w("mlp.gate.router_states_scale",R):0;
        if (l)
            p.route_in=rw(b,RAD_OP(b,"zaya_route_in",RAD_PARAMS(RAD_RANGE("M",1,T)),
                       RAD_WEIGHTS(p.rb0,p.depth)),{m.router,m.prev},{m.router,m.prev});
        else
            p.route_in=rw(b,RAD_OP(b,"zaya_route_in",RAD_PARAMS(RAD_RANGE("M",1,T)),
                       RAD_WEIGHTS(p.rb0)),{m.router},{m.router,m.prev});
        p.rn=norm("mlp.gate.router_mlp.norm.weight",l,R,T,m.router,m.rtmp);
        p.r1=lin("mlp.gate.router_mlp.fc1.weight",l,R,R,m.rtmp,m.router);
        p.rb1=router_w("mlp.gate.router_mlp.fc1.bias",R);
        p.gelu1=rw(b,RAD_OP(b,"zaya_bias_gelu",RAD_PARAMS(RAD_RANGE("M",1,T)),
                              RAD_WEIGHTS(p.rb1)),{m.router},{m.router});
        p.r2=lin("mlp.gate.router_mlp.fc2.weight",l,R,R,m.router,m.rtmp);
        p.rb2=router_w("mlp.gate.router_mlp.fc2.bias",R);
        p.gelu2=rw(b,RAD_OP(b,"zaya_bias_gelu",RAD_PARAMS(RAD_RANGE("M",1,T)),
                              RAD_WEIGHTS(p.rb2)),{m.rtmp},{m.rtmp});
        p.r3=lin("mlp.gate.router_mlp.out_proj.weight",l,Classes,R,m.rtmp,m.rlog);
        p.balance=router_w("mlp.gate.balancing_biases",Classes,RAD_F32);
        p.pick=rw(b,RAD_OP(b,"zaya_select",RAD_PARAMS(RAD_RANGE("M",1,T)),
                              RAD_WEIGHTS(p.balance)),{m.rlog},{m.ids,m.probs});
        for(int e=0;e<Experts;++e) {
            p.wgu[e]=weight(nm.ckpt("expert.%d.gate_up",e),"mlp.experts.gate_up_proj",l,{2*F,E},RAD_BF16,e);
        }
        for(int e=0;e<Experts;++e) {
            p.wdown[e]=weight(nm.ckpt("expert.%d.down",e),"mlp.experts.down_proj",l,{E,F},RAD_BF16,e,RAD_ACCESS_PER_TOKEN,1);
            if (!p.wgu[e] || !p.wdown[e]) return RAD_E_INVAL;
        }
        auto moe=[&](int64_t n,int64_t k,bool sorted,const auto& w,rad_buf in,rad_buf out) {
            const RadParam params[]={
                RAD_RANGE("M",1,T),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("n_expert",Experts),
                RAD_INT("top_k",1),RAD_STR("a_order",sorted?"sorted":"token"),RAD_STR("dtype","bf16"),
                RAD_STR("type","iq4_nl")
            };
            return rw(b,rad_decl_op(b,packed_experts?"moe_gemm_ggml":"moe_gemm",
                params,packed_experts?8:7,w.data(),Experts),{in,m.sorted,m.offsets},{out});
        };
        p.scatter=rw(b,RAD_OP(b,"moe_scatter",RAD_PARAMS(RAD_RANGE("M",1,T),
                   RAD_INT("n_expert",Experts),RAD_INT("top_k",1)),RAD_NOWEIGHTS),
                   {m.ids},{m.sorted,m.offsets,m.counts});
        p.gu=moe(2*F,E,false,p.wgu,m.h,m.gu);
        p.act=rw(b,RAD_OP(b,"silu_mul",RAD_PARAMS(RAD_RANGE("M",1,T),RAD_INT("n",F),
                   RAD_STR("dtype","bf16")),RAD_NOWEIGHTS),{m.gu},{m.ff});
        p.down=moe(E,F,true,p.wdown,m.ff,m.down);
        p.gather=rw(b,RAD_OP(b,"moe_gather",RAD_PARAMS(RAD_RANGE("M",1,T),RAD_INT("n",E),
                  RAD_INT("top_k",1),RAD_STR("dtype","bf16"),RAD_STR("act","none")),RAD_NOWEIGHTS),
                  {m.down,m.probs,m.sorted},{m.arm});
        p.moe_add=affine("post_mlp_residual_scale",l,m.arm);
    }
    m.cast_out=cast();
    m.gather_out=rw(b,RAD_OP(b,"gather_rows",RAD_PARAMS(RAD_RANGE("M",1,O),RAD_INT("n",E),
                            RAD_STR("dtype","bf16")),RAD_NOWEIGHTS),{m.x},{m.h_out});
    m.norm=norm("model.norm.weight",-1,E,O,m.h_out,m.h_out);
    m.lm=rw(b,RAD_OP(b,"logits_gemm",RAD_PARAMS(RAD_RANGE("M",1,O),RAD_INT("n_vocab",g.n_vocab),
                    RAD_INT("n_embd",E),RAD_STR("dtype","bf16")),RAD_WEIGHTS(m.embed)),
                    {m.h_out},{m.logits});
    if (d.on) {
        const auto S=g.max_seqs;
        d.output=weight("draft.output.weight","diffusion_output_layer.weight",-1,{g.n_vocab,E});
        d.pred=weight("draft.markov.pred","diffusion_markov_head.w1",-1,{g.n_vocab,MarkovRank});
        RAD_ARCH_TRY(map_transpose(b,nm.f("draft.markov.succ"),"diffusion_markov_head.w2"));
        d.succ=decl_w(b,nm.f("draft.markov.succ"),RAD_BF16,{g.n_vocab,MarkovRank},
                      RAD_ACCESS_PER_TOKEN,RAD_SHARD_NONE,grp_model());
        if (!d.output || !d.pred || !d.succ) return RAD_E_INVAL;
        d.save=rw(b,RAD_OP(b,"zaya_sf_save",RAD_PARAMS(RAD_RANGE("M",1,T)),RAD_NOWEIGHTS),
                  {m.x,d.bases},{d.saved,d.saved_bases});
        d.gather=rw(b,RAD_OP(b,"zaya_sf_gather",RAD_PARAMS(RAD_RANGE("M",1,S)),RAD_NOWEIGHTS),
                    {d.saved,d.saved_bases},{d.hidden});
        d.norm=rw(b,RAD_OP(b,"rmsnorm",RAD_PARAMS(RAD_RANGE("M",1,S*Drafts),
                    RAD_INT("n",E),RAD_STR("dtype","bf16"),RAD_F64("eps",g.eps)),
                    RAD_WEIGHTS(m.norm.w)),{d.hidden},{d.hidden});
        d.lm=rw(b,RAD_OP(b,"logits_gemm",RAD_PARAMS(RAD_RANGE("M",1,S*Drafts),RAD_INT("n_vocab",g.n_vocab),
                    RAD_INT("n_embd",E),RAD_STR("dtype","bf16")),RAD_WEIGHTS(d.output)),
                    {d.hidden},{d.logits});
        d.topk=rw(b,RAD_OP(b,"row_topk",RAD_PARAMS(RAD_RANGE("M",1,S*Drafts),
                   RAD_INT("N",g.n_vocab),RAD_INT("R",32),RAD_STR("dtype","f32")),RAD_NOWEIGHTS),
                   {d.logits},{d.candidate_ids,d.candidate_scores});
        d.markov=rw(b,RAD_OP(b,"dflash_select",RAD_PARAMS(RAD_RANGE("M",1,S),
                    RAD_INT("steps",Drafts),RAD_INT("top_k",32),RAD_INT("rank",MarkovRank),
                    RAD_INT("n_vocab",g.n_vocab),RAD_INT("anchor_stride",Drafts+1),RAD_STR("dtype","bf16")),
                    RAD_WEIGHTS(d.pred,d.succ)),{d.candidate_ids,d.candidate_scores},{d.proposals});
        RAD_ARCH_TRY(rad_op_resolved(b,d.topk) && rad_op_resolved(b,d.markov) ? RAD_OK : RAD_E_UNSUPPORTED);
    }
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (rad_meta_geti(meta,"single_forward.block_size",0)==Canvas) {
        out->draft_depth=Drafts;
        out->draft_depth_fixed=1;
    }
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const auto& m=models[rad_slot(c)];
    const auto& d=m.draft;
    if ((!d.on && (batch->n_spec || batch->draft_pass)) || batch->spec_parent || batch->enc) {
        rad_step_fail(c,"zaya: unsupported step geometry");
        return;
    }
    const auto S=batch->n_seq,O=batch->n_out, causal=batch->n_tok;
    if (batch->draft_pass < 0) return;
    if (batch->draft_pass == 1) {
        const auto rows=S*Drafts;
        RAD_ISSUE_N(c,d.gather,S,RAD_B(d.saved),RAD_B(d.saved_bases),
            praw(batch->seq_ids,RAD_I32,S),praw(batch->cu_seqlens,RAD_I32,S+1),
            praw(batch->positions,RAD_I32,causal),brows(d.hidden,rows));
        RAD_ISSUE_N(c,d.norm,rows,brows(d.hidden,rows),RAD_W(m.norm.w),brows(d.hidden,rows));
        RAD_ISSUE_N(c,d.lm,rows,brows(d.hidden,rows),RAD_W(d.output),brows(d.logits,rows));
        RAD_ISSUE_N(c,d.topk,rows,brows(d.logits,rows),brows(d.candidate_ids,rows),
                    brows(d.candidate_scores,rows),RAD_NONE);
        RAD_ISSUE_N(c,d.markov,S,brows(d.candidate_ids,rows),brows(d.candidate_scores,rows),
            RAD_NONE,praw(batch->token_ids,RAD_I32,causal),RAD_W(d.pred),RAD_W(d.succ),brows(d.proposals,S));
        return;
    }
    const bool canvas=d.on && O>0 && !batch->score_only;
    const auto T=causal+(canvas?Canvas*S:0);
    const auto tiles=std::min<int64_t>(d.max_attention_tiles,
        (batch->max_ctx_len+batch->max_q_len+Canvas+AttentionTile-1)/AttentionTile);
    const auto* hist=kv_batch(batch,m.history);
    const auto* page=kv_batch(batch,m.attn);
    auto rows=[&](rad_buf b){return brows(b,T);};
    auto linear=[&](const Linear& op,rad_buf a,rad_buf y) {
        RAD_ISSUE(c,op.op,rows(a),RAD_W(op.w),rows(y));
    };
    auto norm=[&](const Norm& op,rad_buf a,rad_buf y) {
        RAD_ISSUE(c,op.op,rows(a),RAD_W(op.w),rows(y));
    };
    auto affine=[&](const Residual& op,rad_buf in) {
        RAD_ISSUE(c,op.op,rows(in),RAD_W(op.hs),RAD_W(op.hb),
                  (op.rs?RAD_W(op.rs):RAD_NONE),(op.rb?RAD_W(op.rb):RAD_NONE),rows(m.residual));
    };
    if (canvas)
        RAD_ISSUE_N(c,d.stage,T,praw(batch->token_ids,RAD_I32,causal),praw(batch->positions,RAD_I32,causal),
            praw(batch->cu_seqlens,RAD_I32,S+1),praw(batch->cu_seqlens,RAD_I32,batch->n_seq_decode+1),
            brows(d.ids,T),brows(d.pos,T),brows(d.anchors,S),brows(d.bases,S));
    const auto ids=canvas?brows(d.ids,T):praw(batch->token_ids,RAD_I32,causal);
    const auto pos=canvas?brows(d.pos,T):rope_pos1(batch,causal);
    RAD_ISSUE(c,m.embedding,ids,RAD_W(m.embed),rows(m.x));
    affine(m.input,m.x);
    for (int i=0;i<(int)m.layers.size();++i) {
        const auto& p=m.layers[i];
        RAD_ISSUE(c,p.cast_in,rows(m.residual),rows(m.x));
        norm(p.input,m.x,m.h);
        linear(p.q,m.h,m.q_raw); linear(p.k,m.h,m.k_raw);
        linear(p.vc,m.h,m.vc); linear(p.vd,m.h,m.vd);
        if (d.on) {
            RAD_ISSUE_N(c,p.cca,T,rows(m.q_raw),rows(m.k_raw),rows(m.vc),rows(m.vd),
                RAD_W(p.dw),RAD_W(p.db),RAD_W(p.gw),RAD_W(p.gb),RAD_W(p.temp),kv_cache(m.history,i),
                praw(batch->cu_seqlens,RAD_I32,S+1),praw(hist->state_index,RAD_I32,S),
                praw(batch->positions,RAD_I32,causal),(canvas?brows(d.anchors,S):RAD_NONE),
                rows(m.q),rows(m.k),rows(m.v));
        } else
            RAD_ISSUE_N(c,p.cca,T,rows(m.q_raw),rows(m.k_raw),rows(m.vc),rows(m.vd),
            RAD_W(p.dw),RAD_W(p.db),RAD_W(p.gw),RAD_W(p.gb),RAD_W(p.temp),kv_cache(m.history,i),
            praw(batch->cu_seqlens,RAD_I32,S+1),praw(hist->state_index,RAD_I32,S),
            praw(batch->ctx_lens,RAD_I32,S),rows(m.q),rows(m.k),rows(m.v));
        RAD_ISSUE(c,p.rope_q,rows(m.q),pos);
        RAD_ISSUE(c,p.rope_k,rows(m.k),pos);
        RAD_ISSUE(c,p.store,brows(m.k,causal),brows(m.v,causal),
            praw(page->slot_mapping,RAD_I32,causal),kv_cache(m.attn,i));
        const auto table=praw2(page->block_table,RAD_I32,S,page->block_table_pitch);
        RAD_ISSUE_N(c,p.attn,batch->max_q_len,brows(m.q,causal),kv_cache(m.attn,i),
            table,praw(page->seqused,RAD_I32,S),RAD_NONE,RAD_NONE,
            praw(batch->cu_seqlens,RAD_I32,S+1),brows(m.a,causal));
        if (canvas)
            RAD_ISSUE_N(c,p.canvas_attn,T,rows(m.q),rows(m.k),rows(m.v),kv_cache(m.attn,i),
                        table,brows(d.bases,S),brows(d.partials,tiles),rows(m.a));
        linear(p.o,m.a,m.arm); affine(p.attn_add,m.arm);
        RAD_ISSUE(c,p.cast_post,rows(m.residual),rows(m.x));
        norm(p.post,m.x,m.h);
        linear(p.r0,m.h,m.router);
        RAD_ISSUE(c,p.route_in,rows(m.router),RAD_W(p.rb0),rows(m.prev),
                  (p.depth?RAD_W(p.depth):RAD_NONE));
        norm(p.rn,m.router,m.rtmp);
        linear(p.r1,m.rtmp,m.router);
        RAD_ISSUE(c,p.gelu1,rows(m.router),RAD_W(p.rb1));
        linear(p.r2,m.router,m.rtmp);
        RAD_ISSUE(c,p.gelu2,rows(m.rtmp),RAD_W(p.rb2));
        linear(p.r3,m.rtmp,m.rlog);
        RAD_ISSUE(c,p.pick,rows(m.rlog),RAD_W(p.balance),rows(m.ids),rows(m.probs));
        RAD_ISSUE(c,p.scatter,rows(m.ids),brows(m.sorted,T),brows(m.offsets,Experts+1),brows(m.counts,Experts));
        RAD_ISSUE(c,p.gu,rows(m.h),RAD_WTAB(p.wgu[0],Experts),brows(m.sorted,T),brows(m.offsets,Experts+1),rows(m.gu));
        RAD_ISSUE(c,p.act,rows(m.gu),rows(m.ff));
        RAD_ISSUE(c,p.down,rows(m.ff),RAD_WTAB(p.wdown[0],Experts),brows(m.sorted,T),brows(m.offsets,Experts+1),rows(m.down));
        RAD_ISSUE(c,p.gather,rows(m.down),rows(m.probs),brows(m.sorted,T),RAD_NONE,RAD_NONE,rows(m.arm));
        affine(p.moe_add,m.arm);
        RadRouting routing{};
        routing.expert_ids=(const int32_t*)rad_buf_ptr(c,m.ids);
        routing.expert_count=(const int32_t*)rad_buf_ptr(c,m.counts);
        routing.sorted_tok=(const int32_t*)rad_buf_ptr(c,m.sorted);
        routing.expert_offset=(const int32_t*)rad_buf_ptr(c,m.offsets);
        routing.n_expert=Experts;
        routing.top_k=1;
        rad_route_report(c,i,&routing);
    }
    if (O) {
        RAD_ISSUE(c,m.cast_out,rows(m.residual),rows(m.x));
        RAD_ISSUE_N(c,m.gather_out,O,rows(m.x),praw(batch->out_ids,RAD_I32,O),brows(m.h_out,O));
        RAD_ISSUE_N(c,m.norm.op,O,brows(m.h_out,O),RAD_W(m.norm.w),brows(m.h_out,O));
        RAD_ISSUE_N(c,m.lm,O,brows(m.h_out,O),RAD_W(m.embed),brows(m.logits,O));
        if (canvas)
            RAD_ISSUE_N(c,d.save,T,rows(m.x),praw(batch->seq_ids,RAD_I32,S),brows(d.bases,S),
                        RAD_B(d.saved),RAD_B(d.saved_bases));
    }
}
}  // namespace zaya

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(zaya)
RAD_ARCH_PLUGIN(zaya,"zaya","","0.2.0","ZAYA1.5 BF16 with a single-forward diffusion canvas")
