/* esrgan -- RRDBNet 4x upscalers (4x-ESRGAN, 4x-UltraSharp, RealESRGAN_x4plus) on the card, as an
 * out-of-tree architecture plugin for upstream Radiance (radman, plugins/esrgan).
 *
 * Ported from radium's arch/esrgan/esrgan_gpu.cpp: the same graph, ops and buffers. What differs is
 * how the engine drives it. Radium had an upscaler ABI of its own (rad_declare_upscale_generator,
 * RAD_GEN_PASS_UPSCALE); upstream has none, so this plugin declares an image generator with the
 * pixel layout of radman's patch 0045 (core/gen/upscale.h): `layout` 3, the factor in
 * latent_scale, the tile in size_multiple, the overlap in slot_rows, the largest picture in
 * ref_area, and image_out the bf16 output tile. The core cuts a picture into tiles of at most kTile
 * pixels a side overlapping by 32 and runs one DECODE pass a tile: `px` is the tile (bf16 RGB in
 * [0, 1], packed at the tile's width), px_h {0, h, w}; the plugin writes the 4x tile into
 * image_out, packed. The tiling, the feathered blend, the clamp and the alpha are the core's
 * (radium's arch/esrgan/esrgan.cpp, upscale(), moved into core/gen/upscale.cpp).
 *
 * The kernels are upstream libr4d's (conv2d_nhwc, cast) and libradium's (leaky_relu, scale_add,
 * which upstream lacks): name libradium in `server.kernels`.
 *
 * The network, in ESRGAN's own names (the containers carry them; rad-convert cast them to bf16):
 *
 *   fea  = model.0(x)                                   3 -> 64
 *   body = 23 RRDBs:  r = rdb3(rdb2(rdb1(r))) * 0.2 + r
 *          an RDB:    x1..x4 = lrelu(conv_k(cat(x, x1, .., x_{k-1}))),
 *                     x5 = conv5(cat(x, x1, .., x4)); x5 * 0.2 + x
 *   fea  = model.1.sub.23(body) + fea
 *   out  = model.10(lrelu(model.8(lrelu(model.6(up(lrelu(model.3(up(fea)))))))))
 *
 * leaky relu at 0.2, `up` nearest 2x (inside conv2d_nhwc as up = 2). Everything is bf16 with f32
 * accumulation in the convolutions.
 *
 * ============================== THE DENSE BLOCKS ==============================
 *
 * conv2d_nhwc reads a packed image (pixel stride = cin), so an RDB's growing concatenation is
 * four packed buffers of 96, 128, 160 and 192 channels: conv_k's output passes through leaky_relu
 * straight into its column slice of the next buffer, and the previous buffer is copied into the
 * slice before it (cast bf16 -> bf16, which writes a column slice).
 *
 * ============================== THE BANDED TAIL ==============================
 *
 * After the trunk, the four tail convolutions run on strips of kStrip tile rows with kHalo rows
 * of context each side: a 4x row reads at most two tile rows either way through the chain, so the
 * strip's middle rows are exact and the halo rows are dropped. The 4x-sized activations are then
 * strip-sized: ~45 MB instead of ~400 MB at a 256 tile.
 *
 * One card. Several instances (the three trainings) may run in one process.
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace esrgan {

using namespace rad::arch;

constexpr int64_t kTile = 256;      /* the largest tile side */
constexpr int64_t kOverlap = 32;    /* the core tiler's overlap, declared below */
constexpr int64_t kStrip = 32;      /* tail strip rows at tile resolution */
constexpr int64_t kHalo = 2;
constexpr int64_t kScale = 4;
constexpr int64_t kF = 64, kG = 32, kBlocks = 23;
constexpr int64_t kPx = kTile * kTile;
constexpr int64_t kStripRows = kStrip + 2 * kHalo;     /* tile rows a strip reads, at most */
constexpr double  kSlope = 0.2;
constexpr int32_t kLayoutPixels = 3;   /* patch 0045's pixel generator (core/gen/upscale.h) */

struct Conv {
    rad_op     op = 0;
    rad_weight w = 0, b = 0;
    int64_t    cin = 0, cout = 0;
    int        up = 1;
};

struct Rdb {
    Conv    conv[5];
    rad_op  act[4] = {}, copy[4] = {}, res = 0;
};

struct Model {
    Names nm{ "" };
    rad_buf b_out = 0;                    /* persistent: the 4x tile, packed (image_out) */
    rad_buf b_fea = 0, b_r = 0, b_a = 0, b_b = 0, b_g = 0;
    rad_buf b_c[4] = {};                  /* 96, 128, 160, 192 channels */
    rad_buf b_s1 = 0, b_s2 = 0, b_s3 = 0, b_o = 0;   /* the tail's strips */
    rad_op  op_r0 = 0, op_trunk_res = 0;
    rad_op  op_rrdb_res[kBlocks] = {};
    rad_op  op_tact[3] = {}, op_tout = 0;
    Conv    first, trunk, up2, up4, hr, last;
    Rdb     rdb[kBlocks][3];
};

/* Per instance, by slot (rad_build_slot / rad_slot): several upscalers share one process. */
static Model g_model[MAX_SLOTS];

/* ================================================================== declare */
static int conv(RadBuilder* b, Model& m, Conv* c, const char* ckpt, int64_t cin, int64_t cout,
                int up, int64_t max_px, rad_buf x, rad_buf y) {
    Names& nm = m.nm;
    c->cin = cin;
    c->cout = cout;
    c->up = up;
    const char* wn = nm.f("%s.weight", ckpt);
    const char* bn = nm.f("%s.bias", ckpt);
    if (map_copy(b, wn, nm.ckpt("%s.weight", ckpt)) < 0 || map_copy(b, bn, nm.ckpt("%s.bias", ckpt)) < 0)
        return RAD_E_INVAL;
    c->w = decl_w(b, wn, RAD_BF16, { cout, cin, 3, 3 }, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(0));
    c->b = decl_w(b, bn, RAD_BF16, { cout }, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(0));
    c->op = RAD_OP(b, "conv2d_nhwc",
                         RAD_PARAMS(RAD_RANGE("M", 1, max_px), RAD_INT("cin", cin),
                                    RAD_INT("cout", cout), RAD_INT("k", 3), RAD_INT("stride", 1),
                                    RAD_STR("pad", "same"), RAD_INT("up", up),
                                    RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(c->w, c->b));
    /* The first convolution reads the core's tile, which is no declared buffer. */
    c->op = x ? rw(b, c->op, { x }, { y }) : rw(b, c->op, {}, { y });
    return c->w && c->b && c->op ? RAD_OK : RAD_E_INVAL;
}

static rad_op leaky(RadBuilder* b, int64_t max_rows, int64_t n, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "leaky_relu",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16"), RAD_F64("slope", kSlope)),
                        RAD_NOWEIGHTS),
              { x }, { y });
}

static rad_op copy(RadBuilder* b, int64_t max_rows, int64_t n, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n", n),
                                   RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                        RAD_NOWEIGHTS),
              { x }, { y });
}

static rad_op scale_add(RadBuilder* b, double scale, rad_buf x, rad_buf r, rad_buf y) {
    return rw(b, RAD_OP(b, "scale_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, kPx), RAD_INT("n", kF),
                                   RAD_STR("dtype", "bf16"), RAD_F64("scale", scale)),
                        RAD_NOWEIGHTS),
              { x, r }, { y });
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS) return RAD_E_INVAL;
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: esrgan runs on one card; serve it with a tensor-parallel size "
                        "of 1\n");
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "esrgan.scale", 4) != kScale) {
        fprintf(stderr, "radiance: esrgan: only the 4x RRDBNet is served\n");
        return RAD_E_UNSUPPORTED;
    }
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;
    const int64_t T = kTile, TS = kTile * kScale;
    m.b_out = decl_b(b, nm.f("esrgan.out"), RAD_BF16, { TS, TS * 3 }, RAD_BUF_PERSIST);
    m.b_fea = decl_b(b, nm.f("esrgan.fea"), RAD_BF16, { kPx, kF });
    m.b_r   = decl_b(b, nm.f("esrgan.r"), RAD_BF16, { kPx, kF });
    m.b_a   = decl_b(b, nm.f("esrgan.a"), RAD_BF16, { kPx, kF });
    m.b_b   = decl_b(b, nm.f("esrgan.b"), RAD_BF16, { kPx, kF });
    m.b_g   = decl_b(b, nm.f("esrgan.g"), RAD_BF16, { kPx, kG });
    for (int k = 0; k < 4; ++k)
        m.b_c[k] = decl_b(b, nm.f("esrgan.cat%d", k), RAD_BF16, { kPx, kF + kG * (k + 1) });
    const int64_t s1 = kStripRows * 2 * T * 2, s2 = kStripRows * 4 * T * 4;
    m.b_s1 = decl_b(b, nm.f("esrgan.up2"), RAD_BF16, { s1, kF });
    m.b_s2 = decl_b(b, nm.f("esrgan.up4"), RAD_BF16, { s2, kF });
    m.b_s3 = decl_b(b, nm.f("esrgan.hr"), RAD_BF16, { s2, kF });
    m.b_o  = decl_b(b, nm.f("esrgan.rgb"), RAD_BF16, { s2, 3 });

    /* ---- the first convolution, straight off the packed tile; the RRDBs' running input */
    /* The tile comes in the core's `px` (a raw pointer, read by no declared buffer). */
    RAD_ARCH_TRY(conv(b, m, &m.first, "model.0", 3, kF, 1, kPx, RAD_NULL_HANDLE, m.b_fea));
    {
        /* The weights are served bf16; the releases' f32 is cast by the recipe. */
        const uint32_t dt = weight_codes_dtype(b, nm.f("model.0.weight"), RAD_BF16);
        if (dt != RAD_BF16) {
            fprintf(stderr, "radiance: esrgan: the weights are stored %s; convert with "
                            "a recipe that casts them to bf16\n",
                    rad_dtype_name(dt));
            return RAD_E_UNSUPPORTED;
        }
    }
    m.op_r0 = copy(b, kPx, kF, m.b_fea, m.b_r);
    if (!m.op_r0) return RAD_E_INVAL;

    /* ---- the body: RDB j of an RRDB reads `x` and writes `y`, x in {r, a, b} */
    for (int64_t i = 0; i < kBlocks; ++i) {
        const rad_buf in[3] = { m.b_r, m.b_a, m.b_b }, out[3] = { m.b_a, m.b_b, m.b_a };
        for (int j = 0; j < 3; ++j) {
            Rdb& d = m.rdb[i][j];
            const rad_buf x = in[j], y = out[j];
            for (int k = 0; k < 5; ++k) {
                const int64_t cin = kF + kG * k, cout = k == 4 ? kF : kG;
                const rad_buf src = k == 0 ? x : m.b_c[k - 1];
                RAD_ARCH_TRY(conv(b, m, &d.conv[k],
                                  nm.ckpt("model.1.sub.%lld.RDB%d.conv%d.0", (long long)i, j + 1, k + 1),
                                  cin, cout, 1, kPx, src, k == 4 ? y : m.b_g));
                if (k == 4) break;
                /* x_{k+1} into its slice of the next concatenation, then what precedes it. */
                d.act[k] = leaky(b, kPx, kG, m.b_g, m.b_c[k]);
                d.copy[k] = copy(b, kPx, cin, src, m.b_c[k]);
                if (!d.act[k] || !d.copy[k]) return RAD_E_INVAL;
            }
            d.res = scale_add(b, 0.2, y, x, y);
            if (!d.res) return RAD_E_INVAL;
        }
        m.op_rrdb_res[i] = scale_add(b, 0.2, m.b_a, m.b_r, m.b_r);
        if (!m.op_rrdb_res[i]) return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(conv(b, m, &m.trunk, "model.1.sub.23", kF, kF, 1, kPx, m.b_r, m.b_a));
    m.op_trunk_res = scale_add(b, 1.0, m.b_a, m.b_fea, m.b_a);
    if (!m.op_trunk_res) return RAD_E_INVAL;

    /* ---- the tail, strip by strip */
    RAD_ARCH_TRY(conv(b, m, &m.up2, "model.3", kF, kF, 2, s1, m.b_a, m.b_s1));
    m.op_tact[0] = leaky(b, s1, kF, m.b_s1, m.b_s1);
    RAD_ARCH_TRY(conv(b, m, &m.up4, "model.6", kF, kF, 2, s2, m.b_s1, m.b_s2));
    m.op_tact[1] = leaky(b, s2, kF, m.b_s2, m.b_s2);
    RAD_ARCH_TRY(conv(b, m, &m.hr, "model.8", kF, kF, 1, s2, m.b_s2, m.b_s3));
    m.op_tact[2] = leaky(b, s2, kF, m.b_s3, m.b_s3);
    RAD_ARCH_TRY(conv(b, m, &m.last, "model.10", kF, 3, 1, s2, m.b_s3, m.b_o));
    /* A strip's kept rows are one contiguous run in the strip and in the packed `out`, copied as
     * rows of 12 values (a 4x pixel row is 12 w values: any tile width divides). */
    m.op_tout = copy(b, kStrip * kScale * TS / 4, 12, m.b_o, m.b_out);
    /* Every strip reads the trunk's output again, so it lives to the tail's last op: the strips'
     * buffers must not take its bytes. */
    if (m.op_tout) rad_op_reads(b, m.op_tout, &m.b_a, 1);
    for (rad_op o : m.op_tact) if (!o) return RAD_E_INVAL;
    if (!m.op_tout) return RAD_E_INVAL;

    RadGeneratorDecl d{};
    d.name = rad_meta_gets(meta, "esrgan.name", "esrgan");
    d.layout = kLayoutPixels;
    d.latent_scale = kScale;
    d.size_multiple = kTile;
    d.max_tokens = kPx;
    d.slot_rows = kOverlap;
    d.ref_area = (int64_t)1 << 20;
    d.pixel_channels = 3;
    d.max_refs = 1;
    d.max_lanes = 1;
    d.image_out = m.b_out;
    RAD_ARCH_TRY(rad_declare_generator(b, &d));
    rad_note(b, "RRDBNet 4x -- %lld RRDBs of 64 features, tiles of %lld, bf16",
             (long long)kBlocks, (long long)kTile);
    return RAD_OK;
}

/* ================================================================== step */
static inline const char* at(RadCtx* c, rad_buf h, int64_t elems) {
    return (const char*)rad_buf_ptr(c, h) + elems * (int64_t)sizeof(uint16_t);
}

/* A packed image [H, W * C] at `elems` into a buffer. */
static inline RadOperand img(RadCtx* c, rad_buf h, int64_t H, int64_t W, int64_t C,
                             int64_t elems = 0) {
    return RAD_P_T2(at(c, h, elems), RAD_BF16, H, W * C);
}

static void run_conv(RadCtx* c, const Conv& v, RadOperand x, RadOperand y, int64_t px) {
    RAD_ISSUE_N(c, v.op, px, x, RAD_W(v.w), RAD_W(v.b), y);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const RadGenBatch* G = batch->gen_b;
    if (batch->gen != RAD_GEN_PASS_DECODE || !G || G->n_px != 1 || !G->px || !G->px_h) {
        rad_step_fail(c, "esrgan is an upscaler and runs a tile's decode pass only");
        return;
    }
    const int64_t h = G->px_h[1], w = G->px_h[2], P = w * h;
    if (w < 1 || h < 1 || w > kTile || h > kTile || G->dec_width != w * kScale ||
        G->dec_height != h * kScale) {
        rad_step_fail(c, "esrgan: a tile larger than the declared one, or not 4x");
        return;
    }
    const RadOperand tile = RAD_P_T2(G->px, RAD_BF16, h, w * 3);

    /* The first convolution off the packed tile, then the body's input. */
    run_conv(c, m.first, tile, img(c, m.b_fea, h, w, kF), P);
    RAD_ISSUE_N(c, m.op_r0, P, brows(m.b_fea, P), brows(m.b_r, P));

    for (int64_t i = 0; i < kBlocks; ++i) {
        const rad_buf in[3] = { m.b_r, m.b_a, m.b_b }, out[3] = { m.b_a, m.b_b, m.b_a };
        for (int j = 0; j < 3; ++j) {
            const Rdb& d = m.rdb[i][j];
            const rad_buf x = in[j], y = out[j];
            for (int k = 0; k < 5; ++k) {
                const int64_t cin = kF + kG * k;
                const rad_buf src = k == 0 ? x : m.b_c[k - 1];
                run_conv(c, d.conv[k], img(c, src, h, w, cin),
                         img(c, k == 4 ? y : m.b_g, h, w, k == 4 ? kF : kG), P);
                if (k == 4) break;
                RAD_ISSUE_N(c, d.act[k], P, brows(m.b_g, P), bcol(m.b_c[k], cin, kG, P));
                RAD_ISSUE_N(c, d.copy[k], P, brows(src, P), bcol(m.b_c[k], 0, cin, P));
            }
            RAD_ISSUE_N(c, d.res, P, brows(y, P), brows(x, P), brows(y, P));
        }
        RAD_ISSUE_N(c, m.op_rrdb_res[i], P, brows(m.b_a, P), brows(m.b_r, P), brows(m.b_r, P));
    }
    run_conv(c, m.trunk, img(c, m.b_r, h, w, kF), img(c, m.b_a, h, w, kF), P);
    RAD_ISSUE_N(c, m.op_trunk_res, P, brows(m.b_a, P), brows(m.b_fea, P), brows(m.b_a, P));

    /* The tail over strips of tile rows with their halo; each strip's middle rows go to `out`. */
    for (int64_t y0 = 0; y0 < h; y0 += kStrip) {
        const int64_t begin = std::max<int64_t>(0, y0 - kHalo);
        const int64_t end = std::min<int64_t>(h, y0 + kStrip + kHalo), rows = end - begin;
        const int64_t r2 = rows * 2, w2 = w * 2, r4 = rows * 4, w4 = w * 4;
        run_conv(c, m.up2, img(c, m.b_a, rows, w, kF, begin * w * kF), img(c, m.b_s1, r2, w2, kF),
                 r2 * w2);
        RAD_ISSUE_N(c, m.op_tact[0], r2 * w2, img(c, m.b_s1, r2 * w2, 1, kF),
                    img(c, m.b_s1, r2 * w2, 1, kF));
        run_conv(c, m.up4, img(c, m.b_s1, r2, w2, kF), img(c, m.b_s2, r4, w4, kF), r4 * w4);
        RAD_ISSUE_N(c, m.op_tact[1], r4 * w4, img(c, m.b_s2, r4 * w4, 1, kF),
                    img(c, m.b_s2, r4 * w4, 1, kF));
        run_conv(c, m.hr, img(c, m.b_s2, r4, w4, kF), img(c, m.b_s3, r4, w4, kF), r4 * w4);
        RAD_ISSUE_N(c, m.op_tact[2], r4 * w4, img(c, m.b_s3, r4 * w4, 1, kF),
                    img(c, m.b_s3, r4 * w4, 1, kF));
        run_conv(c, m.last, img(c, m.b_s3, r4, w4, kF), img(c, m.b_o, r4, w4, 3), r4 * w4);
        const int64_t keep0 = (y0 - begin) * kScale;
        const int64_t keep = (std::min<int64_t>(h, y0 + kStrip) - y0) * kScale;
        const int64_t runs = keep * w4 * 3 / 12;
        RAD_ISSUE_N(c, m.op_tout, runs, RAD_P_T2(at(c, m.b_o, keep0 * w4 * 3), RAD_BF16, runs, 12),
                    RAD_P_T2(at(c, m.b_out, y0 * kScale * w4 * 3), RAD_BF16, runs, 12));
    }
}

/* ================================================================== the probe */
/* A pass carries no token rows: the tile is in the declared buffers. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = 1;
    return RAD_OK;
}

}  /* namespace esrgan */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(esrgan)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(esrgan, "esrgan", "", "0.1.0",
                "RRDBNet 4x upscalers (4x-ESRGAN, 4x-UltraSharp, RealESRGAN_x4plus) on the card: "
                "23 RRDBs of 64 features in 256-pixel tiles, a banded 4x tail; bf16")
#endif
