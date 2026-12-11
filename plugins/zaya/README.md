# ZAYA1.5 BF16 for Radman

These out-of-tree plugins support the Zyphra ZAYA1.5-8B-Diffusion checkpoint at TP1. The
autoregressive profile uses BF16 weights and KV. The diffusion profile adds 16 mask rows to the
same trunk forward that verifies up to seven proposals. The mask rows attend to the prefix through
the committed anchor and to each other. Paged KV and the CCA ring receive only causal rows.
The next causal step addresses history by the accepted position.

The standard Radman block driver provides the verified bonus token and its position. The ZAYA
plugin gathers the corresponding seven mask states, scores them with the diffusion output layer
and reranks each row's 32 highest output logits with the rank-256 Markov head. The target sampler
verifies these deterministic proposals, including for requests using temperature. The block
driver's context callback carries no transformer work.

## Build and weights

Build with Radman's normal build-engine flow, or configure this plugin against the matching SDK
and use `scripts/build-tree BUILD_DIR zaya libradzaya`. The kernel hierarchy uses `libradzaya`
and `libgeneric` alongside the normal RDNA4 kernels.

The diffusion profile can load the same RAD trunk as the autoregressive profile and a separate
three-weight RAD sidecar. Convert the original checkpoint with `rad-convert --max-spec 0
--kv-cache-dtype bf16 --chat-template SOURCE/chat_template.jinja SOURCE -o TRUNK.rad`. The
sidecar uses the real shard contents as its manifest because the published index omits
`diffusion_output_layer.weight`.

```sh
python3 plugins/zaya/prepare_draft.py SOURCE/draft-heads.safetensors zaya-mapped.safetensors
rad-sidecar TRUNK.rad --add zaya-mapped.safetensors -o DRAFT.rad
```

In the diffusion model entry, use `model: TRUNK.rad`, `weight-sidecar: DRAFT.rad` and
`num-speculative-tokens: 7`. Set `num-speculative-tokens: 0` for the autoregressive profile.
The plugin also supports an all-in-one conversion with `--max-spec 7
--quant 'draft.markov.succ=cast:dtype=bf16'`.

Run `test_cca.py LIBRARY SOURCE --hip /path/to/libamdhip64.so --single-forward` with PyTorch,
safetensors and Transformers to compare the actual checkpoint's layer-0 CCA against its reference,
including rejection of all seven drafts, and check canvas attention against an explicit mask.

The `zaya1.5-8b-diffusion-iq4` profile uses IQ4_NL only for routed expert projections.
Convert it with the same trunk-only invocation and add
`--set zaya.expert_encoding=iq4_nl --quant 'blk.*.expert.*=ggml:type=iq4_nl'`.
It uses the same three-tensor diffusion sidecar and BF16 attention and KV.
