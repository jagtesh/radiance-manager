#!/usr/bin/env python3
"""Pack Fermion Neutrino-2 (FV51MAC1) + Neutrino-2-Draft (FEAG3M01) directly into
a raw safetensors checkpoint directory for `rad-convert` (~4.98 GB, zero expansion).

Usage:
  scripts/pack-neutrino2-ckpt.py --target ./neutrino-2-mac.weights \
                                 --draft  ./neutrino-2-draft-mac-v4.weights \
                                 ./packed-ckpt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import struct
import time

import numpy as np

DTYPE_MAP = {
    "|u1": "U8",
    "|i1": "I8",
    "<f2": "F16",
    "<f4": "F32",
    "<u4": "U32",
    "<i4": "I32",
}


def read_fermion_catalog(path: pathlib.Path, magic_exp: bytes):
    with path.open("rb") as f:
        magic, jlen = struct.unpack("<8sQ", f.read(16))
        if magic != magic_exp:
            raise ValueError(f"{path}: expected {magic_exp!r}, got {magic!r}")
        cat = json.loads(f.read(jlen))
    return cat


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    bf = ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
    return bf.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=pathlib.Path)
    ap.add_argument("--target", type=pathlib.Path, required=True,
                    help="Path to neutrino-2-mac.weights (FV51MAC1)")
    ap.add_argument("--draft", type=pathlib.Path, required=True,
                    help="Path to neutrino-2-draft-mac-v4.weights (FEAG3M01)")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tcat = read_fermion_catalog(args.target, b"FV51MAC1")
    dcat = read_fermion_catalog(args.draft, b"FEAG3M01")

    # Build config.json with model_type="neutrino2" so rad-convert selects our plugin
    cfg = dict(tcat["config"])
    cfg["model_type"] = "neutrino2"
    cfg["architectures"] = ["Neutrino2ForCausalLM"]
    cfg.pop("quantization_config", None)
    cfg.pop("vision_config", None)
    cfg.pop("mtp_config", None)
    cfg["neutrino2_head_meta"] = tcat["head_meta"]
    cfg["neutrino2_embed_meta"] = tcat["embed_meta"]
    cfg["neutrino2_draft"] = dcat["config"]
    for e in tcat["entries"]:
        if e["name"].endswith(".moe.gu_pay") or e["name"].endswith(".moe.dn_pay"):
            cfg["n2_bytes_" + e["name"].replace(".", "_")] = e["nbytes"]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    src_dir = args.target.parent
    for fname in ("tokenizer.json", "chat_template.jinja", "LICENSE.md", "NOTICE"):
        sp = src_dir / fname
        if sp.exists():
            shutil.copy2(sp, out_dir / fname)

    # Plan all tensors: stream directly from source files into model.safetensors
    # (transforming only tiny side.* conv/norm weights to match libr4d BF16 layouts where convenient)
    records = []  # (name, st_dtype, shape, src_kind, src_offset, nbytes, extra_bytes)

    with args.target.open("rb") as tf:
        for e in tcat["entries"]:
            name = e["name"]
            dt = DTYPE_MAP[e["dtype"]]
            shp = list(e["shape"])
            # Normalize full-layer static_weight [4, 1024] -> [1024, 4] BF16 reversed (causal_conv1d order)
            if name.endswith(".sconv.static_weight"):
                tf.seek(e["offset"])
                arr = np.frombuffer(tf.read(e["nbytes"]), dtype="<f4").reshape(shp)  # [4, 1024]
                rev = np.ascontiguousarray(arr[::-1, :].T)  # [1024, 4]
                raw = f32_to_bf16_bytes(rev)
                new_name = name[:-len(".static_weight")] + ".weight"
                records.append((new_name, "BF16", [1024, 4], "mem", 0, len(raw), raw))
            elif name.endswith(".conv1d.weight"):
                tf.seek(e["offset"])
                arr = np.frombuffer(tf.read(e["nbytes"]), dtype="<f4").reshape(shp)  # [C, 1, 4]
                raw = f32_to_bf16_bytes(arr.reshape(shp[0], shp[2]))
                new_name = name[:-len(".conv1d.weight")] + ".weight"
                records.append((new_name, "BF16", [shp[0], shp[2]], "mem", 0, len(raw), raw))
            elif (name.endswith(".sink_proj.weight") or
                  name.endswith(".q_proj.norm.scale") or
                  name.endswith(".relative_position_bias.norm.scale") or
                  name.endswith(".relative_position_bias.proj") or
                  name.endswith(".sconv.weight_proj.weight") or
                  "_message_gate." in name):
                tf.seek(e["offset"])
                arr = np.frombuffer(tf.read(e["nbytes"]), dtype=e["dtype"]).reshape(shp)
                raw = f32_to_bf16_bytes(arr)
                records.append((name, "BF16", shp, "mem", 0, len(raw), raw))
            elif name == "side.message_input.query":
                records.append((name, dt, [48, 2304], "target", e["offset"], e["nbytes"], None))
            else:
                records.append((name, dt, shp, "target", e["offset"], e["nbytes"], None))

    for e in dcat["entries"]:
        name = "draft." + e["name"]
        dt = DTYPE_MAP[e["dtype"]]
        shp = list(e["shape"])
        records.append((name, dt, shp, "draft", e["offset"], e["nbytes"], None))

    # Build safetensors header
    header = {}
    off = 0
    for name, dt, shp, _, _, nb, _ in records:
        header[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + nb]}
        off += nb
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    st_path = out_dir / "model.safetensors"
    tmp_path = out_dir / "model.safetensors.part"
    BUF = 16 * 1024 * 1024
    with tmp_path.open("wb") as out, args.target.open("rb") as tf, args.draft.open("rb") as df:
        out.write(struct.pack("<Q", len(hdr_bytes)))
        out.write(hdr_bytes)
        for name, dt, shp, kind, soff, nb, raw in records:
            if kind == "mem":
                out.write(raw)
            else:
                src = tf if kind == "target" else df
                src.seek(soff)
                rem = nb
                while rem > 0:
                    chunk = src.read(min(BUF, rem))
                    if not chunk:
                        raise EOFError(f"short read for {name}")
                    out.write(chunk)
                    rem -= len(chunk)
    tmp_path.rename(st_path)
    print(f"Packed {len(records)} tensors ({off / 1e9:.3f} GB) to {st_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
