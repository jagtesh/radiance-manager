#!/usr/bin/env python3
"""Build a combined N2LORA01 runtime adapter binary for the Neutrino-2 plugin.

Combines an optional dense weight-delta NPZ (via low-rank randomized SVD) and/or an
optional PEFT LoRA directory into a flat FP16 N2LORA01 binary loaded via
`plugin-options: { neutrino2: { lora: <path> } }`.
"""
import argparse, json, os, pathlib, struct, time
import numpy as np


def rsvd(W, rank=32, oversample=16, n_iter=3, seed=42):
    """Randomized SVD for [M, K] float32 -> B [M, rank], A [rank, K] with B @ A ~= W."""
    rng = np.random.default_rng(seed)
    M, K = W.shape
    p = min(rank + oversample, min(M, K))
    Omega = rng.standard_normal((K, p), dtype=np.float32)
    Y = W @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Z = W.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = W @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B_small = Q.T @ W
    U_b, S, Vt = np.linalg.svd(B_small, full_matrices=False)
    U = Q @ U_b[:, :rank]
    S = S[:rank]
    Vt = Vt[:rank, :]
    s_sqrt = np.sqrt(np.maximum(S, 0.0)).astype(np.float32)
    B = (U * s_sqrt[None, :]).astype(np.float16)
    A = (s_sqrt[:, None] * Vt).astype(np.float16)
    return B, A


def load_safetensors(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        base = 8 + hdr_len
        out = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            f.seek(base + lo)
            dt = {"F32": np.float32, "F16": np.float16}[meta["dtype"]]
            out[k] = np.frombuffer(f.read(hi - lo), dtype=dt).reshape(meta["shape"]).copy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delta-npz", type=pathlib.Path, default=None,
                    help="Optional dense delta NPZ (keys: model__llm__layers__<l>__attn__<name>__weight)")
    ap.add_argument("--delta-rank", type=int, default=32, help="SVD rank for --delta-npz (default: 32)")
    ap.add_argument("--peft-dir", type=pathlib.Path, default=None,
                    help="Optional PEFT LoRA directory (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("-o", "--out", type=pathlib.Path, required=True, help="Output N2LORA01 .bin path")
    args = ap.parse_args()

    if not args.delta_npz and not args.peft_dir:
        ap.error("Specify at least one of --delta-npz or --peft-dir")

    t0 = time.time()
    sw = np.load(args.delta_npz) if args.delta_npz else None
    ub = None
    ub_scale = 1.0
    if args.peft_dir:
        ub = load_safetensors(args.peft_dir / "adapter_model.safetensors")
        ub_cfg = json.load(open(args.peft_dir / "adapter_config.json"))
        ub_scale = float(ub_cfg["lora_alpha"]) / float(ub_cfg["r"])

    # proj: 0=q, 1=k, 2=v, 3=o, 4=og, 5=lm_head
    proj_specs = [
        (0, "wq_du",     "q_proj.linear"),
        (1, "wk_dv",     "k_proj.linear"),
        (2, "wv_dv",     "v_proj.linear"),
        (3, "wo_ud",     "o_proj.linear"),
        (4, "gate_attn", "o_proj.gate_proj"),
    ]

    entries = []
    for l in range(24):
        for pid, sw_name, ub_name in proj_specs:
            A_parts, B_parts = [], []
            if sw is not None:
                sw_key = f"model__llm__layers__{l}__attn__{sw_name}__weight"
                if sw_key in sw.files:
                    W_sw = sw[sw_key].astype(np.float32)
                    B_sw, A_sw = rsvd(W_sw, rank=args.delta_rank, oversample=16, n_iter=3, seed=42 + l * 8 + pid)
                    A_parts.append(A_sw)
                    B_parts.append(B_sw)
            if ub is not None:
                ub_prefix = f"base_model.model.model.language_model.layers.{l}.self_attn.{ub_name}"
                ka, kb = f"{ub_prefix}.lora_A.weight", f"{ub_prefix}.lora_B.weight"
                if ka in ub and kb in ub:
                    A_parts.append(ub[ka].astype(np.float16))
                    B_parts.append((ub[kb].astype(np.float32) * ub_scale).astype(np.float16))
            if not A_parts:
                continue
            A = np.ascontiguousarray(np.vstack(A_parts), dtype=np.float16)
            B = np.ascontiguousarray(np.hstack(B_parts), dtype=np.float16)
            M, r = B.shape
            r2, K = A.shape
            assert r == r2
            entries.append((l, pid, r, M, K, A, B))
        if (l + 1) % 6 == 0:
            print(f"  processed layers 0..{l} ({time.time() - t0:.1f}s)", flush=True)

    if sw is not None and "model__llm__unembed__weight" in sw.files:
        print("  computing low-rank SVD for model__llm__unembed__weight ...", flush=True)
        W_lm = sw["model__llm__unembed__weight"].astype(np.float32)
        B_lm, A_lm = rsvd(W_lm, rank=args.delta_rank, oversample=16, n_iter=3, seed=999)
        entries.append((0, 5, args.delta_rank, W_lm.shape[0], W_lm.shape[1],
                        np.ascontiguousarray(A_lm), np.ascontiguousarray(B_lm)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_ent = len(entries)
    hdr_bytes = 16 + n_ent * 40
    off = (hdr_bytes + 63) & ~63
    meta_rows = []
    for (l, pid, r, M, K, A, B) in entries:
        off_A = off
        off = (off_A + A.nbytes + 63) & ~63
        off_B = off
        off = (off_B + B.nbytes + 63) & ~63
        meta_rows.append((l, pid, r, M, K, off_A, off_B))

    with args.out.open("wb") as f:
        f.write(struct.pack("<8sII", b"N2LORA01", n_ent, 0))
        for row in meta_rows:
            f.write(struct.pack("<IIIIIIQQ", row[0], row[1], row[2], row[3], row[4], 0, row[5], row[6]))
        for (l, pid, r, M, K, A, B), row in zip(entries, meta_rows):
            f.seek(row[5]); f.write(A.tobytes())
            f.seek(row[6]); f.write(B.tobytes())
        if f.tell() < off:
            f.write(b"\x00" * (off - f.tell()))

    print(f"Wrote {args.out} ({args.out.stat().st_size / (1024*1024):.1f} MiB, {n_ent} entries) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
