#!/usr/bin/env python3
"""Unpack Fermion Neutrino-2 (FV51MAC1) and Neutrino-2-Draft (FEAG3M01) into
HuggingFace safetensors directories ready for Radiance `rad-convert`.

Usage:
  scripts/unpack-neutrino2.py --verify
  scripts/unpack-neutrino2.py --target-src ./Neutrino-2 --draft-src ./Neutrino-2-Draft \
                              --target-out ./unpacked-target \
                              --draft-out  ./unpacked-draft
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Dict, Tuple

import numpy as np

# Exact centroid tables extracted from fermion_n2.metallib
NF4_H = np.array([
    -2.732421875, -2.068359375, -1.6181640625, -1.255859375,
    -0.9423828125, -0.65673828125, -0.387939453125, -0.12841796875,
     0.12841796875,  0.387939453125,  0.65673828125,  0.9423828125,
     1.255859375,  1.6181640625,  2.068359375,  2.732421875,
], dtype=np.float32)

NF5_H = np.array([
    -3.26171875, -2.69140625, -2.318359375, -2.029296875,
    -1.7880859375, -1.5771484375, -1.3876953125, -1.212890625,
    -1.0498046875, -0.8955078125, -0.748046875, -0.60546875,
    -0.46728515625, -0.331787109375, -0.1983642578125, -0.06597900390625,
     0.06597900390625,  0.1983642578125,  0.331787109375,  0.46728515625,
     0.60546875,  0.748046875,  0.8955078125,  1.0498046875,
     1.212890625,  1.3876953125,  1.5771484375,  1.7880859375,
     2.029296875,  2.318359375,  2.69140625,  3.26171875,
], dtype=np.float32)

NF3_H = np.array([
    -2.15234375, -1.34375, -0.755859375, -0.2451171875,
     0.2451171875,  0.755859375,  1.34375,  2.15234375,
], dtype=np.float32)

E3_NF4_F = np.frombuffer(struct.pack(
    "<16I",
    0xC02EE2BF, 0xC0046AC7, 0xBFCF1C25, 0xBFA0CC2F,
    0xBF713D3A, 0xBF28215D, 0xBEC6AE44, 0xBE0379B7,
    0x3E0379B7, 0x3EC6AE44, 0x3F28215D, 0x3F713D3A,
    0x3FA0CC2F, 0x3FCF1C25, 0x40046AC7, 0x402EE2BF,
), dtype=np.float32).copy()

E3_NF3_F = np.frombuffer(struct.pack(
    "<8I",
    0xC009B97A, 0xBFAC0538, 0xBF418990, 0xBE7AF9F9,
    0x3E7AF9F9, 0x3F418990, 0x3FAC0538, 0x4009B97A,
), dtype=np.float32).copy()

C_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <omp.h>

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while (!(m & 0x400)) { m <<= 1; e--; }
            m &= 0x3FF;
            u = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline void decode_hyb_vec4(uint16_t s, const int8_t* lut_i8, float scale, float out[4]) {
    uint16_t x = (uint16_t)(s ^ (s >> 8));
    x = (uint16_t)(x * 34997u);
    x = (uint16_t)(x ^ (x >> 7));
    uint16_t h1 = (uint16_t)(x * 56109u);
    uint32_t idx10 = (uint32_t)((h1 ^ (h1 >> 9)) & 0x3FFu);
    uint32_t signs = (uint32_t)((h1 >> 10) & 0xFu);
    uint32_t rot = (uint32_t)((h1 >> 14) & 0x3u);
    const int8_t* row = lut_i8 + idx10 * 4;
    float sc = scale * (1.0f / 36.0f);
    for (int j = 0; j < 4; ++j) {
        float v = (float)row[(j + rot) & 3u] * sc;
        if ((signs >> j) & 1u) v = -v;
        out[j] = v;
    }
}

/* Decode one hybrid trellis matrix [M, K] (M = nb*32, K = n_chunks * 576) into float32 out[M, K].
 * Works for MoE gu (n_chunks=4, r=4..8), MoE dn (n_chunks=2, r=4..8), and head.t3 (n_chunks=4, r=8). */
void decode_hyb_matrix(
    const uint8_t* pay,
    const uint16_t* al_f16,
    const int8_t* lut_i8,
    int nb, int n_chunks, int r,
    float* out
) {
    int K = n_chunks * 576;
    size_t blk_bytes = (size_t)576 * (size_t)r;
    size_t grp_bytes = (size_t)64 * (size_t)r;

    #pragma omp parallel for schedule(static)
    for (int rb = 0; rb < nb; ++rb) {
        for (int ch = 0; ch < n_chunks; ++ch) {
            const uint8_t* blk = pay + ((size_t)rb * n_chunks + ch) * blk_bytes;
            for (int lane = 0; lane < 32; ++lane) {
                int row = rb * 32 + lane;
                float scale = f16_to_f32(al_f16[row]);
                /* Read 9 groups -> 144 * r bits MSB-first into byte buffer */
                uint8_t bits[18 * 8]; /* max 144*8/8 = 144 bytes */
                int bpos = 0;
                for (int g = 0; g < 9; ++g) {
                    const uint8_t* gp = blk + (size_t)g * grp_bytes;
                    if (r == 8) {
                        uint32_t w[4];
                        memcpy(w, gp + lane * 16, 16);
                        for (int k = 0; k < 4; ++k) {
                            bits[bpos++] = (w[k] >> 24) & 0xFF;
                            bits[bpos++] = (w[k] >> 16) & 0xFF;
                            bits[bpos++] = (w[k] >>  8) & 0xFF;
                            bits[bpos++] = (w[k]      ) & 0xFF;
                        }
                        continue;
                    }
                    /* For r=4..7, first two u32s are at gp[lane*8 .. lane*8+7] */
                    uint32_t w0, w1;
                    memcpy(&w0, gp + lane * 8, 4);
                    memcpy(&w1, gp + lane * 8 + 4, 4);
                    bits[bpos++] = (w0 >> 24) & 0xFF;
                    bits[bpos++] = (w0 >> 16) & 0xFF;
                    bits[bpos++] = (w0 >>  8) & 0xFF;
                    bits[bpos++] = (w0      ) & 0xFF;
                    bits[bpos++] = (w1 >> 24) & 0xFF;
                    bits[bpos++] = (w1 >> 16) & 0xFF;
                    bits[bpos++] = (w1 >>  8) & 0xFF;
                    bits[bpos++] = (w1      ) & 0xFF;
                    if (r == 5) {
                        uint16_t w2;
                        memcpy(&w2, gp + 256 + lane * 2, 2);
                        bits[bpos++] = (w2 >> 8) & 0xFF;
                        bits[bpos++] = (w2     ) & 0xFF;
                    } else if (r == 6) {
                        uint32_t w2;
                        memcpy(&w2, gp + 256 + lane * 4, 4);
                        bits[bpos++] = (w2 >> 24) & 0xFF;
                        bits[bpos++] = (w2 >> 16) & 0xFF;
                        bits[bpos++] = (w2 >>  8) & 0xFF;
                        bits[bpos++] = (w2      ) & 0xFF;
                    } else if (r == 7) {
                        uint32_t w2; uint16_t w3;
                        memcpy(&w2, gp + 256 + lane * 4, 4);
                        memcpy(&w3, gp + 384 + lane * 2, 2);
                        bits[bpos++] = (w2 >> 24) & 0xFF;
                        bits[bpos++] = (w2 >> 16) & 0xFF;
                        bits[bpos++] = (w2 >>  8) & 0xFF;
                        bits[bpos++] = (w2      ) & 0xFF;
                        bits[bpos++] = (w3 >>  8) & 0xFF;
                        bits[bpos++] = (w3      ) & 0xFF;
                    }
                }
                /* Circular prepend last 2 bytes (16 bits) */
                int nbytes = bpos;
                uint8_t ext[146];
                ext[0] = bits[nbytes - 2];
                ext[1] = bits[nbytes - 1];
                memcpy(ext + 2, bits, (size_t)nbytes);

                float* dst = out + (size_t)row * K + ch * 576;
                for (int t = 0; t < 144; ++t) {
                    int bit_off = (t + 1) * r;
                    int by = bit_off >> 3;
                    int bi = bit_off & 7;
                    uint32_t val = ((uint32_t)ext[by] << 16) | ((uint32_t)ext[by + 1] << 8) | (uint32_t)ext[by + 2];
                    uint16_t s = (uint16_t)((val >> (8 - bi)) & 0xFFFFu);
                    decode_hyb_vec4(s, lut_i8, scale, dst + t * 4);
                }
            }
        }
    }
}

/* Decode embed.tail_p [n_rows, 4, 126] (r=7) into float32 [n_rows, 2304] */
void decode_embed_tail(
    const uint8_t* tail_p,
    const uint16_t* tail_al,
    const int8_t* lut_i8,
    int n_rows,
    float* out
) {
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < n_rows; ++row) {
        float scale = f16_to_f32(tail_al[row]);
        for (int ch = 0; ch < 4; ++ch) {
            const uint8_t* p = tail_p + ((size_t)row * 4 + ch) * 126;
            uint8_t sym[144];
            for (int g = 0; g < 18; ++g) {
                const uint8_t* gp = p + g * 7;
                uint64_t v = ((uint64_t)gp[0] << 48) | ((uint64_t)gp[1] << 40) |
                             ((uint64_t)gp[2] << 32) | ((uint64_t)gp[3] << 24) |
                             ((uint64_t)gp[4] << 16) | ((uint64_t)gp[5] <<  8) |
                             ((uint64_t)gp[6]);
                for (int j = 0; j < 8; ++j)
                    sym[g * 8 + j] = (uint8_t)((v >> ((7 - j) * 7)) & 0x7Fu);
            }
            float* dst = out + (size_t)row * 2304 + ch * 576;
            for (int t = 0; t < 144; ++t) {
                uint32_t s2 = sym[(t + 142) % 144];
                uint32_t s1 = sym[(t + 143) % 144];
                uint32_t s0 = sym[t];
                uint16_t s = (uint16_t)(((s2 << 14) | (s1 << 7) | s0) & 0xFFFFu);
                decode_hyb_vec4(s, lut_i8, scale, dst + t * 4);
            }
        }
    }
}

/* In-place R51_inv on W[M, B*D] + optional convert to BF16 (and optional interleave for w13).
 * Q is [B, B] row-major, sg is [B*D]. */
void unrotate_r51_to_bf16(
    const float* W_in,
    const float* Q,
    const float* sg,
    int M, int B, int D,
    int interleave_gu, /* if 1, M=2304: row i<1152 -> 2*i, row i>=1152 -> 2*(i-1152)+1 */
    uint16_t* out_bf16
) {
    int K = B * D;
    float inv_sqrt_d = 1.0f / sqrtf((float)D);
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* src = W_in + (size_t)m * K;
        float tmp[3072]; /* max K = 3072 */
        /* 1. u[b, d] = sum_k Q[k, b] * src[k, d]  (Q^T) */
        for (int b = 0; b < B; ++b) {
            float* ub = tmp + b * D;
            for (int d = 0; d < D; ++d) ub[d] = 0.0f;
            for (int k = 0; k < B; ++k) {
                float qkb = Q[k * B + b];
                const float* sk = src + k * D;
                for (int d = 0; d < D; ++d) ub[d] += qkb * sk[d];
            }
            /* 2. Normalized FWHT of length D */
            for (int len = 1; len < D; len <<= 1) {
                for (int i = 0; i < D; i += len * 2) {
                    for (int j = 0; j < len; ++j) {
                        float a = ub[i + j];
                        float c = ub[i + j + len];
                        ub[i + j] = a + c;
                        ub[i + j + len] = a - c;
                    }
                }
            }
            /* 3. Scale + sign + bf16 */
            int out_row = m;
            if (interleave_gu) {
                int half = M / 2;
                out_row = (m < half) ? (2 * m) : (2 * (m - half) + 1);
            }
            uint16_t* dst = out_bf16 + (size_t)out_row * K + b * D;
            const float* sgb = sg + b * D;
            for (int d = 0; d < D; ++d)
                dst[d] = f32_to_bf16(ub[d] * inv_sqrt_d * sgb[d]);
        }
    }
}

void f32_to_bf16_buf(const float* src, uint16_t* dst, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}
"""


def build_c_helper() -> ctypes.CDLL:
    so_path = pathlib.Path(tempfile.gettempdir()) / "libneutrino2_unpack.so"
    c_path = pathlib.Path(tempfile.gettempdir()) / "libneutrino2_unpack.c"
    if not c_path.exists() or c_path.read_text() != C_SRC or not so_path.exists():
        c_path.write_text(C_SRC)
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    i8p = ctypes.POINTER(ctypes.c_int8)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.decode_hyb_matrix.argtypes = [u8p, u16p, i8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p]
    lib.decode_embed_tail.argtypes = [u8p, u16p, i8p, ctypes.c_int, f32p]
    lib.unrotate_r51_to_bf16.argtypes = [f32p, f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, u16p]
    lib.f32_to_bf16_buf.argtypes = [f32p, u16p, ctypes.c_size_t]
    return lib


class FermionReader:
    def __init__(self, path: pathlib.Path, expected_magic: bytes):
        self.path = path
        self.f = open(path, "rb")
        magic, jlen = struct.unpack("<8sQ", self.f.read(16))
        if magic != expected_magic:
            raise ValueError(f"{path}: expected magic {expected_magic!r}, got {magic!r}")
        self.catalog = json.loads(self.f.read(jlen))
        self.entries = {e["name"]: e for e in self.catalog["entries"]}

    def read(self, name: str) -> np.ndarray:
        e = self.entries[name]
        self.f.seek(e["offset"])
        return np.frombuffer(self.f.read(e["nbytes"]), dtype=e["dtype"]).reshape(e["shape"]).copy()

    def read_raw_u16(self, name: str) -> np.ndarray:
        e = self.entries[name]
        self.f.seek(e["offset"])
        return np.frombuffer(self.f.read(e["nbytes"]), dtype=np.uint16).copy()

    def close(self):
        self.f.close()


def fwht_normalized(x: np.ndarray) -> np.ndarray:
    """Normalized FWHT along last axis (power-of-two length)."""
    D = x.shape[-1]
    y = x.astype(np.float32, copy=True)
    h = 1
    while h < D:
        y = y.reshape(*x.shape[:-1], D // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.concatenate([a + b, a - b], axis=-1)
        h *= 2
    return y.reshape(x.shape) * (1.0 / math.sqrt(D))


def unrotate_r51_np(W_rot: np.ndarray, Q: np.ndarray, sg: np.ndarray) -> np.ndarray:
    M, K = W_rot.shape
    B = Q.shape[0]
    D = K // B
    W = W_rot.reshape(M, B, D).astype(np.float32, copy=False)
    u = np.einsum("kb,mkd->mbd", Q.astype(np.float32), W, optimize=True)
    u = fwht_normalized(u)
    return (u * sg.astype(np.float32).reshape(1, B, D)).reshape(M, K)


def decode_nf4_g128(pay: np.ndarray, sc: np.ndarray, M: int, K: int, centroids: np.ndarray) -> np.ndarray:
    nb, ng = M // 32, K // 128
    p = pay.reshape(nb, ng, 4, 32, 16)
    lo = p & 0x0F
    hi = p >> 4
    nib = np.empty((nb, ng, 4, 32, 32), dtype=np.uint8)
    nib[..., 0::2] = lo
    nib[..., 1::2] = hi
    idx = nib.transpose(0, 3, 1, 2, 4).reshape(M, ng, 128)
    scale = sc.reshape(nb, ng, 32).transpose(0, 2, 1).reshape(M, ng, 1).astype(np.float32)
    return (centroids[idx] * scale).reshape(M, K)


def decode_nf5_g64(pay: np.ndarray, sc: np.ndarray, M: int, K: int) -> np.ndarray:
    nb, ng = M // 32, K // 64
    p = pay.reshape(nb, ng, 1280)
    lo0 = p[..., :512].view(np.uint32).reshape(nb, ng, 32, 4)
    lo1 = p[..., 512:1024].view(np.uint32).reshape(nb, ng, 32, 4)
    hi = p[..., 1024:1280].view(np.uint32).reshape(nb, ng, 32, 2)
    lo = np.concatenate([lo0, lo1], axis=-1)  # [nb, ng, 32, 8]
    idx = np.empty((nb, ng, 32, 64), dtype=np.uint8)
    for w in range(8):
        lw = lo[..., w]
        hb = (hi[..., w >> 2] >> ((w & 3) * 8)) & 0xFF
        for i in range(8):
            idx[..., w * 8 + i] = ((lw >> (4 * i)) & 0xF) | (((hb >> i) & 1) << 4)
    idx = idx.transpose(0, 2, 1, 3).reshape(M, ng, 64)
    scale = sc.reshape(nb, ng, 32).transpose(0, 2, 1).reshape(M, ng, 1).astype(np.float32)
    return (NF5_H[idx] * scale).reshape(M, K)


def decode_nf3_g128_tiled(pay: np.ndarray, sc: np.ndarray, M: int, K: int) -> np.ndarray:
    nb, ng = M // 32, K // 128
    p = pay.reshape(nb, ng, 1536)
    lo0 = p[..., :512].view(np.uint32).reshape(nb, ng, 32, 4)
    lo1 = p[..., 512:1024].view(np.uint32).reshape(nb, ng, 32, 4)
    hi = p[..., 1024:1536].view(np.uint32).reshape(nb, ng, 32, 4)
    lo = np.concatenate([lo0, lo1], axis=-1)  # [nb, ng, 32, 8]
    idx = np.empty((nb, ng, 32, 128), dtype=np.uint8)
    for w in range(8):
        lw = lo[..., w]
        hw = hi[..., w >> 1]
        hshift = (w & 1) * 16
        for i in range(16):
            idx[..., w * 16 + i] = ((lw >> (2 * i)) & 3) | (((hw >> (hshift + i)) & 1) << 2)
    idx = idx.transpose(0, 2, 1, 3).reshape(M, ng, 128)
    scale = sc.reshape(nb, ng, 32).transpose(0, 2, 1).reshape(M, ng, 1).astype(np.float32)
    return (NF3_H[idx] * scale).reshape(M, K)


def f32_to_bf16(arr: np.ndarray, lib: ctypes.CDLL) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    out = np.empty(a.shape, dtype=np.uint16)
    lib.f32_to_bf16_buf(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        a.size,
    )
    return out


def write_safetensors(path: pathlib.Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]):
    """Write a safetensors file. Each value is (dtype_str, shape, raw_bytes)."""
    header = {}
    offset = 0
    ordered = []
    for name in sorted(tensors.keys()):
        dt, shp, raw = tensors[name]
        n = len(raw)
        header[name] = {"dtype": dt, "shape": list(shp), "data_offsets": [offset, offset + n]}
        offset += n
        ordered.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    tmp = path.with_suffix(".safetensors.part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for raw in ordered:
            f.write(raw)
    tmp.rename(path)


def verify_against_inkling_rad(target_path: pathlib.Path, inkling_rad: pathlib.Path, lib: ctypes.CDLL):
    """Cross-check unpacked Neutrino-2 tensors against Inkling-2-Mini RAD (cosine similarity)."""
    rd = FermionReader(target_path, b"FV51MAC1")

    def rad_read_i8_fwht(rad_tensor_name: str, M: int, K: int, fwht: bool = True) -> np.ndarray:
        out = subprocess.check_output(
            [os.environ.get("RAD_INFO", "rad-info"), "--planes", rad_tensor_name, str(inkling_rad)],
            text=True,
        )
        planes = []
        for line in out.strip().splitlines():
            parts = line.split()
            planes.append((int(parts[0]), int(parts[1])))
        planes.sort(key=lambda x: -x[1])
        with open(inkling_rad, "rb") as rf:
            c_off, c_sz = planes[0]
            rf.seek(c_off)
            codes = np.frombuffer(rf.read(c_sz), dtype=np.int8).reshape(M, K).astype(np.float32)
            s_off, s_sz = planes[1]
            rf.seek(s_off)
            sc_u16 = np.frombuffer(rf.read(s_sz), dtype=np.uint16).reshape(M, K // 128)
            sc = (sc_u16.astype(np.uint32) << 16).view(np.float32)
        W = (codes.reshape(M, K // 128, 128) * sc[..., None]).reshape(M, K)
        if fwht:
            # Un-rotate fwht128 (unnormalized in recipe, normalized here -> cosine invariant!)
            W = fwht_normalized(W.reshape(M, K // 128, 128)).reshape(M, K)
        return W

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        a = a.astype(np.float64).ravel()
        b = b.astype(np.float64).ravel()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # 1. L00.attn.q (NF4 g128 + R51_inv)
    q0_rot = decode_nf4_g128(rd.read("L00.attn.q.pay"), rd.read("L00.attn.q.sc"), 3072, 2304, NF4_H)
    q0 = unrotate_r51_np(q0_rot, rd.read("L00.Q.attn_in"), rd.read("L00.sg.attn_in"))
    q0_ref = rad_read_i8_fwht("blk.0.wq", 3072, 2304, fwht=True)
    print(f"VERIFY L00.attn.q   cos_sim = {cos(q0, q0_ref):.5f}")

    # 2. L06.attn.q (NF4 g128 + R51_inv + EoRA)
    q6_rot = decode_nf4_g128(rd.read("L06.attn.q.pay"), rd.read("L06.attn.q.sc"), 3072, 2304, NF4_H)
    q6 = unrotate_r51_np(q6_rot, rd.read("L06.Q.attn_in"), rd.read("L06.sg.attn_in"))
    q6_eora = q6 + rd.read("L06.attn.q.eora_A").astype(np.float32) @ rd.read("L06.attn.q.eora_B").astype(np.float32)
    q6_ref = rad_read_i8_fwht("blk.6.wq", 3072, 2304, fwht=True)
    print(f"VERIFY L06.attn.q   cos_sim = {cos(q6, q6_ref):.5f} (with EoRA: {cos(q6_eora, q6_ref):.5f})")

    # 3. L06.attn.k (NF5 g64 + R51_inv)
    k6_rot = decode_nf5_g64(rd.read("L06.attn.k.pay"), rd.read("L06.attn.k.sc"), 1024, 2304)
    k6 = unrotate_r51_np(k6_rot, rd.read("L06.Q.attn_in"), rd.read("L06.sg.attn_in"))
    k6_ref = rad_read_i8_fwht("blk.6.wk", 1024, 2304, fwht=True)
    print(f"VERIFY L06.attn.k   cos_sim = {cos(k6, k6_ref):.5f}")

    # 4. L00.attn.o (NF4 g128 + R51_inv 3x1024)
    o0_rot = decode_nf4_g128(rd.read("L00.attn.o.pay"), rd.read("L00.attn.o.sc"), 2304, 3072, NF4_H)
    o0 = unrotate_r51_np(o0_rot, rd.read("L00.Q.o_in"), rd.read("L00.sg.o_in"))
    o0_ref = rad_read_i8_fwht("blk.0.wo", 2304, 3072, fwht=True)
    print(f"VERIFY L00.attn.o   cos_sim = {cos(o0, o0_ref):.5f}")

    # 5. embed (tiers 0, 1, 2, 3)
    emb = unpack_embed(rd, lib)
    emb_ref = rad_read_i8_fwht("token_embd.weight", 201024, 2304, fwht=False)
    tier = rd.read("embed.tier_of_tok")
    for t in range(4):
        idx = np.where(tier == t)[0][:500]
        print(f"VERIFY embed tier {t} (n={len(idx)}) cos_sim = {cos(emb[idx], emb_ref[idx]):.5f}")
    del emb, emb_ref

    # 6. head (tiers 0, 1, 2, 3 + inv_perm)
    hd = unpack_head(rd, lib)
    hd_ref = rad_read_i8_fwht("output.weight", 201024, 2304, fwht=False)
    fwdp = np.argsort(rd.read("head.inv_perm"))
    for label, sl in [("t1 (nf4)", slice(0, 500)), ("t2 (nf3)", slice(32768, 33268)),
                      ("t3 (hyb8)", slice(98304, 98804)), ("t0 (ctrl)", slice(200000, 200058))]:
        toks = fwdp[sl]
        print(f"VERIFY head {label:10s} cos_sim = {cos(hd[toks], hd_ref[toks]):.5f}")
    del hd, hd_ref

    # 7. MoE L00 expert 0 (r=4) and expert 2 (r=6 gu, r=5 dn) sanity stats
    lut = rd.read("exp_lut_i8")
    meta = rd.read("L00.moe.meta")
    gu_pay = rd.read("L00.moe.gu_pay")
    gu_al = rd.read_raw_u16("L00.moe.gu_al").reshape(128, 2304)
    dn_pay = rd.read("L00.moe.dn_pay")
    dn_al = rd.read_raw_u16("L00.moe.dn_al").reshape(128, 2304)
    Q_gu, sg_gu = rd.read("L00.Q.gu"), rd.read("L00.sg.gu")
    Q_dn, sg_dn = rd.read("L00.Q.dn"), rd.read("L00.sg.dn")
    for e in (0, 2):
        r_gu, r_dn, off_gu, off_dn = [int(x) for x in meta[e]]
        wgu = np.empty((2304, 2304), dtype=np.float32)
        lib.decode_hyb_matrix(
            gu_pay[off_gu:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            gu_al[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            72, 4, r_gu, wgu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        wgu = unrotate_r51_np(wgu, Q_gu, sg_gu)
        wdn = np.empty((2304, 1152), dtype=np.float32)
        lib.decode_hyb_matrix(
            dn_pay[off_dn:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dn_al[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            72, 2, r_dn, wdn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        wdn = unrotate_r51_np(wdn, Q_dn, sg_dn)
        print(f"VERIFY L00.moe e={e} (r_gu={r_gu}, r_dn={r_dn}): gu std={wgu.std():.5f} max={np.abs(wgu).max():.4f}, dn std={wdn.std():.5f} max={np.abs(wdn).max():.4f}")

    rd.close()


def unpack_embed(rd: FermionReader, lib: ctypes.CDLL) -> np.ndarray:
    V_PAD = 201024
    V_REAL = 200058
    H = 2304
    W = np.zeros((V_PAD, H), dtype=np.float32)
    tier = rd.read("embed.tier_of_tok")
    row = rd.read("embed.row_of_tok")
    Q = rd.read("embed.Q")
    sg = rd.read("embed.sg")

    # Tier 3: unrotated f32
    t0_w = rd.read("embed.t0_w")
    m3 = (tier == 3)
    W[:V_REAL][m3] = t0_w[row[m3]]

    # Tier 0: plain row-major NF4 g128
    q4_q = rd.read("embed.q4_q")  # [16384, 1152]
    q4_sc = rd.read("embed.q4_sc").astype(np.float32)  # [16384, 18]
    nib = np.empty((q4_q.shape[0], H), dtype=np.uint8)
    nib[:, 0::2] = q4_q & 0x0F
    nib[:, 1::2] = q4_q >> 4
    w0_rot = (E3_NF4_F[nib].reshape(-1, 18, 128) * q4_sc[..., None]).reshape(-1, H)
    w0 = unrotate_r51_np(w0_rot, Q, sg)
    m0 = (tier == 0)
    W[:V_REAL][m0] = w0[row[m0]]

    # Tier 1: plain row-major NF3 g128
    q3_q = rd.read("embed.q3_q")  # [32768, 864]
    q3_sc = rd.read("embed.q3_sc").astype(np.float32)  # [32768, 18]
    n1 = q3_q.shape[0]
    p3 = q3_q.reshape(n1, 18, 16, 3).astype(np.uint32)
    u24 = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
    idx3 = np.empty((n1, 18, 16, 8), dtype=np.uint8)
    for j in range(8):
        idx3[..., j] = (u24 >> (j * 3)) & 7
    w1_rot = (E3_NF3_F[idx3].reshape(n1, 18, 128) * q3_sc[..., None]).reshape(n1, H)
    w1 = unrotate_r51_np(w1_rot, Q, sg)
    m1 = (tier == 1)
    W[:V_REAL][m1] = w1[row[m1]]

    # Tier 2: tail_p (r=7 hybrid trellis)
    tail_p = rd.read("embed.tail_p")
    tail_al = rd.read_raw_u16("embed.tail_al")
    vlut = rd.read("vocab_lut_i8")
    n2 = tail_p.shape[0]
    w2_rot = np.empty((n2, H), dtype=np.float32)
    lib.decode_embed_tail(
        tail_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        tail_al.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        vlut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        n2,
        w2_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    w2 = unrotate_r51_np(w2_rot, Q, sg)
    m2 = (tier == 2)
    W[:V_REAL][m2] = w2[row[m2]]
    return W


def unpack_head(rd: FermionReader, lib: ctypes.CDLL) -> np.ndarray:
    V_PAD = 201024
    H = 2304
    hm = rd.catalog["head_meta"]
    n4, n3, nt, n0 = hm["n4"], hm["n3"], hm["nt"], hm["n0"]
    assert n4 + n3 + nt + n0 == 200058
    Q = rd.read("head.Q")
    sg = rd.read("head.sg")
    invp = rd.read("head.inv_perm")

    W_perm = np.empty((200058, H), dtype=np.float32)
    # Tier 1: NF4 g128
    t1_rot = decode_nf4_g128(rd.read("head.t1_pay"), rd.read("head.t1_sc"), n4, H, NF4_H)
    W_perm[0:n4] = unrotate_r51_np(t1_rot, Q, sg)
    # Tier 2: NF3 g128 tiled
    t2_rot = decode_nf3_g128_tiled(rd.read("head.t2_pay"), rd.read("head.t2_sc"), n3, H)
    W_perm[n4:n4 + n3] = unrotate_r51_np(t2_rot, Q, sg)
    # Tier 3: hyb r=8
    t3_pay = rd.read("head.t3_pay")
    t3_al = rd.read_raw_u16("head.t3_al")
    vlut = rd.read("vocab_lut_i8")
    t3_rot = np.empty((nt, H), dtype=np.float32)
    lib.decode_hyb_matrix(
        t3_pay.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        t3_al.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        vlut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        nt // 32, 4, 8,
        t3_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    W_perm[n4 + n3:n4 + n3 + nt] = unrotate_r51_np(t3_rot, Q, sg)
    # Tier 0: unrotated fp16
    W_perm[n4 + n3 + nt:] = rd.read("head.t0_w").astype(np.float32)

    W = np.zeros((V_PAD, H), dtype=np.float32)
    W[:200058] = W_perm[invp]
    return W


def unpack_target(src_dir: pathlib.Path, out_dir: pathlib.Path, lib: ctypes.CDLL):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rd = FermionReader(src_dir / "neutrino-2-mac.weights", b"FV51MAC1")

    # Emit clean config.json (no quantization_config, no vision_config, no mtp_config)
    cfg = dict(rd.catalog["config"])
    cfg.pop("quantization_config", None)
    cfg.pop("vision_config", None)
    cfg.pop("mtp_config", None)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for fname in ("tokenizer.json", "chat_template.jinja", "LICENSE.md", "NOTICE"):
        sp = src_dir / fname
        if sp.exists():
            shutil.copy2(sp, out_dir / fname)

    weight_map: Dict[str, str] = {}
    total_bytes = 0
    full_layers = {5, 11, 17, 23}
    n_shards = 25  # shard 1 = globals, shards 2..25 = layers 0..23

    def add_bf16(bag, name: str, arr_f32: np.ndarray):
        bf = f32_to_bf16(arr_f32, lib)
        bag[name] = ("BF16", bf.shape, bf.tobytes())

    def add_bf16_u16(bag, name: str, arr_u16: np.ndarray):
        bag[name] = ("BF16", arr_u16.shape, arr_u16.tobytes())

    def add_f32(bag, name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        bag[name] = ("F32", a.shape, a.tobytes())

    # Shard 1: global tensors
    print("[1/25] Unpacking embed, head, and global tensors...", flush=True)
    gbag = {}
    add_bf16(gbag, "model.llm.embed.weight", unpack_embed(rd, lib))
    add_bf16(gbag, "model.llm.unembed.weight", unpack_head(rd, lib))
    add_bf16(gbag, "model.llm.embed_norm.weight", rd.read("side.embed_tokens.embed_norm.weight"))
    add_bf16(gbag, "model.llm.norm.weight", rd.read("side.norm.weight"))
    add_f32(gbag, "model.llm.attn_res.output_query", rd.read("side.final_input.query"))
    msgq = rd.read("side.message_input.query")  # [12, 4, 2304]
    add_f32(gbag, "model.llm.middle_cycle_cross_pass_queries", msgq[:, [0, 3], :].reshape(24, 2304))
    add_f32(gbag, "model.llm.middle_cycle_cross_pass_kv_queries", msgq[:, [1, 2], :].reshape(24, 2304))
    for l in range(24):
        if l > 0:
            add_f32(gbag, f"model.llm.attn_res.attn_queries.{l - 1}", rd.read(f"side.layers.{l}.attention_input.query"))
        add_f32(gbag, f"model.llm.attn_res.mlp_queries.{l}", rd.read(f"side.layers.{l}.mlp_input.query"))
    sh_name = f"model-00001-of-{n_shards:05d}.safetensors"
    write_safetensors(out_dir / sh_name, gbag)
    for k, (_, _, raw) in gbag.items():
        weight_map[k] = sh_name
        total_bytes += len(raw)

    # Layers 0..23
    exp_lut = rd.read("exp_lut_i8")
    router_bias = rd.read("router_bias")  # [24, 128]
    wgu_tmp = np.empty((2304, 2304), dtype=np.float32)
    wdn_tmp = np.empty((2304, 1152), dtype=np.float32)
    w13_all = np.empty((128, 2304, 2304), dtype=np.uint16)
    w2_all = np.empty((128, 2304, 1152), dtype=np.uint16)

    for l in range(24):
        tl = time.time()
        lp = f"L{l:02d}"
        sp = f"side.layers.{l}"
        mp = f"model.llm.layers.{l}"
        full = l in full_layers
        core = 6 <= l <= 17
        lbag = {}

        # Norms
        if full:
            for nm in ("q_input", "k_input", "v_input"):
                add_bf16(lbag, f"{mp}.{nm}_norm.weight", rd.read(f"{sp}.{nm}_layernorm.weight"))
        else:
            add_bf16(lbag, f"{mp}.attn_norm.weight", rd.read(f"{sp}.input_layernorm.weight"))
        add_bf16(lbag, f"{mp}.mlp_norm.weight", rd.read(f"{sp}.post_attention_layernorm.weight"))

        # Attention linears
        Q_in, sg_in = rd.read(f"{lp}.Q.attn_in"), rd.read(f"{lp}.sg.attn_in")
        Q_o, sg_o = rd.read(f"{lp}.Q.o_in"), rd.read(f"{lp}.sg.o_in")

        wq = unrotate_r51_np(decode_nf4_g128(rd.read(f"{lp}.attn.q.pay"), rd.read(f"{lp}.attn.q.sc"), 3072, 2304, NF4_H), Q_in, sg_in)
        if core:
            wq += rd.read(f"{lp}.attn.q.eora_A").astype(np.float32) @ rd.read(f"{lp}.attn.q.eora_B").astype(np.float32)
        add_bf16(lbag, f"{mp}.attn.wq_du.weight", wq)

        if core:
            wk = unrotate_r51_np(decode_nf5_g64(rd.read(f"{lp}.attn.k.pay"), rd.read(f"{lp}.attn.k.sc"), 1024, 2304), Q_in, sg_in)
            wv = unrotate_r51_np(decode_nf5_g64(rd.read(f"{lp}.attn.v.pay"), rd.read(f"{lp}.attn.v.sc"), 1024, 2304), Q_in, sg_in)
        else:
            wk = unrotate_r51_np(decode_nf4_g128(rd.read(f"{lp}.attn.k.pay"), rd.read(f"{lp}.attn.k.sc"), 1024, 2304, NF4_H), Q_in, sg_in)
            wv = unrotate_r51_np(decode_nf4_g128(rd.read(f"{lp}.attn.v.pay"), rd.read(f"{lp}.attn.v.sc"), 1024, 2304, NF4_H), Q_in, sg_in)
        add_bf16(lbag, f"{mp}.attn.wk_dv.weight", wk)
        add_bf16(lbag, f"{mp}.attn.wv_dv.weight", wv)

        wr = unrotate_r51_np(decode_nf4_g128(rd.read(f"{lp}.attn.rel.pay"), rd.read(f"{lp}.attn.rel.sc"), 384, 2304, NF4_H), Q_in, sg_in)
        add_bf16(lbag, f"{mp}.attn.wr_du.weight", wr)

        wg = unrotate_r51_np(decode_nf4_g128(rd.read(f"{lp}.attn.og.pay"), rd.read(f"{lp}.attn.og.sc"), 3072, 2304, NF4_H), Q_in, sg_in)
        add_bf16(lbag, f"{mp}.attn.gate_attn.weight", wg)

        wo = unrotate_r51_np(decode_nf4_g128(rd.read(f"{lp}.attn.o.pay"), rd.read(f"{lp}.attn.o.sc"), 2304, 3072, NF4_H), Q_o, sg_o)
        if core:
            wo += rd.read(f"{lp}.attn.o.eora_A").astype(np.float32) @ rd.read(f"{lp}.attn.o.eora_B").astype(np.float32)
        add_bf16(lbag, f"{mp}.attn.wo_ud.weight", wo)

        # Attention side tensors
        add_bf16(lbag, f"{mp}.attn.attn_sink_proj.weight", rd.read(f"{sp}.self_attn.sink_proj.weight"))
        add_bf16(lbag, f"{mp}.attn.q_l2_clip.scale", rd.read(f"{sp}.self_attn.q_proj.norm.scale"))
        add_bf16(lbag, f"{mp}.attn.rel_l2_clip.scale", rd.read(f"{sp}.self_attn.relative_position_bias.norm.scale"))
        add_bf16(lbag, f"{mp}.attn.rel_logits_proj.proj", rd.read(f"{sp}.self_attn.relative_position_bias.proj"))
        if full:
            add_bf16(lbag, f"{mp}.attn.k_sconv.weight_proj", rd.read(f"{sp}.self_attn.k_proj.sconv.weight_proj.weight"))
            add_bf16(lbag, f"{mp}.attn.v_sconv.weight_proj", rd.read(f"{sp}.self_attn.v_proj.sconv.weight_proj.weight"))
            add_bf16(lbag, f"{mp}.attn.k_sconv.static_w", rd.read(f"{sp}.self_attn.k_proj.sconv.static_weight"))
            add_bf16(lbag, f"{mp}.attn.v_sconv.static_w", rd.read(f"{sp}.self_attn.v_proj.sconv.static_weight"))
        else:
            add_bf16(lbag, f"{mp}.attn.k_sconv.weight", rd.read(f"{sp}.self_attn.k_proj.sconv.conv1d.weight"))
            add_bf16(lbag, f"{mp}.attn.v_sconv.weight", rd.read(f"{sp}.self_attn.v_proj.sconv.conv1d.weight"))
        add_bf16(lbag, f"{mp}.attn_sconv.weight", rd.read(f"{sp}.post_attention_convolution.conv1d.weight"))
        add_bf16(lbag, f"{mp}.mlp_sconv.weight", rd.read(f"{sp}.post_mlp_convolution.conv1d.weight"))

        # Router
        add_f32(lbag, f"{mp}.mlp.gate.weight", rd.read(f"{sp}.mlp.gate.weight"))
        add_f32(lbag, f"{mp}.mlp.gate.bias", router_bias[l])

        # Core controllers
        if core:
            for rad_cn, ferm_cn in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                add_bf16(lbag, f"{mp}.controllers.{rad_cn}.down_weight", rd.read(f"{sp}.{ferm_cn}_message_gate.down_proj.weight"))
                add_bf16(lbag, f"{mp}.controllers.{rad_cn}.gain_weight", rd.read(f"{sp}.{ferm_cn}_message_gate.message_gate_proj.weight"))
                add_bf16(lbag, f"{mp}.controllers.{rad_cn}.forget_weight", rd.read(f"{sp}.{ferm_cn}_message_gate.forget_gate_proj.weight"))

        # MoE experts (128 experts)
        meta = rd.read(f"{lp}.moe.meta")
        gu_pay = rd.read(f"{lp}.moe.gu_pay")
        gu_al = rd.read_raw_u16(f"{lp}.moe.gu_al").reshape(128, 2304)
        dn_pay = rd.read(f"{lp}.moe.dn_pay")
        dn_al = rd.read_raw_u16(f"{lp}.moe.dn_al").reshape(128, 2304)
        Q_gu = np.ascontiguousarray(rd.read(f"{lp}.Q.gu"), dtype=np.float32)
        sg_gu = np.ascontiguousarray(rd.read(f"{lp}.sg.gu"), dtype=np.float32)
        Q_dn = np.ascontiguousarray(rd.read(f"{lp}.Q.dn"), dtype=np.float32)
        sg_dn = np.ascontiguousarray(rd.read(f"{lp}.sg.dn"), dtype=np.float32)

        for e in range(128):
            r_gu, r_dn, off_gu, off_dn = [int(x) for x in meta[e]]
            lib.decode_hyb_matrix(
                gu_pay[off_gu:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                gu_al[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                exp_lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                72, 4, r_gu, wgu_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            # interleave_gu=1 so Checkpoint::regroup_inkling_w13() restores [gate; up]
            lib.unrotate_r51_to_bf16(
                wgu_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Q_gu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sg_gu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                2304, 9, 256, 1,
                w13_all[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            lib.decode_hyb_matrix(
                dn_pay[off_dn:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                dn_al[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                exp_lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                72, 2, r_dn, wdn_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            lib.unrotate_r51_to_bf16(
                wdn_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Q_dn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sg_dn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                2304, 9, 128, 0,
                w2_all[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
        add_bf16_u16(lbag, f"{mp}.mlp.experts.w13_weight", w13_all)
        add_bf16_u16(lbag, f"{mp}.mlp.experts.w2_weight", w2_all)

        sh_name = f"model-{l + 2:05d}-of-{n_shards:05d}.safetensors"
        write_safetensors(out_dir / sh_name, lbag)
        for k, (_, _, raw) in lbag.items():
            weight_map[k] = sh_name
            total_bytes += len(raw)
        print(f"[{l + 2}/25] Layer {l:02d} done in {time.time() - tl:.2f}s", flush=True)

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    rd.close()
    print(f"Target unpacked to {out_dir} ({total_bytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s")


def unpack_draft(src_dir: pathlib.Path, out_dir: pathlib.Path, lib: ctypes.CDLL):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rd = FermionReader(src_dir / "neutrino-2-draft-mac-v4.weights", b"FEAG3M01")
    cfg = dict(rd.catalog["config"])
    cfg["architectures"] = ["Neutrino2Eagle3DraftModel"]
    cfg["model_type"] = "neutrino2_eagle3"
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    centroids = rd.read("nf4_centroids").astype(np.float32)
    bag: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}

    def add_bf16(name: str, arr_f32: np.ndarray):
        bf = f32_to_bf16(arr_f32, lib)
        bag[name] = ("BF16", bf.shape, bf.tobytes())

    def add_f32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        bag[name] = ("F32", a.shape, a.tobytes())

    def add_i32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.int32)
        bag[name] = ("I32", a.shape, a.tobytes())

    add_i32("vocab_ids", rd.read("vocab_ids"))
    add_i32("tok_to_sub", rd.read("tok_to_sub"))
    for i in range(4):
        add_bf16(f"tap_norm.{i}.weight", rd.read(f"tap_norm.{i}"))
    # fuse_ch_weight [4, 4, 2304] -> split into 4 slots [4, 2304] BF16 for clean per-slot ops
    fcw = rd.read("fuse_ch_weight")
    add_bf16("fuse_ch_weight", fcw)
    add_bf16("step_bias", rd.read("step_bias"))
    add_bf16("gate_tgt", rd.read("gate_tgt"))
    add_bf16("gate_rec", rd.read("gate_rec"))
    add_bf16("input_dflare_norm.weight", rd.read("input_dflare_norm"))
    add_bf16("rec_norm.weight", rd.read("rec_norm"))
    add_bf16("norm.weight", rd.read("norm.weight"))
    # Confidence head (kept for optional use)
    add_f32("conf.w0", rd.read("conf.w0"))
    add_f32("conf.b0", rd.read("conf.b0"))
    add_f32("conf.w2", rd.read("conf.w2"))
    add_f32("conf.b2", rd.read("conf.b2"))

    proj_shapes = {
        "attn.q_proj": (3072, 2304),
        "attn.k_proj": (1024, 2304),
        "attn.v_proj": (1024, 2304),
        "attn.k_proj_ctx": (1024, 2304),
        "attn.v_proj_ctx": (1024, 2304),
        "attn.o_proj": (2304, 3072),
        "mlp.gate_proj": (9216, 2304),
        "mlp.up_proj": (9216, 2304),
        "mlp.down_proj": (2304, 9216),
    }
    for l in range(3):
        ep = f"E{l}"
        dp = f"layers.{l}"
        add_bf16(f"{dp}.dflare_norm.weight", rd.read(f"{ep}.dflare_norm"))
        add_bf16(f"{dp}.in_norm.weight", rd.read(f"{ep}.in_norm"))
        add_bf16(f"{dp}.post_norm.weight", rd.read(f"{ep}.post_norm"))
        add_bf16(f"{dp}.q_norm.weight", rd.read(f"{ep}.q_norm"))
        add_bf16(f"{dp}.k_norm.weight", rd.read(f"{ep}.k_norm"))
        add_bf16(f"{dp}.k_norm_ctx.weight", rd.read(f"{ep}.k_norm_ctx"))
        for pname, (M, K) in proj_shapes.items():
            w = decode_nf4_g128(rd.read(f"{ep}.{pname}.pay"), rd.read(f"{ep}.{pname}.sc"), M, K, centroids)
            add_bf16(f"{dp}.{pname}.weight", w)

    write_safetensors(out_dir / "model.safetensors", bag)
    rd.close()
    print(f"Draft unpacked to {out_dir} ({(out_dir / 'model.safetensors').stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-src", type=pathlib.Path, required=True)
    ap.add_argument("--draft-src", type=pathlib.Path, required=True)
    ap.add_argument("--target-out", type=pathlib.Path)
    ap.add_argument("--draft-out", type=pathlib.Path)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--inkling-rad", type=pathlib.Path, default=None)
    args = ap.parse_args()

    lib = build_c_helper()
    if args.verify:
        verify_against_inkling_rad(args.target_src / "neutrino-2-mac.weights", args.inkling_rad, lib)
    if args.draft_out:
        unpack_draft(args.draft_src, args.draft_out, lib)
    if args.target_out:
        unpack_target(args.target_src, args.target_out, lib)


if __name__ == "__main__":
    main()
