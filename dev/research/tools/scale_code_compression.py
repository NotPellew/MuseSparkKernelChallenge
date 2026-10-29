"""CPU-only study: how compressible are the MoE NVFP4 block scales and E2M1 codes, and what
do GPU-friendly fixed-rate / tile-fixed lossless formats buy?  (Grok Bot, 2026-10-29)

Run from the repo root:
    .venv/bin/python dev/research/tools/scale_code_compression.py [--experts 256] [--code-experts 32]

* Weights: problems/moe_w4a16/nvfp4.py, same formulas and seed (5252) as reference.generate_weights,
  but on a CPU torch.Generator. The judge generates on CUDA, so the exact bytes differ; the
  distribution is identical (scales i.i.d. log2 ~ N(7, 0.4) clamped to [8, 448], codes uniform).
* Sample A = nvfp4.random_weights(leading=(N,)) for the first N experts (codes + scales, exact
  function); scales of all 256 experts come from the same formula, one expert at a time (RAM).
* Every format is encoded, bit-packed, decoded and compared byte-for-byte (round trip).
No GPU, no box, no network.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "problems/moe_w4a16")
import nvfp4  # noqa: E402

D = 4096
TILE_R, TILE_C = 16, 16          # kernel tile: 16 rows x 16 scales (one row block, one k256 super-step) = 256 B


# ---------------------------------------------------------------- entropy helpers
def H(counts: np.ndarray) -> float:
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def huffman_avg_len(counts: np.ndarray) -> float:
    c = [int(x) for x in counts if x > 0]
    if len(c) == 1:
        return 1.0
    heap = [(x, i, (i,)) for i, x in enumerate(c)]
    heapq.heapify(heap)
    depth = [0] * len(c)
    k = len(c)
    while len(heap) > 1:
        a, _, sa = heapq.heappop(heap)
        b, _, sb = heapq.heappop(heap)
        for s in sa + sb:
            depth[s] += 1
        heapq.heappush(heap, (a + b, k, sa + sb))
        k += 1
    tot = sum(c)
    return sum(x * d for x, d in zip(c, depth)) / tot


# ---------------------------------------------------------------- weight generation
def scales_formula(gen: torch.Generator, rows: int, k: int) -> np.ndarray:
    z = torch.randn((rows, k // nvfp4.BLOCK), generator=gen)
    sf = torch.exp2(nvfp4.SCALE_LOG2_MEAN + nvfp4.SCALE_LOG2_STD * z).clamp(8.0, nvfp4.E4M3_MAX)
    return sf.to(torch.float8_e4m3fn).view(torch.uint8).numpy()


# ---------------------------------------------------------------- bit packing
def pack_bits(vals: np.ndarray, k: int) -> np.ndarray:
    bits = np.unpackbits(vals.astype(np.uint8).reshape(-1, 1), axis=1, bitorder="little")[:, :k]
    return np.packbits(bits.reshape(-1), bitorder="little")


def unpack_bits(buf: np.ndarray, n: int, k: int) -> np.ndarray:
    bits = np.unpackbits(buf, bitorder="little")[: n * k].reshape(n, k).astype(np.uint16)
    return (bits << np.arange(k, dtype=np.uint16)).sum(1).astype(np.uint8)


def to_tiles(S: np.ndarray) -> np.ndarray:
    R, C = S.shape
    return S.reshape(R // TILE_R, TILE_R, C // TILE_C, TILE_C).transpose(0, 2, 1, 3).reshape(-1, TILE_R * TILE_C)


def from_tiles(T: np.ndarray, R: int, C: int) -> np.ndarray:
    return T.reshape(R // TILE_R, C // TILE_C, TILE_R, TILE_C).transpose(0, 2, 1, 3).reshape(R, C)


def write_ptr(payload_vals: np.ndarray, tile: int, ptr: int, k: int):
    n = math.ceil(32 / k)
    for i in range(n):
        payload_vals[tile, i] = (ptr >> (k * i)) & ((1 << k) - 1)


def read_ptr(payload_vals: np.ndarray, tile: int, k: int) -> int:
    n = math.ceil(32 / k)
    return int(sum(int(payload_vals[tile, i]) << (k * i) for i in range(n)))


# ---------------------------------------------------------------- formats
# Each encoder returns (blob dict, compressed scale bytes); each decoder rebuilds S exactly.
# Escaped tiles: raw 256 B in a side buffer; the tile's (unused) payload holds the side index,
# and a 1-bit-per-tile bitmap (or the header sentinel) says "escaped".
def enc_window(S, k, base_mode, fixed_base=None):
    R, C = S.shape
    T = to_tiles(S).astype(np.int16)
    nt = T.shape[0]
    M = 1 << k
    hdr_bytes = 0.0
    if base_mode == "fixed":
        base = np.full(nt, fixed_base, np.int16)
    elif base_mode == "matrix":
        hist = np.bincount(S.reshape(-1), minlength=256 + M)
        cov = np.convolve(hist, np.ones(M, np.int64), "full")[M - 1: M - 1 + 256]  # cov[b] = sum hist[b..b+M-1]
        b = int(np.argmax(cov))
        base = np.full(nt, b, np.int16)
        hdr_bytes = 1
    elif base_mode == "tile":
        base = T.min(1)
        hdr_bytes = nt  # 1 B/tile: base, 0xFF = escaped
    elif base_mode == "sub16":   # base byte per 16 scales (one row of the tile)
        base = T.reshape(nt, 16, 16).min(2)
        hdr_bytes = nt * 16 + math.ceil(nt / 8)
    bfull = np.repeat(base, 16, axis=1) if base_mode == "sub16" else base[:, None]
    off = T - bfull
    esc = (off < 0).any(1) | (off >= M).any(1)
    if base_mode == "tile":
        esc |= base == 0xFF
    payload = np.where(esc[:, None], 0, off).astype(np.uint8)
    side = []
    for t in np.nonzero(esc)[0]:
        write_ptr(payload, t, len(side), k)
        side.append(T[t].astype(np.uint8))
    blob = dict(k=k, nt=nt, R=R, C=C, base=base.astype(np.uint8), esc=np.packbits(esc, bitorder="little"),
                payload=pack_bits(payload.reshape(-1), k), side=np.array(side, np.uint8).reshape(-1, 256), mode=base_mode)
    nbytes = len(blob["payload"]) + hdr_bytes + (0 if base_mode in ("tile", "sub16") else math.ceil(nt / 8)) + 256 * len(side)
    return blob, nbytes, int(esc.sum())


def dec_window(blob):
    k, nt = blob["k"], blob["nt"]
    payload = unpack_bits(blob["payload"], nt * 256, k).reshape(nt, 256)
    esc = np.unpackbits(blob["esc"], bitorder="little")[:nt].astype(bool)
    b = blob["base"].astype(np.int16)
    b = np.repeat(b, 16, axis=1) if b.ndim == 2 else b[:, None]
    T = (payload.astype(np.int16) + b).astype(np.uint8)
    for t in np.nonzero(esc)[0]:
        T[t] = blob["side"][read_ptr(payload, t, k)]
    return from_tiles(T, blob["R"], blob["C"])


def enc_dict_matrix(S, k):
    """Per-matrix 2^k-entry table (most frequent values), k-bit index, escaped tiles raw."""
    R, C = S.shape
    T = to_tiles(S)
    nt = T.shape[0]
    hist = np.bincount(S.reshape(-1), minlength=256)
    table = np.sort(np.argsort(-hist, kind="stable")[: 1 << k]).astype(np.uint8)
    table = table[hist[table] > 0] if (hist > 0).sum() < (1 << k) else table
    inv = np.full(256, 255, np.int16)
    inv[table] = np.arange(len(table))
    idx = inv[T]
    esc = (idx == 255).any(1)
    payload = np.where(esc[:, None], 0, idx).astype(np.uint8)
    side = []
    for t in np.nonzero(esc)[0]:
        write_ptr(payload, t, len(side), k)
        side.append(T[t])
    blob = dict(k=k, nt=nt, R=R, C=C, table=table, esc=np.packbits(esc, bitorder="little"),
                payload=pack_bits(payload.reshape(-1), k), side=np.array(side, np.uint8).reshape(-1, 256))
    nbytes = len(blob["payload"]) + len(table) + math.ceil(nt / 8) + 256 * len(side)
    return blob, nbytes, int(esc.sum())


def dec_dict_matrix(blob):
    k, nt = blob["k"], blob["nt"]
    payload = unpack_bits(blob["payload"], nt * 256, k).reshape(nt, 256)
    esc = np.unpackbits(blob["esc"], bitorder="little")[:nt].astype(bool)
    tab = np.zeros(1 << k, np.uint8)
    tab[: len(blob["table"])] = blob["table"]
    T = tab[payload]
    for t in np.nonzero(esc)[0]:
        T[t] = blob["side"][read_ptr(payload, t, k)]
    return from_tiles(T, blob["R"], blob["C"])


def enc_dict_tile(S, k=4):
    """Per-tile 2^k-entry table stored in a 2^k-byte header, k-bit index; >2^k distinct -> escape."""
    R, C = S.shape
    T = to_tiles(S)
    nt = T.shape[0]
    M = 1 << k
    srt = np.sort(T, 1)
    ndist = 1 + (np.diff(srt.astype(np.int16), axis=1) != 0).sum(1)
    esc = ndist > M
    tabs = np.zeros((nt, M), np.uint8)
    payload = np.zeros((nt, 256), np.uint8)
    side = []
    for t in range(nt):
        if esc[t]:
            continue
        u = np.unique(T[t])
        tabs[t, : len(u)] = u
        tabs[t, len(u):] = u[-1]
        payload[t] = np.searchsorted(u, T[t])
    for t in np.nonzero(esc)[0]:
        write_ptr(payload, t, len(side), k)
        side.append(T[t])
    blob = dict(k=k, nt=nt, R=R, C=C, tabs=tabs, esc=np.packbits(esc, bitorder="little"),
                payload=pack_bits(payload.reshape(-1), k), side=np.array(side, np.uint8).reshape(-1, 256))
    nbytes = len(blob["payload"]) + nt * M + math.ceil(nt / 8) + 256 * len(side)
    return blob, nbytes, int(esc.sum())


def dec_dict_tile(blob):
    k, nt = blob["k"], blob["nt"]
    payload = unpack_bits(blob["payload"], nt * 256, k).reshape(nt, 256)
    esc = np.unpackbits(blob["esc"], bitorder="little")[:nt].astype(bool)
    T = np.take_along_axis(blob["tabs"], payload.astype(np.int64), 1)
    for t in np.nonzero(esc)[0]:
        T[t] = blob["side"][read_ptr(payload, t, k)]
    return from_tiles(T, blob["R"], blob["C"])


FORMATS = {
    # name: (encoder, decoder)
    "W6fix64 (6b, implicit prefix 01: bytes 64..127)": (lambda S: enc_window(S, 6, "fixed", 64), dec_window),
    "W6mat (6b, per-matrix base)": (lambda S: enc_window(S, 6, "matrix"), dec_window),
    "D6mat (6b, per-matrix 64-entry table)": (lambda S: enc_dict_matrix(S, 6), dec_dict_matrix),
    "W5fix96 (5b, implicit base 96)": (lambda S: enc_window(S, 5, "fixed", 96), dec_window),
    "W5mat (5b, per-matrix base)": (lambda S: enc_window(S, 5, "matrix"), dec_window),
    "W5tile (5b, per-tile base byte)": (lambda S: enc_window(S, 5, "tile"), dec_window),
    "W4tile (4b, per-tile base byte)": (lambda S: enc_window(S, 4, "tile"), dec_window),
    "W4sub16 (4b, base byte per 16 scales)": (lambda S: enc_window(S, 4, "sub16"), dec_window),
    "D4tile (4b, per-tile 16-entry table)": (enc_dict_tile, dec_dict_tile),
}


# ---------------------------------------------------------------- scale statistics
class ScaleStats:
    def __init__(self):
        self.h0 = np.zeros(256, np.int64)
        self.pair = np.zeros(256 * 256, np.int64)        # (left neighbour in row, scale)
        self.vert = np.zeros(256 * 256, np.int64)        # (same column, row above, scale)
        self.rowmax = np.zeros(256 * 256, np.int64)      # (row max, scale)
        self.tmin = np.zeros(256, np.int64)              # tile min
        self.toff = np.zeros(256, np.int64)              # scale - tile min
        self.trange = np.zeros(256, np.int64)            # tile max - min
        self.rowH = []                                   # plug-in entropy per row (biased), and shuffled control
        self.rowH_shuf = []
        self.n = 0

    def add(self, S: np.ndarray, rng: np.random.Generator, row_sample: int = 512):
        s = S.astype(np.int64)
        self.h0 += np.bincount(s.reshape(-1), minlength=256)
        self.pair += np.bincount((s[:, :-1] * 256 + s[:, 1:]).reshape(-1), minlength=65536)
        self.vert += np.bincount((s[:-1] * 256 + s[1:]).reshape(-1), minlength=65536)
        rm = s.max(1, keepdims=True)
        self.rowmax += np.bincount((rm * 256 + s).reshape(-1), minlength=65536)
        T = to_tiles(S).astype(np.int64)
        mn = T.min(1)
        self.tmin += np.bincount(mn, minlength=256)
        self.toff += np.bincount((T - mn[:, None]).reshape(-1), minlength=256)
        self.trange += np.bincount(T.max(1) - mn, minlength=256)
        rows = rng.choice(S.shape[0], row_sample, replace=False)
        flat = S.reshape(-1)
        for r in rows:
            self.rowH.append(H(np.bincount(S[r], minlength=256)))
            self.rowH_shuf.append(H(np.bincount(flat[rng.integers(0, flat.size, S.shape[1])], minlength=256)))
        self.n += S.size

    def report(self):
        h0 = H(self.h0)
        hp = H(self.pair) - H(self.pair.reshape(256, 256).sum(1))
        hv = H(self.vert) - H(self.vert.reshape(256, 256).sum(1))
        hr = H(self.rowmax) - H(self.rowmax.reshape(256, 256).sum(1))
        nz = np.nonzero(self.h0)[0]
        srt = np.sort(self.h0)[::-1].cumsum() / self.h0.sum()
        # contiguous-window coverage
        def win(M):
            c = np.convolve(self.h0, np.ones(M, np.int64), "full")[M - 1: M - 1 + 256]
            b = int(np.argmax(c))
            return b, float(c[b] / self.h0.sum())
        tile_bits = (H(self.tmin) + 256 * H(self.toff)) / 256
        return dict(
            n=int(self.n), H0=h0, huffman=huffman_avg_len(self.h0), distinct=int(len(nz)),
            byte_min=int(nz.min()), byte_max=int(nz.max()),
            p_clamp_low_8=float(self.h0[0x50] / self.h0.sum()), p_448=float(self.h0[0x7E] / self.h0.sum()),
            top16=float(srt[15]), top32=float(srt[31]), top64=float(srt[min(63, len(srt) - 1)]),
            win16=win(16), win32=win(32), win64=win(64),
            H_given_left=hp, H_given_above=hv, H_given_rowmax=hr,
            row_plugin_H=float(np.mean(self.rowH)), row_plugin_H_shuffled_control=float(np.mean(self.rowH_shuf)),
            tile_min_H=H(self.tmin), tile_offset_H=H(self.toff), tile_two_part_bits=tile_bits,
            tile_range_p50=int(np.searchsorted(self.trange.cumsum() / self.trange.sum(), 0.5)),
            tile_range_p99=int(np.searchsorted(self.trange.cumsum() / self.trange.sum(), 0.99)),
            tile_range_max=int(np.nonzero(self.trange)[0].max()),
            p_tile_range_le15=float(self.trange[:16].sum() / self.trange.sum()),
            p_tile_range_le31=float(self.trange[:32].sum() / self.trange.sum()),
            hist={int(i): int(self.h0[i]) for i in nz},
        )


# ---------------------------------------------------------------- code statistics
def code_stats(P: np.ndarray, S: np.ndarray):
    """P [E, R, K/2] uint8 packed codes, S [E, R, K/16] uint8 scales; processed one expert at a time."""
    c = dict(nib=np.zeros(16, np.int64), byte=np.zeros(256, np.int64), js=np.zeros(256 * 16, np.int64),
             prev=np.zeros(256, np.int64), bmax=np.zeros(8, np.int64), nd=np.zeros(17, np.int64))
    n = 0
    for e in range(P.shape[0]):
        Pe = P[e]
        nib = np.stack((Pe & 0x0F, Pe >> 4), -1).reshape(Pe.shape[0], -1)          # [R, K]
        c["nib"] += np.bincount(nib.reshape(-1), minlength=16)
        c["byte"] += np.bincount(Pe.reshape(-1), minlength=256)
        blocks = nib.reshape(-1, 16)
        sc = S[e].reshape(-1).astype(np.uint16)
        c["js"] += np.bincount((np.repeat(sc, 16) * 16 + blocks.reshape(-1)), minlength=256 * 16)
        c["prev"] += np.bincount((nib[:, :-1].astype(np.uint16) * 16 + nib[:, 1:]).reshape(-1), minlength=256)
        c["bmax"] += np.bincount((blocks & 7).max(1), minlength=8)
        srt = np.sort(blocks, 1)
        c["nd"] += np.bincount(1 + (np.diff(srt, axis=1) != 0).sum(1), minlength=17)
        n += nib.size
    nb = c["bmax"].sum()
    return dict(
        n_codes=int(n), H_nibble=H(c["nib"]), H_byte_per_code=H(c["byte"]) / 2,
        H_nibble_given_scale=H(c["js"]) - H(c["js"].reshape(256, 16).sum(1)),
        H_nibble_given_prev=H(c["prev"]) - H(c["prev"].reshape(16, 16).sum(1)),
        p_zero_code=float((c["nib"][0] + c["nib"][8]) / c["nib"].sum()),
        block_max_mag_hist={int(i): float(x / nb) for i, x in enumerate(c["bmax"])},
        p_block_has_mag7=float(c["bmax"][7] / nb),
        block_distinct_hist={int(i): float(x / nb) for i, x in enumerate(c["nd"]) if x},
        p_block_distinct_le8=float(c["nd"][:9].sum() / nb),
        nibble_hist=[int(x) for x in c["nib"]],
    )


# ---------------------------------------------------------------- round-trip runner
def run_formats(S: np.ndarray, acc: dict, kind: str):
    R, C = S.shape
    raw_scale = R * C
    stream = R * C * 8 + raw_scale       # codes (C*16 values / 2) + scales
    for name, (enc, dec) in FORMATS.items():
        blob, nbytes, nesc = enc(S)
        back = dec(blob)
        ok = bool(np.array_equal(back, S))
        a = acc.setdefault(kind, {}).setdefault(name, dict(bytes=0, raw=0, stream=0, esc_tiles=0, tiles=0, ok=True, mats_with_esc=0))
        a["bytes"] += nbytes
        a["raw"] += raw_scale
        a["stream"] += stream
        a["esc_tiles"] += nesc
        a["tiles"] += blob["nt"]
        a["ok"] &= ok
        a["mats_with_esc"] += int(nesc > 0)


def summarize(acc):
    out = {}
    for kind, d in acc.items():
        out[kind] = {}
        for name, a in d.items():
            out[kind][name] = dict(
                bits_per_scale=8 * a["bytes"] / a["raw"], scale_bytes_saved_pct=100 * (1 - a["bytes"] / a["raw"]),
                stream_saved_pct=100 * (a["raw"] - a["bytes"]) / a["stream"],
                escaped_tile_frac=a["esc_tiles"] / a["tiles"], matrices_with_escape=a["mats_with_esc"],
                roundtrip_bit_exact=a["ok"])
    return out


def adversarial_sets(rng):
    R, C = 256, 256
    sets = {}
    # wide_scales generator path (log-uniform 2^-6..448)
    u = torch.rand((R, C), generator=torch.Generator().manual_seed(7))
    sets["wide_scales (log-uniform 2^-6..448)"] = torch.exp2(-6 + u * (math.log2(448) + 6)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    sets["uniform random bytes 0..255 (incl. NaN/neg/zero)"] = rng.integers(0, 256, (R, C), dtype=np.uint8)
    z = torch.randn((R, C), generator=torch.Generator().manual_seed(8))
    sets["real-like: log2 ~ N(4.7, 0.5)"] = torch.exp2(4.7 + 0.5 * z).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    base = scales_formula(torch.Generator().manual_seed(9), R, C * 16)
    spiky = base.copy(); spiky[::37, ::11] = 0x00; spiky[5, 5] = 0x7F; spiky[200, 3] = 0xFF; spiky[100, :16] = 0x01
    sets["generator + zeros/NaN/subnormal spikes"] = spiky
    sets["all zero"] = np.zeros((R, C), np.uint8)
    sets["all 0xFF"] = np.full((R, C), 0xFF, np.uint8)
    res = {}
    for nm, S in sets.items():
        acc = {}
        run_formats(S, acc, nm)
        res[nm] = summarize(acc)[nm]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--code-experts", type=int, default=32)
    ap.add_argument("--seed", type=int, default=5252)
    ap.add_argument("--out", default="dev/research/tools/scale_code_compression_result.json")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    res = dict(seed=args.seed, experts=args.experts, code_experts=args.code_experts, torch=torch.__version__,
               note="CPU torch.Generator; judge uses CUDA generator -> same distribution, different bytes")

    # sample A: exact nvfp4.random_weights, codes + scales
    g = torch.Generator().manual_seed(args.seed)
    w13, sf13, gs13 = nvfp4.random_weights(2 * D, D, generator=g, device="cpu", leading=(args.code_experts,))
    w2, sf2, gs2 = nvfp4.random_weights(D, D, generator=g, device="cpu", leading=(args.code_experts,))
    res["codes"] = {
        "w13": code_stats(w13.numpy(), sf13.view(torch.uint8).numpy()),
        "w2": code_stats(w2.numpy(), sf2.view(torch.uint8).numpy()),
    }
    print(f"[codes] done {time.time()-t0:.1f}s", flush=True)
    del w13, w2

    # scales for all experts (formula, one expert at a time) + formats round trip
    stats = {"w13": ScaleStats(), "w2": ScaleStats()}
    acc = {}
    g = torch.Generator().manual_seed(args.seed + 1)
    for e in range(args.experts):
        for kind, rows in (("w13", 2 * D), ("w2", D)):
            if e < args.code_experts:
                S = (sf13 if kind == "w13" else sf2)[e].view(torch.uint8).numpy()
            else:
                S = scales_formula(g, rows, D)
            stats[kind].add(S, rng, row_sample=64)
            run_formats(S, acc, kind)
        if e % 32 == 31:
            print(f"[scales] expert {e+1}/{args.experts} {time.time()-t0:.1f}s", flush=True)
    res["scales"] = {k: v.report() for k, v in stats.items()}
    res["formats"] = summarize(acc)

    # held-out seeds (scales only, 8 experts each)
    res["heldout"] = {}
    for sd in (1, 2, 424242):
        g2 = torch.Generator().manual_seed(sd)
        st = {"w13": ScaleStats(), "w2": ScaleStats()}
        acc2 = {}
        for e in range(8):
            for kind, rows in (("w13", 2 * D), ("w2", D)):
                S = scales_formula(g2, rows, D)
                st[kind].add(S, rng, row_sample=16)
                run_formats(S, acc2, kind)
        res["heldout"][sd] = dict(H0={k: H(v.h0) for k, v in st.items()}, formats=summarize(acc2))
    res["adversarial"] = adversarial_sets(rng)
    res["elapsed_s"] = time.time() - t0
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: res[k] for k in ("codes",)}, indent=1, default=str)[:4000])
    for kind in ("w13", "w2"):
        r = {k: v for k, v in res["scales"][kind].items() if k != "hist"}
        print(kind, json.dumps(r, default=str))
        for name, f in res["formats"][kind].items():
            print(f"  {name:55s} {f['bits_per_scale']:.3f} b/scale  stream -{f['stream_saved_pct']:.3f}%  esc tiles {f['escaped_tile_frac']:.2e}  mats_esc {f['matrices_with_escape']}  exact {f['roundtrip_bit_exact']}")
    print("adversarial:")
    for nm, d in res["adversarial"].items():
        print(" ", nm)
        for name, f in d.items():
            print(f"    {name:55s} {f['bits_per_scale']:.3f} b/scale esc {f['escaped_tile_frac']:.3f} exact {f['roundtrip_bit_exact']}")
    print(f"done {res['elapsed_s']:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
