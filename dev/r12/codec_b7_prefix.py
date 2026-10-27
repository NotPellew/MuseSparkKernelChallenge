"""Length-limited prefix code for the lzk 4-bit code plane.

Global canonical code, max length 8, 16 symbols. Symbol 0 keeps a codeword:
exceptions are stored as symbol 0 and the existing lzk records still patch them.
Low bytes are not touched.

Per (16-row, 64-wide) block, each of the 32 lanes has its own bitstream of 32
symbols, in the order lzk's dec8 consumes them (i = 0..3, element 0..7).
Streams are byte-aligned and concatenated. `block_off` (4 bytes) is the block's
start. `lane_bytes` (uint8, 32 per block) is each lane's stream length; a warp
prefix-sum turns that into the lane pointer. A decoder peeks 8 bits, LSB first,
through a 256-entry table (symbol in bits 0..7, length in bits 8..15) and
advances the cursor by that length.

Bits per symbol are sum(count * length) / n, with no padding. The offset tables
are extra and are reported separately.
"""
import torch


def assign_lengths(freq, limit=8):
    """Optimal monotone lengths. Every symbol gets a codeword.

    A symbol with count 0 is still given a code. Its cost is (limit - length),
    so it takes a long code and does not steal a short one from a real symbol.
    """
    freq = [int(f) for f in freq]
    n = len(freq)
    order = sorted(range(n), key=lambda i: (-freq[i], i))
    weight = [freq[i] for i in order]

    from functools import lru_cache

    @lru_cache(None)
    def dp(i, prev, cap):
        if i == n:
            return (0, ())
        best = None
        left_after = n - i - 1
        for length in range(prev, limit + 1):
            units = 1 << (limit - length)
            if cap - units < left_after:
                continue
            tail_cost, tail = dp(i + 1, length, cap - units)
            cost = tail_cost + weight[i] * length
            if weight[i] == 0:
                cost += limit - length
            if best is None or cost < best[0]:
                best = (cost, (length,) + tail)
        if best is None:
            raise RuntimeError(f"no code at i={i} cap={cap}")
        return best

    _cost, chosen = dp(0, 1, 1 << limit)
    out = [0] * n
    for sym, length in zip(order, chosen):
        out[sym] = length
    return out


def _bitreverse(code, length):
    rev = 0
    for i in range(length):
        if (code >> (length - 1 - i)) & 1:
            rev |= 1 << i
    return rev


def canonical_lsb(lengths):
    """Deflate canonical codes, then bit-reversed so the first bit is the LSB."""
    bl = [0] * (max(lengths) + 1)
    for length in lengths:
        bl[length] += 1
    code = 0
    nxt = [0] * len(bl)
    for length in range(1, len(bl)):
        code = (code + bl[length - 1]) << 1
        nxt[length] = code
    msb = [0] * len(lengths)
    for sym, length in sorted(enumerate(lengths), key=lambda sl: (sl[1], sl[0])):
        msb[sym] = nxt[length]
        nxt[length] += 1
    return [_bitreverse(msb[s], lengths[s]) for s in range(len(lengths))]


def decode_table(codes, lengths):
    """256 peeks. Value is symbol | (length << 8). Low `length` bits are the code."""
    table = [0] * 256
    for sym, (code, length) in enumerate(zip(codes, lengths)):
        if not 1 <= length <= 8:
            raise RuntimeError(f"bad length {length}")
        span = 1 << (8 - length)
        for extra in range(span):
            peek = code | (extra << length)
            if table[peek]:
                raise RuntimeError(f"prefix clash at peek {peek}")
            table[peek] = sym | (length << 8)
    return table


def build_book(freq):
    lengths = assign_lengths(freq, 8)
    codes = canonical_lsb(lengths)
    table = decode_table(codes, lengths)
    kraft = sum(2 ** (-length) for length in lengths)
    if kraft > 1 + 1e-12:
        raise RuntimeError(f"kraft {kraft}")
    return {
        "lengths": lengths,
        "codes": codes,
        "table": table,
        "kraft": kraft,
    }


def _frag(t):
    """[N, K] -> [N/16, K/64, 4, 32, 8], same permutation as lzk."""
    n, k = t.shape
    v = t.contiguous().view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def symbols_of(w):
    """BF16 [N, K] -> dict(sym [rb,c,lane,32], q, nexc) or None.

    Same window and same symbol as lzk: (sign << 3) | (hi7 - q), else 0.
    """
    if w.dtype != torch.bfloat16:
        return None
    n, k = w.shape
    if n % 16 or k % 64 or k > 65535:
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if bool(((bits >> 7) & 0xFF).eq(255).any()):
        return None
    hi7 = (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.reshape(-1), minlength=128)
    cs = torch.cat([torch.zeros(1, dtype=torch.int64, device=hist.device), hist.cumsum(0)])
    win = cs[8:128] - cs[:120]
    q = int(win.argmax())
    if not (-100 <= 2 * q - 127 <= 0):
        return None
    inw = (hi7 >= q) & (hi7 < q + 8)
    nexc = int((~inw).sum())
    if nexc > 1e-3 * n * k:
        return None
    code = torch.where(inw, (hi7 - q) | (((bits >> 15) & 1) << 3), torch.zeros_like(hi7))
    fc = _frag(code.to(torch.uint8))
    sym = fc.permute(0, 1, 3, 2, 4).contiguous().view(n // 16, k // 64, 32, 32)
    return {"sym": sym, "q": q, "nexc": nexc, "n": n, "k": k}


def _pack_lanes(sym, codes, lengths):
    """sym [B, 32] -> byte buffer [B, 40] and bit counts [B]."""
    device = sym.device
    c = codes.to(device)[sym.long()]
    ln = lengths.to(device)[sym.long()]
    pos = torch.cumsum(ln, 1) - ln
    nbits = pos[:, -1] + ln[:, -1]
    buf = torch.zeros(sym.shape[0], 40, dtype=torch.int32, device=device)
    rows = torch.arange(sym.shape[0], device=device)
    flat = buf.view(-1)
    for j in range(32):
        p = pos[:, j]
        v = c[:, j].to(torch.int32)
        bo = (p & 7).to(torch.int32)
        bi = (p >> 3).to(torch.int64)
        low = (v << bo) & 0xFF
        high = torch.where(bo > 0, v >> (8 - bo), torch.zeros_like(v)) & 0xFF
        flat.scatter_add_(0, rows * 40 + bi, low)
        flat.scatter_add_(0, rows * 40 + bi + 1, high)
    return buf, nbits


def pack_symbols(sym, book):
    """sym [..., 32 lanes, 32 symbols] -> blob. Leading dims are one block each."""
    if sym.shape[-2:] != (32, 32):
        raise RuntimeError(f"sym shape {tuple(sym.shape)}")
    lead = tuple(sym.shape[:-2])
    nblocks = 1
    for d in lead:
        nblocks *= d
    sym = sym.reshape(nblocks, 32, 32)
    codes = torch.tensor(book["codes"], dtype=torch.int64)
    lengths = torch.tensor(book["lengths"], dtype=torch.int64)
    buf, nbits = _pack_lanes(sym.reshape(-1, 32), codes, lengths)
    nbytes = ((nbits + 7) >> 3).to(torch.int64).view(nblocks, 32)
    lane_off = torch.cumsum(nbytes, 1) - nbytes
    block_bytes = lane_off[:, -1] + nbytes[:, -1]
    block_off = (torch.cumsum(block_bytes, 0) - block_bytes).to(torch.int64)
    total = int(block_off[-1] + block_bytes[-1]) if nblocks else 0
    flat = torch.zeros(total + 8, dtype=torch.uint8, device=sym.device)
    off = (block_off[:, None] + lane_off).reshape(-1)
    nb = nbytes.reshape(-1)
    src = buf.to(torch.uint8)
    width = int(nb.max()) if nblocks else 0
    for t in range(width):
        m = nb > t
        flat[off[m] + t] = src[m, t]
    nsym_bits = int(nbits.sum())
    if int(nbytes.max()) > 255:
        raise RuntimeError("lane stream does not fit in uint8")
    return {
        "flat": flat,
        "block_off": block_off,
        "lane_bytes": nbytes.to(torch.uint8),
        "table": torch.tensor(book["table"], dtype=torch.int32, device=sym.device),
        "lengths": lengths.to(dtype=torch.int32),
        "codes": codes.to(dtype=torch.int32),
        "nsym_bits": nsym_bits,
        "nblocks": nblocks,
        "lead": lead,
        "nbytes": int(block_bytes.sum()),
        "max_lane": int(nbytes.max()) if nblocks else 0,
    }


def _lane_off(lane_bytes):
    nb = lane_bytes.to(torch.int64)
    return torch.cumsum(nb, -1) - nb


def decode_symbols(blob):
    """Reference decoder: 4-byte window, 8-bit peek, cursor += length."""
    flat = blob["flat"].to(torch.int32)
    lane_off = _lane_off(blob["lane_bytes"])
    nblocks, nlanes = lane_off.shape
    base = (blob["block_off"].to(lane_off.device)[:, None] + lane_off).reshape(-1)
    table = blob["table"].to(flat.device)
    bcount = base.numel()
    bit = torch.zeros(bcount, dtype=torch.int32, device=flat.device)
    out = torch.empty(bcount, 32, dtype=torch.int64, device=flat.device)
    for s in range(32):
        byte = base + (bit >> 3).to(torch.int64)
        word = flat[byte] | (flat[byte + 1] << 8) | (flat[byte + 2] << 16) | (flat[byte + 3] << 24)
        peek = (word >> (bit & 7)) & 0xFF
        ent = table[peek.to(torch.int64)]
        out[:, s] = ent & 0xFF
        bit = bit + (ent >> 8).to(torch.int32)
        if bool((ent >> 8).eq(0).any()):
            raise RuntimeError("peek hit an empty table slot")
    return out.view(*blob.get("lead", (nblocks,)), nlanes, 32)


def encode_prefix(w):
    """BF16 matrix -> prefix blob, or None if lzk would refuse the matrix."""
    got = symbols_of(w)
    if got is None:
        return None
    sym = got["sym"]
    freq = torch.bincount(sym.reshape(-1).to(torch.int64), minlength=16)
    book = build_book(freq.tolist())
    blob = pack_symbols(sym, book)
    blob.update(q=got["q"], nexc=got["nexc"], n=got["n"], k=got["k"], freq=freq)
    return blob


def _brute(freq, limit):
    import itertools
    n = len(freq)
    best = None
    cap = 1 << limit
    for lens in itertools.product(range(1, limit + 1), repeat=n):
        if sum(1 << (limit - length) for length in lens) > cap:
            continue
        cost = sum(f * length for f, length in zip(freq, lens))
        if best is None or cost < best[0]:
            best = (cost, lens)
    return best


def _self_test():
    import math

    # Lengths match an exhaustive search on small alphabets.
    for n, limit, seed in ((4, 3, 1), (5, 4, 2), (5, 4, 3), (4, 4, 9)):
        g = torch.Generator().manual_seed(seed)
        freq = torch.randint(1, 40, (n,), generator=g).tolist()
        got = assign_lengths(freq, limit)
        cost = sum(f * length for f, length in zip(freq, got))
        bcost, _bl = _brute(freq, limit)
        if cost != bcost:
            raise SystemExit(f"lengths n={n} cost {cost} != brute {bcost} freq={freq} got={got}")
    # Lengths 1,2,2 -> LSB-first codes 0, 1, 3. Symbols 0,1,2 then zeros pack as 0x1A.
    if canonical_lsb([1, 2, 2]) != [0, 1, 3]:
        raise SystemExit(f"canonical {canonical_lsb([1, 2, 2])}")
    lane = torch.zeros(1, 32, dtype=torch.uint8)
    lane[0, 1] = 1
    lane[0, 2] = 2
    buf, _nbits = _pack_lanes(lane, torch.tensor([0, 1, 3]), torch.tensor([1, 2, 2]))
    if int(buf[0, 0]) != 0x1A:
        raise SystemExit(f"hand byte {int(buf[0, 0])} != 0x1A")

    # Adversarial block: every symbol, including 0, and a lane of only symbol 0.
    sym = torch.zeros(1, 32, 32, dtype=torch.uint8)
    sym[0, 0, :] = torch.arange(32, dtype=torch.uint8) % 16
    sym[0, 1, :] = 0
    freq = torch.bincount(sym.reshape(-1).long(), minlength=16)
    book = build_book(freq.tolist())
    if any(v == 0 for v in book["lengths"]):
        raise SystemExit(f"missing codeword {book['lengths']}")
    blob = pack_symbols(sym, book)
    back = decode_symbols(blob)
    if not torch.equal(back, sym.long()):
        raise SystemExit("adversarial mismatch")

    g = torch.Generator().manual_seed(5151)
    # Slice large enough that the window matches the pooler study (q around 54).
    w = (torch.randn(256, 8192, generator=g) / math.sqrt(8192)).to(torch.bfloat16)
    blob = encode_prefix(w)
    if blob is None:
        raise SystemExit("gauss encode returned None")
    sym = symbols_of(w)["sym"]
    back = decode_symbols(blob)
    if not torch.equal(back, sym.long()):
        bad = int((back != sym.long()).sum())
        raise SystemExit(f"gauss mismatch {bad}")
    nsym = sym.numel()
    bits = blob["nsym_bits"] / nsym
    raw = nsym * 4 / 8
    off = blob["lane_bytes"].numel() + blob["block_off"].numel() * 4
    print(f"B7-PF gauss256 q={blob['q']} exc={blob['nexc']} bits={bits:.4f} "
          f"codeB={blob['nbytes']} rawB={int(raw)} offB={off} maxlane={blob['max_lane']} "
          f"kraft={build_book(blob['freq'].tolist())['kraft']:.6f}",
          flush=True)

    # Full pooler histogram only: this is the rate the study priced, with no padding.
    g = torch.Generator().manual_seed(5151)
    full = (torch.randn(4096, 8192, generator=g) / math.sqrt(8192)).to(torch.bfloat16)
    got = symbols_of(full)
    if got is None:
        raise SystemExit("full pooler refused")
    freq = torch.bincount(got["sym"].reshape(-1).long(), minlength=16)
    book = build_book(freq.tolist())
    nsym = int(freq.sum())
    nbits = sum(int(c) * length for c, length in zip(freq.tolist(), book["lengths"]))
    bits = nbits / nsym
    # One uint32 block offset + 32 uint16 lane offsets.
    nblocks = (4096 // 16) * (8192 // 64)
    # 4 B block offset + 1 B stream length per lane. The kernel prefix-sums the 32 lengths.
    off = nblocks * (4 + 32)
    total_bits = nbits + off * 8
    ln = torch.tensor(book["lengths"], dtype=torch.int16)[got["sym"].long()]
    lane_b = ((ln.sum(-1) + 7) >> 3)
    print(f"B7-PF pooler q={got['q']} exc={got['nexc']} bits={bits:.4f} "
          f"with_off={total_bits / nsym:.4f} maxlane={int(lane_b.max())} "
          f"meanlane={float(lane_b.float().mean()):.2f} lengths={book['lengths']} "
          f"top={int(freq.max())}", flush=True)
    if not 2.50 <= bits <= 3.00:
        raise SystemExit(f"pooler rate {bits} outside 2.50..3.00")

    # Same symbols as the production lzk packer.
    import cand_r12_a as base
    enc, why = base._lzk_encode(w, planes_only=True)
    if why:
        raise SystemExit(f"lzk encode {why}")
    if enc["q"] != blob["q"]:
        raise SystemExit(f"q {enc['q']} != {blob['q']}")
    nrb, nch = 256 // 16, 8192 // 64
    plane = enc["wz"].view(torch.uint8).view(nrb, nch, 3, 32, 16)[:, :, 2]
    s = sym.view(nrb, nch, 32, 4, 8)
    # [lane, i, byte] is already the lzk code-plane order. Do not swap lane and i.
    cpl = (s[..., :4].to(torch.int32) | (s[..., 4:].to(torch.int32) << 4))
    cpl = cpl.reshape(nrb, nch, 32, 16).to(torch.uint8)
    if not torch.equal(cpl, plane):
        raise SystemExit("symbol order differs from lzk code plane")
    print("B7-PF lzk-plane-match", flush=True)
    print("B7-PF GREEN", flush=True)


if __name__ == "__main__":
    _self_test()
