#!/usr/bin/env python3
"""CPU checks for the cloud-win candidates. No torch, no GPU.

What this proves:
  * K2 grid-stride (the schedule c2 actually launches) covers every task once,
    and c2=1 at T=333 removes the idle CTAs that c2=3 leaves.
  * The blocked-order schedule (idea B) assigns the same 0-or-1 task counts
    as grid-stride when G > T, so it cannot help bs1 K2.
  * The qkv m=256 sk tile is one wave of 128 CTAs, split divides nkb, and
    every K-block of every tile is owned by exactly one CTA.
  * A toy integer GEMM reduced in MODE-0 split order matches the full dot.
  * The patched literals in the candidate files are the ones this math uses.

Run: python3 dev/research/check_cloud_wins.py
"""
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _assign(tree, name):
    """Last assignment to `name` whose value is a literal."""
    found = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            found = ast.literal_eval(node.value)
    if found is None:
        raise AssertionError(f"no literal assignment to {name}")
    return found


def _file_assign(path, name):
    tree = ast.parse(path.read_text())
    return _assign(tree, name)


def my_nt_stride(T, G, b):
    """cand_r19 default (LH bit 5 clear, BRS == 0)."""
    return (T - b + G - 1) // G if T > b else 0


def tasks_stride(T, G, b):
    n = my_nt_stride(T, G, b)
    return [b + tl * G for tl in range(n)]


def my_nt_bo(T, G, b):
    """LH bit 5 set: contiguous blocked order."""
    return T // G + (1 if b < T % G else 0)


def tasks_bo(T, G, b):
    q, rem = divmod(T, G)
    n = my_nt_bo(T, G, b)
    base = b * q + min(b, rem)
    return [base + tl for tl in range(n)]


def assert_cover(owner, T, G):
    seen = [0] * T
    counts = []
    for b in range(G):
        owned = owner(T, G, b)
        counts.append(len(owned))
        for t in owned:
            assert 0 <= t < T, (b, t, T, G)
            seen[t] += 1
    assert seen == [1] * T, (T, G, seen.count(0), seen.count(2))
    assert max(counts) - min(counts) <= 1
    return counts


def check_k2_grid():
    sms = 132
    # bucket-1 K2: c2 is CTAs/SM. T≈333 is 2.6 local experts * 128 row-block groups.
    for T in (128, 256, 333, 396, 512, 1024, 1, 7):
        for c2 in (1, 3):
            G = sms * c2
            counts = assert_cover(tasks_stride, T, G)
            idle = counts.count(0)
            if T == 333 and c2 == 3:
                assert idle == 63 and max(counts) == 1, (idle, max(counts))
            if T == 333 and c2 == 1:
                assert idle == 0 and set(counts) <= {2, 3}, counts

    # idea B at the bs1 grid: G > T, so blocked order and stride both give 0 or 1.
    counts_s = assert_cover(tasks_stride, 333, 396)
    counts_b = assert_cover(tasks_bo, 333, 396)
    assert counts_s == counts_b
    assert counts_s.count(0) == 63

    # the files actually launch c2=1 on bucket 1, and leave bucket 4 at c2=2.
    for rel in (
        "problems/moe_w4a16/cand_cloud_k2grid.py",
        "problems/decode_layer/cand_cloud_k2grid.py",
    ):
        name = "DEFAULTS" if "moe" in rel else "_ms_DEFAULTS"
        table = _file_assign(ROOT / rel, name)
        k2_c2 = table[1][3]
        assert k2_c2 == 1, (rel, table[1])
        assert table[4][3] == 2, (rel, table[4])
        # K2 variant tuple is unchanged apart from the grid: (nw, ks, rb, nt8, dss, ...)
        assert table[1][2] == (8, 4, 1, 1, 18945, 0, 3), table[1]


def sk_owners(tiles, nkb, split):
    """Non-stream sk: G = tiles * split, CTA p owns [p*T/G, (p+1)*T/G)."""
    T = tiles * nkb
    G = tiles * split
    seen = [0] * T
    for pid in range(G):
        u = pid * T // G
        u_end = (pid + 1) * T // G
        if u == u_end:
            continue
        assert u // nkb == (u_end - 1) // nkb, (pid, u, u_end, nkb)
        for t in range(u, u_end):
            seen[t] += 1
    assert seen == [1] * T
    return G


def check_sk():
    # qkv m=256: N=2304 K=8192, BN=144 BM=32 BK=128 split=1.
    bn, bm, bk, split = 144, 32, 128, 1
    n, m, k = 2304, 256, 8192
    assert n % bn == 0 and k % bk == 0 and m % bm == 0
    nkb = k // bk
    tiles = (n // bn) * (m // bm)
    assert tiles == 128 and nkb == 64 and split == 1
    G = sk_owners(tiles, nkb, split)
    assert G == 128
    # the old draft (72 tiles * split 2 = 144) leaves a 12-CTA second wave.
    # 132 * ceil(G/132) / G is the occupancy penalty vs a full 132.
    def ratio(g, sms=132):
        return sms * ((g + sms - 1) // sms) / g
    assert abs(ratio(96) - 1.375) < 1e-9
    assert abs(ratio(128) - 132 / 128) < 1e-9
    assert ratio(144) > ratio(96)  # 144 is a worse tail than the cuBLAS 96

    # shipped qkv32 row still divides, and the new row is the only m=256 entry.
    table = _file_assign(ROOT / "dev/r12/cand_cloud_sk256.py", "SK_TABLE")
    assert table[("qkv_gate", 32)] == ("sk", (64, 32, 256, 3, 4, 4, 1, 0, 0))
    cfg = table[("qkv_gate", 256)]
    assert cfg == ("sk", (144, 32, 128, 1, 8, 3, 1, 0, 0)), cfg
    assert ("o", 256) not in table and ("unpooler", 256) not in table
    mode, stream = cfg[1][7], cfg[1][8]
    assert mode == 0 and stream == 0

    # toy y = x @ W.T, MODE 0 sums partial K-slices in split order.
    # n=8, k=8, m=4, bn=4, bm=2, bk=2, split=2. Integers, so the sum is exact.
    tn, tk, tm = 8, 8, 4
    tbn, tbm, tbk, ts = 4, 2, 2, 2
    tnkb = tk // tbk
    ttiles = (tn // tbn) * ((tm + tbm - 1) // tbm)
    sk_owners(ttiles, tnkb, ts)
    x = [[(i * 3 + j) % 7 for j in range(tk)] for i in range(tm)]
    w = [[(i * 5 + j) % 11 for j in range(tk)] for i in range(tn)]
    full = [[sum(x[i][j] * w[n_][j] for j in range(tk)) for n_ in range(tn)] for i in range(tm)]
    acc = [[[0 for _ in range(tn)] for _ in range(tm)] for _ in range(ts)]
    T = ttiles * tnkb
    G = ttiles * ts
    for pid in range(G):
        u0 = pid * T // G
        u1 = (pid + 1) * T // G
        tile = u0 // tnkb
        pid_m = tile // (tn // tbn)
        pid_n = tile - pid_m * (tn // tbn)
        slot = pid - tile * ts
        for u in range(u0, u1):
            kb = u - tile * tnkb
            k0 = kb * tbk
            for mi in range(tbm):
                i = pid_m * tbm + mi
                if i >= tm:
                    continue
                for ni in range(tbn):
                    n_ = pid_n * tbn + ni
                    acc[slot][i][n_] += sum(x[i][k0 + t] * w[n_][k0 + t] for t in range(tbk))
    got = [[sum(acc[s][i][n_] for s in range(ts)) for n_ in range(tn)] for i in range(tm)]
    assert got == full


def check_pl2_and_splits():
    table = _file_assign(ROOT / "problems/moe_w4a16/cand_cloud_pl2.py", "DEFAULTS")
    # bucket 1: c2 stays 3, and the knob tail ends with pf2=1 (5th extra field: x1,x2,pf1,pf2).
    assert table[1][3] == 3, table[1]
    assert table[1][5:] == (0, 0, 0, 1), table[1]
    assert table[4][5:] == (0, 0, 0, 1), table[4]
    assert table[8][5:] == ()  # buckets >= 8 keep the board knobs (all zeros via _knobs pad)
    # K2 dss 18945: DSSB = dss % 64 == 1, so CPA is off and the PL2 branch can compile.
    assert 18945 % 64 == 1
    # 18945 bit 5 is clear, so this K2 is grid-stride, not blocked order.
    assert (18945 & 32) == 0

    # attention: the r3 update is the last write of the sliding verify B1 key.
    src = (ROOT / "problems/attention_decode/cand_cloud_v1split.py").read_text()
    tree = ast.parse(src)
    key = (True, 1, 8, 16, 2, 1)
    last = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "update"):
            continue
        if not node.args:
            continue
        try:
            val = ast.literal_eval(node.args[0])
        except Exception:
            continue
        if isinstance(val, dict) and key in val:
            last = val[key]
    assert last == ("wv", (17, 3)), last


def main():
    check_k2_grid()
    check_sk()
    check_pl2_and_splits()
    print("check_cloud_wins: ok")


if __name__ == "__main__":
    main()
