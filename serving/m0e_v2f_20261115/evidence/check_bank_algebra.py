"""Check the closed-form bank index algebra of DECISION_fable.md 3.4 against the v2e patch's own packer (CPU only).

Usage (pinned, from any directory other than this one):
  taskset -c 6,7,14,15 nice -n 19 ionice -c 3 .venv-judge/bin/python -I \
      serving/m0e_v2f_20261115/evidence/check_bank_algebra.py serving/m0e_v2e_20261114/patch.diff
It extracts packing.py from the patch into a fresh temporary directory, packs random codes and scale bytes with
the patch's _wgs_copy (down and gate/up, both SC6 states), and decodes the bank bytes with the closed form:
  bank row   = 256 ub + 64 q + 16 warp + 8 h + g            (native row = rows[bank row])
  word index = ((grp * 4 + warp) * 32 + (4 g + t)) * 4 + j   (within the block (ub, st, q); 2,048 int32 words)
  code bits  = _CODE_BIT[h + 2 q'][e][b]                     (eight codes per word: h, q', e in {0, 1})
  column     = 256 st + 64 t + 16 j + 4 grp + 2 q' + e
  scale byte = (((warp * 8 + g) * 4 + t) * 4 + j) * 2 + h    (after the 8,192 code bytes; block 16 st + 4 t + j)
Exit 0 and "ALGEBRA PASS" only if codes and scales equal the packed input in all four cases.
"""
import pathlib
import sys
import tempfile

import torch


def _extract_packing(patch_path: str) -> str:
    lines = pathlib.Path(patch_path).read_text(encoding="utf-8").split("\n")
    start = next(i for i, line in enumerate(lines)
                 if line.startswith("+++ b/python/sglang/srt/layers/moe/muse_spark_wgs/packing.py"))
    body = []
    for line in lines[start + 2:]:
        if line.startswith("diff --git "):
            break
        if not (line.startswith("+") or line == ""):
            raise SystemExit(f"unexpected patch line: {line[:60]!r}")
        body.append(line[1:] if line.startswith("+") else line)
    out = tempfile.mkdtemp(prefix="bank_algebra_")
    pathlib.Path(out, "packing_v2e.py").write_text("\n".join(body), encoding="utf-8")
    return out


sys.path.insert(0, _extract_packing(sys.argv[1]))
import packing_v2e as pk  # the v2e patch's packing.py, extracted unchanged

torch.manual_seed(7)
torch.set_num_threads(4)
BIT = pk._CODE_BIT


def closed_form_decode(part, rows, sc6):
    """bank bytes of one expert -> (nibbles [R, K], scale bytes [R, K/16]) by the closed form."""
    R = rows.numel()
    nub = R // 256
    per = pk._UNIT_CODE_BYTES + (pk._UNIT_SCALE_BYTES_SC6 if sc6 else pk._UNIT_SCALE_BYTES)
    unit = part.view(nub, 16, 4, per)
    words = unit[..., : pk._UNIT_CODE_BYTES].contiguous().view(torch.int32)
    # [ub, st, q, grp, warp, g, t, j]: word index = ((grp*4 + warp)*32 + (4*g + t))*4 + j
    words = words.view(nub, 16, 4, 4, 4, 8, 4, 4).to(torch.int64)
    K = 4096
    out = torch.full((R, K), 255, dtype=torch.uint8)
    ub, st, q, grp, warp, g, t, j = torch.meshgrid(
        torch.arange(nub), torch.arange(16), torch.arange(4), torch.arange(4), torch.arange(4),
        torch.arange(8), torch.arange(4), torch.arange(4), indexing="ij")
    for h in range(2):
        for qq in range(2):
            for e in range(2):
                bits = BIT[h + 2 * qq][e]
                code = sum(((words >> bits[b]) & 1) << b for b in range(4)).to(torch.uint8)
                bank_row = 256 * ub + 64 * q + 16 * warp + 8 * h + g
                col = 256 * st + 64 * t + 16 * j + 4 * grp + 2 * qq + e
                out[rows[bank_row.reshape(-1)], col.reshape(-1)] = code.reshape(-1)
    sc = unit[..., pk._UNIT_CODE_BYTES:]
    if sc6:
        sc = pk._unpack_sc6(sc)
    # scale byte offset = (((warp*8 + g)*4 + t)*4 + j)*2 + h
    sc = sc.reshape(nub, 16, 4, 4, 8, 4, 4, 2)  # ub, st, q, warp, g, t, j, h
    so = torch.full((R, K // 16), 0, dtype=torch.uint8)
    ub, st, q, warp, g, t, j, h = torch.meshgrid(
        torch.arange(nub), torch.arange(16), torch.arange(4), torch.arange(4), torch.arange(8),
        torch.arange(4), torch.arange(4), torch.arange(2), indexing="ij")
    bank_row = 256 * ub + 64 * q + 16 * warp + 8 * h + g
    blk = 16 * st + 4 * t + j
    so[rows[bank_row.reshape(-1)], blk.reshape(-1)] = sc.reshape(-1)
    return out, so


def run(name, R, rows, sc6):
    codes = torch.randint(0, 256, (R, 2048), dtype=torch.uint8)
    lo, hi = (0x40, 0x80) if sc6 else (0x00, 0x100)
    sf = torch.randint(lo, hi, (R, 256), dtype=torch.uint8)
    part = pk._wgs_copy(codes, sf, rows, sc6)
    nib, so = closed_form_decode(part, rows, sc6)
    want = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, 4096)
    ok_c = bool(torch.equal(nib, want))
    ok_s = bool(torch.equal(so, sf))
    # the packer's own inverse, as a cross-check of the harness
    inv_c, inv_s = pk._unpack_expert(part, rows, sc6)
    ok_i = bool(torch.equal(inv_c, codes)) and bool(torch.equal(inv_s, sf))
    print(f"{name} sc6={int(sc6)}: codes {'EQUAL' if ok_c else 'DIFFER'}, scales {'EQUAL' if ok_s else 'DIFFER'}, "
          f"packer inverse {'EQUAL' if ok_i else 'DIFFER'}, bank bytes {part.numel()}")
    return ok_c and ok_s and ok_i


# the K shuffle as a bit-field statement: p = [lg(2) j(2) q'(1) t(2) e(1)] -> column = [t(2) j(2) lg(2) q'(1) e(1)]
cols = pk._stage_columns()
p = torch.arange(256)
lg, jj, qq, tt, ee = (p >> 6) & 3, (p >> 4) & 3, (p >> 3) & 1, (p >> 1) & 3, p & 1
shuffle_ok = bool(torch.equal(cols, 64 * tt + 16 * jj + 4 * lg + 2 * qq + ee))
print("stage-column bit shuffle:", "EQUAL" if shuffle_ok else "DIFFER")
ok = shuffle_ok
ok &= run("down    R=4096", 4096, torch.arange(4096), False)
ok &= run("down    R=4096", 4096, torch.arange(4096), True)
ga = pk._gate_up_rows(torch.device("cpu"))
ok &= run("gate/up R=8192", 8192, ga, False)
ok &= run("gate/up R=8192", 8192, ga, True)
# the inverse-side row order is the same map as the packer's row list
print("_gate_up_order == _gate_up_rows:", bool(torch.equal(pk._gate_up_order(torch.device("cpu")), ga)))
ok &= bool(torch.equal(pk._gate_up_order(torch.device("cpu")), ga))
print("ALGEBRA", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
