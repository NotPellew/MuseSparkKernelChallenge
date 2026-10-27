"""LEAN compute-sanitizer driver (H200 memory budget: no mkw, only the table's fused variants, exact sizes) for the FUSED wsk entries (("F", key), one persistent launch + combine) of a frozen twin; san_wsk.py
only takes (k1, df[, k2]) items. Loads the twin, reads the table's entries from its own WS_TABLE (so nothing is typed in
by hand), builds + repacks wsk WITHOUT the prepare self-tests (WS_TABLE emptied, WS_ALWAYS_BUILD) and calls
mod._ws_fused(x, ids, topw, st, ent, 0, 32) directly for bs 1, 8, 16, 33 (+ skewed at 16 / 33), every distinct table entry
(non-"F" entries work too). mod.WSK_DEFINES = "#define WSK_SPIN 31\n" so the bounded spin does not trap under the slower sanitizer.
usage: compute-sanitizer --tool memcheck|synccheck --kernel-name regex=wsk python r20/rev/san_fused.py <twin.py>
env: SAN_BS = comma list overriding 1,8,16,33.   Last line: SAN_FUSED_SUMMARY entries=n items=n wrong=n rdy_nonzero=n"""
import os, sys
import torch
PROB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROB)
import harness_local as H
import reference

mod = H.load_module(sys.argv[1])
mod.VERBOSE = False
if os.environ.get("SAN_LOCAL") == "1":   # local card only: shrink the rings (the H200 runs the exact configs)
    mod.MKW_LOCAL_S = 4
    mod.WSK_LOCAL_S = 3
mod.KW_TABLE = {}            # lean: no mkw build / repack / big-bucket self-tests in this process (memory under memcheck)
mod.MKW_ALWAYS_BUILD = False
ents = []
for b in sorted(mod.WS_TABLE):
    if mod.WS_TABLE[b] not in ents:
        ents.append(mod.WS_TABLE[b])
assert ents, "the twin's WS_TABLE is empty: nothing to sanitize"
mod.WS_TABLE = {}
mod.WS_ALWAYS_BUILD = True
mod.WSK_VARIANTS = sorted({mod._wsk_norm(e[1]) for e in ents if e[0] == "F"})   # lean: only the table's fused variants
assert all(e[0] == "F" for e in ents), "san_lean: fused ('F', key) entries only"

mod.WSK_DEFINES = "#define WSK_SPIN 31\n"
W = H.local_weights()
st = mod.prepare(W)
assert st.get("mode") == "fused" and "ext" in mod._WSK, "wsk was not built (prepare fell back)"
bss = [int(v) for v in os.environ.get("SAN_BS", "1,8,16,33").split(",")]
print(f"SAN_FUSED entries={ents} bs={bss}", flush=True)
nitems = nbad = nrdy = 0
for ent in ents:
    for bs in bss:
        for dist in (("normal", "skewed") if bs in (16, 33) else ("normal",)):
            d = reference.generate_input(bs, "ep8", 99 + bs, dist=dist)
            ids = d["topk_ids"].to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = mod._ws_fused(d["hidden_states"], ids, tw, st, ent, 0, 32)
            torch.cuda.synchronize()
            if os.environ.get('SAN_NOREF') == '1':   # under memcheck the fp32 reference (all experts dequantized) OOMs
                ok, msg = bool(torch.isfinite(out).all()), 'finite only (SAN_NOREF)'
            else:
                ok, msg = reference.check_implementation(d, out, W)
            rdy = int(st["rdy"].abs().sum())
            if rdy:
                st["rdy"].zero_()
                nrdy += 1
            nitems += 1
            nbad += (not ok)
            print(f"bs{bs} {dist} ent={ent}: ok={ok} msg={str(msg)[:100]} rdy={rdy}", flush=True)
print(f"SAN_FUSED_SUMMARY entries={len(ents)} items={nitems} wrong={nbad} rdy_nonzero={nrdy}", flush=True)
