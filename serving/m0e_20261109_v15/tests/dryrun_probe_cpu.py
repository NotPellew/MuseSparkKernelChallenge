#!/usr/bin/env python3
"""CPU dry run of box/m0e_probe.py's measurement plumbing (no GPU, no kernel): build_fast, the path record in production
order (scored by box/m0e_score.py's own path_problems), the planted block defects on both builds and the mixed-route
mutants (a rejected mutant must carry its witness), with a stand-in "kernel" that computes the FP32-accumulation model of
the reference. Proves the plumbing (indexing, records, doses, detection logic), not the kernel. item_meter and the warm
stage need CUDA and are not exercised here. v14 REPORT ONLY: decode_rows (T = 1 and T = 8) on the stand-in kernel: its
launch sequence (32 x 1 token, then 32 x 8 tokens), a record that passes m0e_score.decode_rows_schema(), and a defect on
1-token launches only that the T = 1 rows report and the other launches do not see.   CUDA_VISIBLE_DEVICES= OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B \
              serving/m0e_20261109_v15/tests/dryrun_probe_cpu.py --tree <M0e tree>"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures_cpu as F  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    a = ap.parse_args()
    adm, rc = F.install_stubs(Path(a.tree))
    st, rn, bd = adm.selftest, adm.runner, adm.build
    sys.path.insert(0, str(HERE.parent / "box"))
    import m0e_probe as P  # noqa: E402
    import m0e_score as SC  # noqa: E402

    gl = P.load_pinned("gate_lib", next(p for p in P.PINS if p.name == "gate_lib.py"))
    gen = torch.Generator().manual_seed(21)
    layer = F.FakeLayer(gen, sc6=True)
    layer.gate_up_proj_weight_scale.data = torch.randint(0x30, 0x48, (32, 8192, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    layer.down_proj_weight_scale.data = torch.randint(0x40, 0x48, (32, 4096, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    layer.local_expert_offset = 64
    layer.gate_up_proj_weight_scale_2 = torch.full((32, 2), 2.0**-9)
    layer.down_proj_weight_scale_2 = torch.full((32,), 2.0**-9)
    eff = torch.full((4096,), 0.8125); eff[401] = 5.53125
    layer._modules["post_expert_norm"] = F.StubNorm(eff.to(torch.bfloat16))
    cuda_src = bd.cuda_source()

    class FakeExt:
        """Writes the FP32 model of the reference for whichever layer's natives the weight slots came from."""
        def __init__(self, defines):
            self.__name__ = bd.extension_name(tuple(defines), cuda_src, "90a")  # RESHAPE: no DQ7 define

        def wgs_moe_forward(self, weights, scratch, x, ids, tw, out, lo, nloc, grid):  # RESHAPE: 5-slot ABI
            src = BANK_OWNER[weights[0].data_ptr()]
            out.copy_(F.fp32_reference(st, layer=src, x=x, ids=ids, tw=tw, gs13=weights[1], gs2=weights[3],
                                       eff=1.0 + weights[4].double(), lo=lo))

    BANK_OWNER = {}
    orig_build = adm.packing.build_banks

    def build_banks(lay, *, sc6, on_expert=None):
        banks = orig_build(lay, sc6=sc6, on_expert=on_expert)
        BANK_OWNER[banks[0].data_ptr()] = lay
        return banks

    adm.packing.build_banks = build_banks
    bd.load_kernel = lambda d, deadline: FakeExt(d)
    rn.shared_state = lambda dev: {"scratch": [], "grid": 132, "no_lut": torch.empty(0, dtype=torch.int32)}
    t0 = time.time()
    fast, sc6 = P.build_fast(adm, layer)
    x, ids, tw = P.iso_inputs(adm, 64, "cpu")
    ref = st._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.w13_global_scale, gs2=fast.w2_global_scale, eff=1.0 + fast.norm_weight.double(),  # RESHAPE
                        lo=64, check_time=lambda s: None)
    path, outs = P.path_record(adm, fast, x, ids, tw)
    path_problems = SC.path_problems(path)
    rec = {"sc6": sc6, "path": path, "path_problems": path_problems, "clean": {b: {k: [max(v), min(v)] for k, v in P.block_rec(adm, o, ref).items()} for b, o in outs.items()}}
    rec["defects"] = [d for b in ("main", "t32") for d in P.plant(adm, gl, layer, fast, b, x, ids, tw, ref, outs[b])]  # RESHAPE-V3: both runs
    rec["mixed"] = P.mixed_rec(adm, fast, layer, 64, 256)
    # RESHAPE-V3: the restored self-test itself (selftest.run_selftest, the code admission runs) on the stand-in kernel:
    # its whole launch sequence, its summary tokens, and two defects that only the restored launches can see.
    layer.global_num_experts = 256
    want_seq = [["main", 8], ["main", 40]] + [["main", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]]
    inner = fast.ext

    class Defect:
        """The stand-in kernel, with a defect applied to the launches of one width only."""
        def __init__(self, width, how):
            self.__name__, self.width, self.how = inner.__name__, width, how

        def wgs_moe_forward(self, weights, scratch, x, ids, tw, out, lo, nloc, grid):
            inner.wgs_moe_forward(weights, scratch, x, ids, tw, out, lo, nloc, grid)
            if x.shape[0] == self.width:
                self.how(out, ids, lo)

    def selftest(ext=None, cached_ref=False):
        seq, saved_ref = [], st._reference
        fast.ext = P.CountingExt(ext or inner, "main", seq)
        if cached_ref:  # the same iso1024 inputs as the clean run: reuse its FP64 reference
            def cached(*, x, ids, tw, **kw):
                assert torch.equal(x, x_iso) and torch.equal(ids, ids_iso)
                return ref
            st._reference = cached
        try:
            return st.run_selftest(fast, layer, check_time=lambda s: None), seq
        except st.AdmissionRejected as exc:
            return f"AdmissionRejected: {exc}", seq
        finally:
            fast.ext, st._reference = inner, saved_ref

    # v14 REPORT ONLY: the decode-width rows on the stand-in kernel, clean, then with a defect on 1-token launches only
    def decode(ext):
        dseq = []
        fast.ext = P.CountingExt(ext, "main", dseq)
        try:
            return P.decode_rows(adm, fast, x, ids, tw, ref), dseq
        finally:
            fast.ext = inner
    rec["decode_rows"], dseq = decode(inner)
    bad_rows, _ = decode(Defect(1, lambda o, i, lo: o.mul_(1.0 + 2.0**-5) if int(i[0, 0]) == lo + P.EXPERT_P else None))
    xb = bad_rows["t1"]["per_expert"]["excess"] if bad_rows["t1"]["per_expert"] else []
    rec["decode_defect"] = {"t1_expert_p_excess": xb[P.EXPERT_P] if xb else None,
                            "t1_other_max_excess": max(v for i, v in enumerate(xb) if i != P.EXPERT_P) if xb else None,
                            "t8_max_excess": max(bad_rows["t8"]["per_expert"]["excess"]) if bad_rows["t8"]["per_expert"] else None}
    decode_ok = (dseq == [["main", 1]] * 32 + [["main", 8]] * 32 and not SC.decode_rows_schema().validate(rec["decode_rows"])
                 and all(rec["decode_rows"][k]["error"] is None and rec["decode_rows"][k]["finite"] is True for k in ("t1", "t8"))
                 and bool(xb) and xb[P.EXPERT_P] >= st.MAIN_BLOCK_BOUNDS[1] > rec["decode_defect"]["t1_other_max_excess"]
                 and rec["decode_defect"]["t8_max_excess"] < st.MAIN_BLOCK_BOUNDS[1])
    rec["decode_ok"] = decode_ok
    t1 = time.time()
    x_iso, ids_iso = x, ids
    summary, seq = selftest()
    # one local expert's 32-row call off by 1 + 2^-6 (the one-call launches stay clean)
    t32_msg, t32_seq = selftest(Defect(32, lambda o, i, lo: o.mul_(1.0 + 2.0**-6) if int(i[0, 0]) == lo + P.EXPERT_P else None),
                                cached_ref=True)
    # the T8 empty-route launch writes a nonzero value
    t8_msg, _ = selftest(Defect(8, lambda o, i, lo: o.fill_(2.0**-10)))
    rec["selftest"] = {"summary": summary, "launches": len(seq), "sequence_is_restored_order": seq == want_seq,
                       "t32_defect": t32_msg, "t32_defect_launches": len(t32_seq), "t8_defect": t8_msg,
                       "seconds": round(time.time() - t1, 1)}
    selftest_ok = (seq == want_seq and summary.startswith("norm:") and " empty:0 t1024:b" in summary and " t32:b" in summary
                   and t32_msg.startswith(f"AdmissionRejected: iso1024 in 32-row calls, local expert {P.EXPERT_P}:")
                   and t8_msg == "AdmissionRejected: T8 without local routes did not return exact zeros")
    rec["seconds"] = round(time.time() - t0, 1)
    ok = not path_problems and path["sequence"] == SC.SEQUENCE and len(rec["defects"]) == 10 and all(P.REQUIRED[d["defect"]] == d["stat"] for d in rec["defects"])
    bounds = {"main": st.MAIN_BLOCK_BOUNDS, "t32": st.MAIN_BLOCK_BOUNDS}  # RESHAPE-V3: one bound pair for both runs
    caught = {f"{d['defect']}/{d['build']}": (abs(d[d["stat"]]) >= bounds[d["build"]][0 if d["stat"] == "bias" else 1]) for d in rec["defects"]}
    mixed_ok = all((rec["mixed"][m] is None and rec["mixed"].get(m + "_witness", "").startswith("AdmissionRejected"))
                   or (rec["mixed"][m] is not None and rec["mixed"][m] >= st.MIXED_BOUND) for m in P.MIXED_MUTANTS) \
        and rec["mixed"]["clean"] < st.MIXED_BOUND
    rec["caught_at_main_bounds"] = caught
    print(json.dumps(rec, indent=1, default=str)[:6000])
    verdict = ok and mixed_ok and all(caught.values()) and selftest_ok and decode_ok  # RESHAPE-V3; v14: decode rows
    print(f"DRYRUN {'OK' if verdict else 'FAIL'}: path problems {path_problems}, defects {sum(caught.values())}/{len(caught)} caught, mixed {mixed_ok}, selftest {selftest_ok}, decode rows {decode_ok}")
    (HERE / "out/dryrun_probe_cpu.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
