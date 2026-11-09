#!/usr/bin/env python3
"""CPU dry run of the report-only probe's REAL code (box/ro_probe.py stage_decode, build_fast, iso_inputs, reference,
decode_rows) on the patched tree that THIS packet's box/ro_tree.sh builds from the local repo (a55ab7d5 + 8c74d628 + the
companion's test files), with a stand-in "kernel" that computes the FP32-accumulation model of the reference (the main
job's v15 dry run's stand-in, tests/fixtures_cpu.py = the main job's bytes). No GPU, no kernel, no weights: proves the
plumbing (the tree build, the stage loop, the launch sequence, the records against box/ro_summary.py's strict schema, and
that a defect on 1-token launches only shows in the T = 1 rows), not the kernel.

  CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B serving/m0e_reportonly_20261109_v3/tests/dryrun_ro_probe_cpu.py
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PK = HERE.parent
REPO = PK.parents[1]
sys.path.insert(0, str(HERE))
import fixtures_cpu as F  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=2, help="how many of the 20 planned items to run (CPU memory)")
    a = ap.parse_args()
    td = Path(tempfile.mkdtemp(prefix="ro_dry_", dir=os.environ.get("TMPDIR")))
    tree, rec_dir = td / "tree", td / "receipts"
    tree.mkdir()
    rec_dir.mkdir()
    r = subprocess.run(["bash", str(PK / "box/ro_tree.sh"), str(tree), str(rec_dir)], cwd=REPO, capture_output=True, text=True, timeout=600)
    out = {"tree_rc": r.returncode, "tree_stderr": r.stderr[-400:], "tree_patch_md5": (rec_dir / "tree_patch_md5.txt").read_text().strip()
           if (rec_dir / "tree_patch_md5.txt").exists() else None,
           "tree_tests": sorted(str(p.relative_to(tree)) for p in (tree / "test").rglob("*") if p.is_file()) if (tree / "test").exists() else []}
    tree_ok = r.returncode == 0 and out["tree_patch_md5"] == "8c74d628c594bf6cc44854312005b360" and len(out["tree_tests"]) == 9
    print(f"TREE {'OK' if tree_ok else 'FAIL'}: ro_tree.sh rc {r.returncode}, patch {out['tree_patch_md5']}, {len(out['tree_tests'])} test files")
    if not tree_ok:
        print(r.stderr[-2000:])
        return 1
    adm, rc = F.install_stubs(tree)
    st, rn, bd = adm.selftest, adm.runner, adm.build
    sys.path.insert(0, str(PK / "box"))
    import ro_probe as P  # noqa: E402
    import ro_summary as RS  # noqa: E402

    cuda_src = bd.cuda_source()
    BANK_OWNER = {}

    class FakeExt:
        """Writes the FP32 model of the reference for whichever layer's natives the weight slots came from."""
        def __init__(self, defines):
            self.__name__ = bd.extension_name(tuple(defines), cuda_src, "90a")

        def wgs_moe_forward(self, weights, scratch, x, ids, tw, out_, lo, nloc, grid):
            src = BANK_OWNER[weights[0].data_ptr()]
            out_.copy_(F.fp32_reference(st, layer=src, x=x, ids=ids, tw=tw, gs13=weights[1], gs2=weights[3], eff=1.0 + weights[4].double(), lo=lo))

    orig_build = adm.packing.build_banks

    def build_banks(lay, *, sc6, on_expert=None):
        banks = orig_build(lay, sc6=sc6, on_expert=on_expert)
        BANK_OWNER[banks[0].data_ptr()] = lay
        return banks

    adm.packing.build_banks = build_banks
    bd.load_kernel = lambda d, deadline: FakeExt(d)
    rn.shared_state = lambda dev: {"scratch": [], "grid": 132, "no_lut": torch.empty(0, dtype=torch.int32)}
    seq = []
    orig_run = rn.run

    def counting_run(fast, *, x, ids, tw):
        seq.append(int(x.shape[0]))
        return orig_run(fast, x=x, ids=ids, tw=tw)

    rn.run = counting_run

    def fake_layer(seed, lo):
        gen = torch.Generator().manual_seed(seed)
        layer = F.FakeLayer(gen, sc6=True)
        layer.gate_up_proj_weight_scale.data = torch.randint(0x30, 0x48, (32, 8192, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
        layer.down_proj_weight_scale.data = torch.randint(0x40, 0x48, (32, 4096, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
        layer.local_expert_offset = lo
        layer.gate_up_proj_weight_scale_2 = torch.full((32, 2), 2.0**-9)
        layer.down_proj_weight_scale_2 = torch.full((32,), 2.0**-9)
        eff = torch.full((4096,), 0.8125)
        eff[401] = 5.53125
        layer._modules["post_expert_norm"] = F.StubNorm(eff.to(torch.bfloat16))
        return layer

    # The probe's real stage, with the real-weight inputs replaced by fake layers (realprobe needs the real checkpoint) and
    # the plan cut to --items items (CPU memory). Everything else is ro_probe.py's own code.
    man = td / "manifest"
    man.mkdir()
    plan = [it for it in json.loads((PK / "manifest/items.json").read_text())["items"] if it["part"] == "B"][: a.items]
    (man / "items.json").write_text(json.dumps({"items": plan}))
    shutil.copy2(PK / "manifest/fetch_plan.json", man / "fetch_plan.json")
    P.MAN = man
    fake_rp = types.SimpleNamespace(SMALL=("s",), BIG=("b",), official_configs=lambda: ({"post_norm_eps": 1e-8}, {}), quant_config=lambda q: None,
                                    real_layer=lambda qc, lo, t, norm: t)
    P.modules = lambda: (fake_rp, adm)
    P.item_tensors = lambda rp, S, L, r_, tc: (fake_layer(100 + L * 8 + r_, 32 * r_), None)

    class FakeScratch:
        def wait(self, ids, deadline, out_, label):
            return True

    P.Scratch = FakeScratch
    run_dir = td / "run"
    run_dir.mkdir()
    res = P.stage_decode(types.SimpleNamespace(budget_s=3600.0, stage="decode"), run_dir, {"stage": "decode", "started_utc": P.now()})
    res["ended_utc"] = P.now()
    items = {it["tag"]: json.loads((run_dir / "items" / f"{it['tag']}.json").read_text()) for it in plan if (run_dir / "items" / f"{it['tag']}.json").exists()}
    probs = {tag: RS.item_problems(tag, next(it for it in plan if it["tag"] == tag), rec) for tag, rec in items.items()}
    stage_keys_ok = set(res) == RS.STAGE_KEYS and res["status"] == "DONE" and res["schema"] == "m0e_ro_decode_v2"
    want = [1] * 32 + [8] * 32
    seq_ok = seq == want * len(plan)
    n_launch = len(seq)
    rows_ok = all(rec["decode_rows"][w]["error"] is None and rec["decode_rows"][w]["finite"] is True for rec in items.values() for w in ("t1", "t8"))
    out.update(items_done=res["items_done"], items_failed=res["items_failed"], problems=probs, stage_keys_ok=stage_keys_ok,
               launches=n_launch, seq_ok=seq_ok, build=res.get("build"), cuda_sha256_is_patch=res.get("cuda_sha256") == RS.CUDA_SHA,
               main_bounds=res.get("main_bounds"))
    # a defect on 1-token launches only, at local expert 5: the T = 1 rows must show it, the T = 8 rows must not
    lay = fake_layer(7, 64)
    fast, _ = P.build_fast(adm, lay)
    x, ids, tw = P.iso_inputs(adm, 64, "cpu")
    ref = P.reference(adm, lay, fast, x, ids, tw, 64)
    inner = fast.ext

    class Defect:
        def __init__(self):
            self.__name__ = inner.__name__

        def wgs_moe_forward(self, weights, scratch, x_, ids_, tw_, out_, lo, nloc, grid):
            inner.wgs_moe_forward(weights, scratch, x_, ids_, tw_, out_, lo, nloc, grid)
            if x_.shape[0] == 1 and int(ids_[0, 0]) == lo + 5:
                out_.mul_(1.0 + 2.0**-5)

    fast.ext = Defect()
    bad = P.decode_rows(adm, fast, x, ids, tw, ref)
    xb = bad["t1"]["per_expert"]["excess"] if bad["t1"]["per_expert"] else []
    d = {"t1_expert5_excess": xb[5] if xb else None, "t1_other_max_excess": max(v for i, v in enumerate(xb) if i != 5) if xb else None,
         "t8_max_excess": max(bad["t8"]["per_expert"]["excess"]) if bad["t8"]["per_expert"] else None, "bound": st.MAIN_BLOCK_BOUNDS[1]}
    defect_ok = bool(xb) and d["t1_expert5_excess"] >= d["bound"] > d["t1_other_max_excess"] and d["t8_max_excess"] < d["bound"]
    out["defect"] = d
    ok = (stage_keys_ok and res["items_done"] == [it["tag"] for it in plan] and not res["items_failed"] and not any(probs.values())
          and seq_ok and rows_ok and out["cuda_sha256_is_patch"] and res["build"]["family"] == "SC6" and "738f2613" in res["build"]["name"]
          and defect_ok and res["main_bounds"] == list(RS.MAIN_BOUNDS))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/dryrun_ro_probe_cpu.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    shutil.rmtree(td, ignore_errors=True)
    print(f"DRYRUN {'OK' if ok else 'FAIL'}: tree ok, {len(items)}/{len(plan)} items, schema problems {sum(map(len, probs.values()))}, stage keys "
          f"{stage_keys_ok}, launches {n_launch} over {len(plan)} items (32 x 1 then 32 x 8 each: {seq_ok}), rows finite {rows_ok}, CUDA source is the patch's "
          f"{out['cuda_sha256_is_patch']}, library {res['build']['name']}, T=1-only defect seen at T=1 and not at T=8: {defect_ok} {d}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
