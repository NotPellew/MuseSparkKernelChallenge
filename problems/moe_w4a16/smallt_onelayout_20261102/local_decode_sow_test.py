#!/usr/bin/env python3
"""Local (RTX 5070 Ti, sm_120) test of the SOW path inside the decode drop-ins. NOT an H200 test, never a timing.

For each drop-in (trx/cand_trx_p2_sow.py: plain-PRMT bank; keell/cand_keell_p3_sow.py: SC6 + PRMT bank) it uses the
file's OWN code: _ma_prepare builds the bank from decode-like expert weights (32 local experts, per-expert global
scales, post_expert_norm), the bank is cross-checked byte for byte against the MoE base packers (so every local MoE
SOW result transfers), _sow_install builds SOW (2-slot ring: sm_120 has 99 KB of smem per block) and the file's _moe(T,
state) must return it for T <= 8 and fall through above. Inputs are decode-shaped (local ids 0..31 / -1, lo = 0,
nloc = 32). Every output: MoE reference check (problems/moe_w4a16/reference.py, 1.5 %), exact-semantics emulation,
bit-identical queued CUDA-graph replays and PDL early-launch replays.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G dev/gpurun .venv-judge/bin/python \
      problems/moe_w4a16/smallt_onelayout_20261102/local_decode_sow_test.py [--files trx,keell]
"""
import argparse
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import local_sow_test as T  # noqa: E402  (sets CUDA_HOME / PATH / TORCH_EXTENSIONS_DIR for the slot-held nvcc)

torch = T.torch
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DEC = os.path.join(REPO, "problems", "decode_layer", "pubbase_20261102")
FILES = {"trx": ("trx/cand_trx_p2_sow.py", False), "keell": ("keell/cand_keell_p3_sow.py", True),
         "trx_le3": ("trx/cand_trx_p2_sowle3.py", False), "keell_le3": ("keell/cand_keell_p3_sowle3.py", True),
         "keell_sow2": ("keell/cand_keell_p3_sow2.py", True), "keell_sow3": ("keell/cand_keell_p3_sow3.py", True), "keell_sow4b": ("keell/cand_keell_p3_sow4b.py", True), "keell_sow6": ("keell/cand_keell_p3_sow6.py", True)}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def decode_weights(seed):
    """The decode reference's expert weights: 32 local experts, NVFP4, per-expert global scales, post_expert_norm."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w13, w13_sf, gs13 = T.nvfp4.random_weights(8192, 4096, generator=gen, device="cuda", leading=(32,))
    w2, w2_sf, gs2 = T.nvfp4.random_weights(4096, 4096, generator=gen, device="cuda", leading=(32,))
    gs13 = gs13 * torch.exp(torch.randn((32,), generator=gen, device="cuda"))
    gs2 = gs2 * torch.exp(torch.randn((32,), generator=gen, device="cuda"))
    return {"w13": w13, "w13_sf": w13_sf, "w13_gs": gs13.float().contiguous(), "w2": w2, "w2_sf": w2_sf,
            "w2_gs": gs2.float().contiguous(),
            "post_expert_norm": (0.1 * torch.randn((4096,), generator=gen, device="cuda")).to(torch.bfloat16)}


def moe_view(wd):
    return {"w13": wd["w13"], "w13_sf": wd["w13_sf"], "w13_gs": wd["w13_gs"], "w2": wd["w2"], "w2_sf": wd["w2_sf"],
            "w2_gs": wd["w2_gs"], "post_norm_w": wd["post_expert_norm"]}


def decode_data(M, kind, seed):
    """MoE inputs as the decode layer hands them over: local ids (expert - local_start, -1 = another GPU)."""
    d = T.make_data(M, kind, seed)
    ids = d["topk_ids"].long()
    d["topk_ids"] = torch.where((ids >= 0) & (ids < 32), ids, torch.full_like(ids, -1)).to(torch.int32)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="trx,keell")
    ap.add_argument("--out", default=os.path.join(HERE, "local", "local_decode_sow_test.json"))
    args = ap.parse_args()
    t0 = time.time()
    base = T.load_base()
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    report = {"gpu": torch.cuda.get_device_name(0), "evidence": "MEASURED local sm_120 (not H200)", "files": {}}
    all_ok = True
    for key in args.files.split(","):
        rel, sc6 = FILES[key]
        path = os.path.join(DEC, rel)
        mod = load(path, f"dropin_{key}")
        wd = decode_weights({"trx": 21, "keell": 22, "trx_le3": 23, "keell_le3": 24, "keell_sow2": 25, "keell_sow3": 26, "keell_sow4b": 27, "keell_sow6": 28}[key])
        st = {"ma_ok": True, "ma_sc6": sc6,
              "ma_sfx": ("-DOKC_PRMTSC=1",) + (("-DOKC_SC6W=1",) if sc6 else ())}
        mod._ma_prepare(wd, st)  # the file's own packer (one WGS bank)
        w = st["ma_w"]
        # byte cross-check against the MoE base packers (the bank every local SOW test ran on)
        dev = wd["w13"].device
        rb, g = torch.arange(512, device=dev), torch.arange(8, device=dev)
        rowsA = torch.stack((8 * rb[:, None] + g[None, :], 4096 + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
        ref_a = torch.cat([base._wgs_copy(wd["w13"][e], wd["w13_sf"][e], base._kperm_rows(rowsA), sc6) for e in range(32)])
        ref_b = torch.cat([base._wgs_copy(wd["w2"][e], wd["w2_sf"][e], torch.arange(4096, device=dev), sc6) for e in range(32)])
        bank_equal = bool(torch.equal(w[12].view(torch.uint8), ref_a.view(torch.uint8)) and torch.equal(w[13].view(torch.uint8), ref_b.view(torch.uint8)))
        del ref_a, ref_b
        mod.SOW_NS = 2  # sm_120: 99 KB of shared memory per block (H200 file default 3)
        mod._sow_install(st)
        sow = st.get("sow")
        ok = bank_equal and sow is not None
        # dispatch: T <= 8 -> SOW; T > 8 -> the parent's _moe (stubbed here: the WGS build is sm_90a only)
        parent = mod._sow_parent_moe
        mod._sow_parent_moe = lambda M=None, state=None: "parent"
        lim = mod.SOW_MAX_T
        disp = {Tn: (mod._moe(Tn, st) is sow) for Tn in range(1, lim + 1)}
        disp_hi = {Tn: mod._moe(Tn, st) == "parent" for Tn in sorted({lim + 1, 8, 9, 16, 32, 128} - set(range(1, lim + 1)))}
        mod._sow_parent_moe = parent
        ok &= all(disp.values()) and all(disp_hi.values())
        rows, per_m = [], {}
        worst_ref = worst_emu = 0.0
        mw = moe_view(wd)
        for M in range(1, 9):
            for kind, seed in (("normal", 5000 + M), ("skewed", 6000 + M), ("empty", 7000 + M), ("hot", 7100 + M),
                               ("onehot", 7200 + M)):
                data = decode_data(M, kind, seed)
                ext = sow  # the kernel under test at every M (dispatch is checked above; T > SOW_MAX_T builds the sm_90a WGS)
                ext.okc_set_pdl(0)
                x = data["hidden_states"].contiguous()
                out = torch.empty_like(x)
                ext.okc_run(st["ma_w"], st["ma_scratch"], x, data["topk_ids"], data["topk_weights"].float().contiguous(),
                            out, 0, 32, nsm)
                torch.cuda.synchronize()
                local = int((data["topk_ids"] >= 0).sum())
                if local:
                    rok, rmsg = T.reference.check_implementation(data, out, mw)
                    ref = T.reference.ref_kernel(data, mw)
                    worst_ref = max(worst_ref, float((out.float() - ref.float()).norm() / ref.float().norm()))
                    emu = T.emulate(data, mw)
                    erel = float((out.float() - emu.float()).norm() / emu.float().norm().clamp(min=1e-12))
                else:
                    rok, rmsg, erel = bool((out == 0).all()), "empty-local exact zero", 0.0
                worst_emu = max(worst_emu, erel)
                cok = bool(rok) and erel < 5e-3 and bool(torch.isfinite(out.float()).all())
                ok &= cok
                rows.append({"M": M, "kind": kind, "local_routes": local, "ok": cok, "ref": rmsg, "emu_rel_l2": erel})
                per_m.setdefault(M, []).append((data, out))
                if not cok:
                    print(f"FAIL {key} M={M} {kind}: {rmsg} emu={erel:.3e}", flush=True)
        replay = {}
        for M, items in per_m.items():
            datas = [d for d, _ in items]
            eager = [o for _, o in items]
            for d in datas:  # graph_replay_test copies topk_ids as int32 already
                d["topk_ids"] = d["topk_ids"].to(torch.int32)
            reps, bad = T.graph_replay_test(sow, w, st["ma_scratch"], nsm, M, datas, eager)
            reps2, bad2 = T.pdl_replay_test(sow, w, st["ma_scratch"], nsm, datas, eager)
            replay[M] = {"replays": reps, "mismatch": bad, "pdl_replays": reps2, "pdl_mismatch": bad2}
            ok &= bad == 0 and bad2 == 0
        report["files"][key] = {"file": rel, "bank_regime": "SC6 + PRMT" if sc6 else "plain PRMT", "ok": ok,
                                "bank_bytes_equal_moe_base_packer": bank_equal, "dispatch_T_le_8_is_sow": disp,
                                "dispatch_T_gt_8_is_parent": disp_hi, "sow_attrs": list(sow._ext.okc_attrs()) if sow else None,
                                "cases": len(rows), "worst_rel_l2_vs_reference": worst_ref,
                                "worst_rel_l2_vs_emulation": worst_emu, "replay": replay, "rows": rows}
        all_ok &= ok
        print(f"{key}: ok={ok} bank_equal={bank_equal} cases={len(rows)} worst_ref={worst_ref:.3e} worst_emu={worst_emu:.3e} "
              f"replays={sum(v['replays'] for v in replay.values())} mismatch={sum(v['mismatch'] for v in replay.values())} "
              f"pdl={sum(v['pdl_replays'] for v in replay.values())} pdl_mismatch={sum(v['pdl_mismatch'] for v in replay.values())} "
              f"dispatch_ok={all(disp.values()) and all(disp_hi.values())}", flush=True)
        del st, w, wd, mod
        torch.cuda.empty_cache()
    report["ok"] = all_ok
    report["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("ALL OK" if all_ok else "FAILURES", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
