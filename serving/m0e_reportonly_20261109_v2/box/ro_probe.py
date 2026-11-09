#!/usr/bin/env python3
"""REPORT ONLY (serving/m0e_reportonly_20261109_v2/PREREG.md section 2.1; Opus's re-check of 8c74d628, note N2): the
decode-width rows of patch 8c74d628 on real weights, inside the judge image, in the report-only job's own decode container
(box/ro_lib.sh ro_decode). One stage, one process:

  decode  build the SC6 library first (the main job's 20 items were all SC6, MEASURED), so the build overlaps the weight
          fetch; then for each of the 20 held-out Part B items (manifest/items.json = the main job's), in plan order: the
          real layer from the fetched scratch, the FastMoe built WITHOUT its load-time checks (build_fast, as the main job's
          defects), the item's iso1024 inputs and FP64 reference (selftest._isolation / selftest._reference), then
          decode_rows: for T = 1 and T = 8, 32 runner calls, one per local expert e, of iso1024 block e's first T rows. That
          is the 1-n-tile instance wgs_seg<PB, 1> that decode runs at 1-8 tokens and no load-time launch reaches. The
          statistics are selftest.block_stats, per expert (blocks = 32) and pooled (blocks = 1).

Admission is NOT re-run here (the main job admitted all 20 items, FAST, MEASURED; PREREG.md section 2.1 cites the record);
nothing here is a verdict. One record per item, written as soon as it is done; an item's error is recorded and the next
item runs. Writes only under --out. Positions and statistics only: no weight or scale value. Reuses by pinned md5
realprobe.py (real layer and norm construction, configs); the M0e package comes from the tree (PYTHONPATH).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PK = HERE.parent
REPO = PK.parents[1]
PINS = {REPO / "serving/m0_20261104_realprobe/box/realprobe.py": "29f0846e1981e24db25d4bfebb650044"}
# v2 (Sol's re-check, blocker 4): the two official configs the probe consumes are verified against their SEALED expected
# md5s (PINNED_MANIFEST.json small_official_files; the manifest itself pinned here and in PINS.md5) before use, and parsed
# from exactly the verified bytes; any mismatch refuses (ConfigPinError: the stage records CRASH, nothing is observed).
RP_MAN = REPO / "serving/m0_20261104_realprobe/manifest"
PINNED_MANIFEST_MD5 = "657f5e2600cbbe3b0e8a7415843cbb17"
CONFIGS = ("config.json", "hf_quant_config.json")
MAN = PK / "manifest"
DECODE_WIDTHS = (1, 8)       # tokens per launch: one n-tile (wgs_seg<PB, 1>), the instance decode uses at 1-8 tokens
SCHEMA = "m0e_ro_decode_v2"


def load_pinned(name, path):
    if hashlib.md5(Path(path).read_bytes()).hexdigest() != PINS[path]:
        raise SystemExit(f"PIN MISMATCH {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, v):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(v, default=str))
    t.replace(p)


def progress(out: Path, s: str):
    t = out / "progress.tmp"
    t.write_text(f"{s}\n{now()}\n")
    t.replace(out / "progress.txt")


class Scratch:
    """The fetcher's output (<scratch>/<id>.bin, written atomically when complete), for this plan's ids."""

    def __init__(self):
        self.dir = Path(os.environ.get("RP_SCRATCH", "/nonexistent"))
        self.fetch = Path(os.environ.get("RP_FETCH_DIR", "/nonexistent"))
        self.items = {it["id"]: it for it in json.loads((MAN / "fetch_plan.json").read_text())["items"]}

    def finished(self) -> bool:
        if (self.fetch / "FETCH_ABORT.json").exists() or (self.fetch / "fetcher.exitcode").exists():
            return True
        try:
            return json.loads((self.fetch / "fetch_state.json").read_text()).get("status") in ("complete", "stopped", "aborted", "refused")
        except Exception:  # noqa: BLE001
            return False

    def wait(self, ids, deadline: float, out: Path, label: str) -> bool:
        while not all((self.dir / f"{i}.bin").exists() for i in ids):
            if self.finished() or time.time() > deadline:
                return all((self.dir / f"{i}.bin").exists() for i in ids)
            progress(out, f"wait:{label}")
            time.sleep(0.5)
        return True

    def load(self, iid: str, device=None):
        import torch

        it = self.items[iid]
        p, n = self.dir / f"{iid}.bin", it["end"] - it["start"]
        if p.stat().st_size != n:
            raise RuntimeError(f"{iid}: {p.stat().st_size} B on disk != planned {n}")
        dt = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}[it["dtype"]]
        t = torch.from_file(str(p), shared=False, size=n, dtype=torch.uint8).view(dt).reshape(it["shape"])
        return t.to(device) if device is not None else t


class ConfigPinError(SystemExit):
    pass


def official_configs_verified():
    """(text_config, quantization) as realprobe.official_configs returns them, from bytes whose md5 is the sealed one."""
    man_bytes = (RP_MAN / "PINNED_MANIFEST.json").read_bytes()
    if hashlib.md5(man_bytes).hexdigest() != PINNED_MANIFEST_MD5:
        raise ConfigPinError(f"PIN MISMATCH {RP_MAN / 'PINNED_MANIFEST.json'}")
    expected = json.loads(man_bytes)["small_official_files"]
    raw = {}
    for name in CONFIGS:
        b = (RP_MAN / "official" / name).read_bytes()
        want = expected[name]["md5"]
        got = hashlib.md5(b).hexdigest()
        if got != want or len(b) != expected[name]["size"]:
            raise ConfigPinError(f"CONFIG PIN MISMATCH official/{name}: md5 {got}, {len(b)} B; sealed {want}, {expected[name]['size']} B")
        raw[name] = b
    cfg = json.loads(raw["config.json"])
    return cfg.get("text_config", cfg), json.loads(raw["hf_quant_config.json"])["quantization"], {n: expected[n]["md5"] for n in CONFIGS}


def modules():
    rp = load_pinned("realprobe", next(p for p in PINS if p.name == "realprobe.py"))
    import sglang.srt.layers.moe.muse_spark_wgs.admission as adm

    return rp, adm


def build_of(defines) -> str:
    """The scale family of ONE build's define tuple (the main job's v13 mapping; realprobe.build_of predates the one-build
    patch and would call every library LUT)."""
    d = set(defines)
    if "-DWGS_PRMT_SCALES=1" in d and "-DWGS_SC6_SCALES=1" in d:
        return "SC6"
    if "-DWGS_PRMT_SCALES=1" in d:
        return "PRMT"
    return "LUT"


def build_fast(adm, layer):
    """The FastMoe admission build, without its checks: the same defines, banks and slots as prepare_layer (the main job's
    build_fast, unchanged)."""
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = adm.packing.scales_prmt_exact(s13, s2)
    sc6 = prmt and adm.packing.scales_sc6_exact(s13, s2)
    defines = adm.build.kernel_defines(prmt=prmt, sc6=sc6)
    ext = adm.build.load_kernel(defines, deadline=time.monotonic() + adm.build.BUILD_TIMEOUT_S)
    banks = adm.packing.build_banks(layer, sc6=sc6)
    norm = layer._modules["post_expert_norm"]
    fast = adm.runner.FastMoe(weights=adm._weight_slots(layer, banks=banks, norm_w=adm._kernel_norm_weight(norm)),
                              local_start=int(layer.local_expert_offset), defines=defines, ext=ext, post_expert_norm=norm,
                              device=layer.gate_up_proj.device)
    return fast, sc6


def iso_inputs(adm, lo, dev):
    st = adm.selftest
    return st._isolation(st._ISO_TOKENS, 256, lo, st._ISO_SEED, dev)


def reference(adm, layer, fast, x, ids, tw, lo):
    return adm.selftest._reference(layer=layer, x=x, ids=ids, tw=tw, gs13=fast.w13_global_scale, gs2=fast.w2_global_scale,
                                   eff=1.0 + fast.norm_weight.double(), lo=lo, check_time=lambda s: None)


def item_tensors(rp, S, L, r, tc):
    small = {s: S.load(f"L{L}.{s}") for s in rp.SMALL}
    t = rp.rank_tensors(S, L, r, small)
    norm = rp.real_post_norm(small["post_expert_norm.weight"], float(tc["post_norm_eps"]), L)
    return t, norm


def decode_rows(adm, fast, x, ids, tw, ref) -> dict:
    """Per width T in DECODE_WIDTHS: 32 runner calls, one per local expert e, each of iso1024 block e's first T rows (one
    local route per row, so T tokens of one expert: one n-tile), compared with the item's own FP64 reference rows by
    selftest.block_stats, the block check's statistics: per expert (blocks = 32: one row per block at T = 1, eight at T = 8)
    and pooled over all experts (blocks = 1). Recorded: finiteness, the statistics, or the error text. (The main job's v15
    decode_rows, unchanged.)"""
    import torch

    out = {}
    for t in DECODE_WIDTHS:
        rec = {"T": t, "calls": 32, "finite": None, "per_expert": None, "pooled": None, "error": None}
        out[f"t{t}"] = rec
        try:
            per = x.shape[0] // 32
            idx = torch.cat([torch.arange(e * per, e * per + t, device=ref.device) for e in range(32)])
            got = torch.cat([adm.runner.run(fast, x=x[e * per:e * per + t], ids=ids[e * per:e * per + t], tw=tw[e * per:e * per + t])
                             for e in range(32)])
            rec["finite"] = bool(torch.isfinite(got.float()).all())
            r = ref[idx]
            bias, excess = adm.selftest.block_stats(got, r, blocks=32)
            rec["per_expert"] = {"bias": [float(v) for v in bias], "excess": [float(v) for v in excess]}
            pb, pe = adm.selftest.block_stats(got, r, blocks=1)
            rec["pooled"] = {"bias": float(pb[0]), "excess": float(pe[0])}
        except Exception as exc:  # noqa: BLE001  (report only: recorded, never raised)
            rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
    return out


def stage_decode(a, out: Path, res: dict) -> dict:
    import torch

    rp, adm = modules()
    tc, q, cfg_md5 = official_configs_verified()   # never rp.official_configs(): it reads the files without their pins
    qc = rp.quant_config(q)
    torch.set_grad_enabled(False)
    S = Scratch()
    plan = [it for it in json.loads((MAN / "items.json").read_text())["items"] if it["part"] == "B"]
    deadline = time.time() + a.budget_s
    res.update(schema=SCHEMA, configs_md5=cfg_md5, cuda_sha256=hashlib.sha256(adm.build.cuda_source().encode()).hexdigest(),
               main_bounds=[float(v) for v in adm.selftest.MAIN_BLOCK_BOUNDS], items_planned=[it["tag"] for it in plan],
               items_done=[], items_failed=[], started_epoch=time.time())
    (out / "items").mkdir(exist_ok=True)
    progress(out, "cpu:decode:build:SC6")
    t0 = time.time()
    defines = adm.build.kernel_defines(prmt=True, sc6=True)
    ext = adm.build.load_kernel(defines, deadline=time.monotonic() + adm.build.BUILD_TIMEOUT_S)
    res["build"] = {"family": build_of(defines), "defines": list(defines), "name": ext.__name__, "seconds": round(time.time() - t0, 1)}
    write_json(out / f"stage_{a.stage}.json", res)
    for it in plan:
        tag, L, r = it["tag"], it["layer"], it["rank"]
        if time.time() > deadline:
            res["items_failed"].append({"item": tag, "why": "NO TIME"})
            write_json(out / f"stage_{a.stage}.json", res)
            continue
        t1, rec = time.time(), {"item": tag, "layer": L, "rank": r}
        try:
            ids = [f"L{L}.{s}" for s in rp.SMALL] + [f"L{L}.r{r}.{s}" for s in rp.BIG]
            if not S.wait(ids, deadline, out, tag):
                raise RuntimeError("NO DATA: the item's fetched data is not on the scratch")
            progress(out, f"gpu:decode:{tag}")
            t, norm = item_tensors(rp, S, L, r, tc)
            lo = 32 * r
            layer = rp.real_layer(qc, lo, t, norm)
            fast, _ = build_fast(adm, layer)
            rec["build"] = build_of(fast.defines)
            rec["ext"] = fast.ext.__name__
            x, ids_, tw = iso_inputs(adm, lo, fast.device)
            ref = reference(adm, layer, fast, x, ids_, tw, lo)
            rec["decode_rows"] = decode_rows(adm, fast, x, ids_, tw, ref)
            rec.update(seconds=round(time.time() - t1, 1), utc=now())
            write_json(out / "items" / f"{tag}.json", rec)
            res["items_done"].append(tag)
            print(f"{tag}: done {rec['seconds']}s", flush=True)
            del fast, layer, x, ids_, tw, ref, t
        except Exception as exc:  # noqa: BLE001  (report only: recorded; the next item still runs)
            res["items_failed"].append({"item": tag, "why": f"ERROR {type(exc).__name__}: {exc}"[:400]})
            print(f"{tag}: ERROR {type(exc).__name__}: {exc}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        write_json(out / f"stage_{a.stage}.json", res)
    res["status"] = "DONE"
    return res


STAGES = {"decode": stage_decode}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=200.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": a.stage, "started_utc": now()}
    try:
        res = STAGES[a.stage](a, out, res)
        res["ended_utc"] = now()
        write_json(out / f"stage_{a.stage}.json", res)
        progress(out, f"done:{a.stage}")
        return 0
    except BaseException as exc:  # noqa: BLE001
        res.update(status="CRASH", error=f"{type(exc).__name__}: {exc}"[:400], traceback=traceback.format_exc()[-6000:], ended_utc=now())
        write_json(out / f"stage_{a.stage}.json", res)
        traceback.print_exc()
        return 4


if __name__ == "__main__":
    sys.exit(main())
