#!/usr/bin/env python3
"""v17 dry run against the REAL judge image f832b5c3 on this PC (CPU only: no --gpus, --network none, as this user).
Needs the image present locally (docker image inspect lmsysorg/sglang@sha256:f832b5c3...). No VM, no GPU, no compiler.
  (v18: D1's `df -BG --output=avail` is stubbed to 250 GiB and the real value recorded: this PC's free space is not the
  VM's, and section 2a's floors are tested by test_image_section I4 / I9.)
  D1  box/run_m0e.sh section 2a, its own text, with the real docker: the image is present (no pull); its identity, the token
      audit of its real environment, the container write test, the base tree copied out of /sgl-workspace/sglang by a
      container, cut to 297e54fd's file list, every md5, the patch, tree_m0e.md5.
  D2  box/make_overlay_m0e.py inside the image (the stage 2b overlay): OVERLAY_OK, no difference from D1's tree, the
      image's five .so files, its import check (v17: the moved muse_spark_nvfp4_moe); the record passes stage2b_score's schema.
  D3  the stage 3 probe's calls into its realprobe copy, inside the image with PYTHONPATH = D1's tree (as run_m0e.sh's stage
      3 container): m0e_probe.modules() (every pin), publish_judge() (the warm-up's first call), official_configs,
      quant_config, real_post_norm and real_layer with the warm-up's own synthetic tensors (every name, shape, dtype the
      probe copies into MuseSpark1xFp4Experts on 297e54fd), on CPU.
  D4  fail-first: v16's pinned realprobe.py (29f0846e) on the same tree: real_post_norm and real_layer raise
      ModuleNotFoundError (the crash the rebase builder predicted), while the v17 copy runs.
  python3 -I -B serving/m0e_20261110_v22/tests/image_dryrun.py --out <empty dir>
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
REL = str(M0E.relative_to(REPO))
IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


SMOKE = r'''
import json, sys, traceback, importlib.util, os
REPO, REL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, f"{REPO}/{REL}/box")
res = {}
try:
    import m0e_probe as P
    rp, gl, adm, cap = P.modules()
    import sglang, torch
    res["files"] = {"realprobe": rp.__file__, "gate_lib": gl.__file__, "admission": adm.__file__, "sglang": sglang.__file__}
    try:
        res["server"] = rp.publish_judge()
    except Exception as e:
        res["server_error"] = f"{type(e).__name__}: {e}"[:400]
        res["server_tb"] = traceback.format_exc()[-1500:]
    tc, q = rp.official_configs()
    qc = rp.quant_config(q)
    res["quant_config"] = type(qc).__name__
    res["post_norm_eps"] = float(tc["post_norm_eps"])
    norm = rp.real_post_norm(torch.zeros(4096, dtype=torch.bfloat16), float(tc["post_norm_eps"]), 17)
    res["norm"] = type(norm).__module__ + "." + type(norm).__name__
    gen = torch.Generator(device="cpu").manual_seed(1)
    t = P.synthetic_tensors(gen, "cpu")
    res["tensors"] = {k: [str(v.dtype), list(v.shape)] for k, v in sorted(t.items())}
    layer = rp.real_layer(qc, 64, t, norm)
    res["layer"] = type(layer).__module__ + "." + type(layer).__name__
    res["copied_equal"] = all(bool(torch.equal(layer._parameters[k].data.view(torch.uint8), v.view(torch.uint8))) for k, v in t.items())
    res["post_expert_norm_is_norm"] = layer.post_expert_norm is norm
    with P.ep_rank(3):
        import sglang.srt.runtime_context as rc
        p = rc.get_parallel()
        res["ep_rank_patch"] = [p.moe_ep_size, p.moe_ep_rank]
    del layer, t
    res["ok"] = True
except BaseException as e:
    res["ok"] = False
    res["error"] = f"{type(e).__name__}: {e}"[:600]
    res["traceback"] = traceback.format_exc()[-3000:]
# D4: v16's pinned realprobe.py on the same tree
try:
    spec = importlib.util.spec_from_file_location("rp16", f"{REPO}/serving/m0_20261104_realprobe/box/realprobe.py")
    rp16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp16)
    out = {}
    for name, call in (("real_post_norm", lambda: rp16.real_post_norm(torch.zeros(4096, dtype=torch.bfloat16), 1e-8, 17)),
                       ("real_layer", lambda: rp16.real_layer(None, 64, {}, None))):
        try:
            call(); out[name] = "no error"
        except BaseException as e:
            out[name] = f"{type(e).__name__}: {e}"[:200]
    res["v16_realprobe"] = out
except BaseException as e:
    res["v16_realprobe"] = {"load": f"{type(e).__name__}: {e}"[:200]}
open(f"{OUT}/smoke.json", "w").write(json.dumps(res, indent=1, default=str) + "\n")
print("SMOKE_DONE", res.get("ok"))
'''


def docker_run(args, timeout=1800):
    uid = f"{os.getuid()}:{os.getgid()}"
    return subprocess.run(["docker", "run", "--rm", "--pull=never", "--network", "none", "--user", uid, "--memory", "12g",
                           "-e", "HOME=/tmp", *args], capture_output=True, text=True, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"want an empty directory: {out}")
        return 2
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode != 0:
        print(f"IMAGE_ABSENT {IMAGE}: this dry run needs the judge image pulled locally")
        return 2
    # ---- D1: section 2a, its own text, with the real docker
    sh = (M0E / "box/run_m0e.sh").read_text()
    start = sh.index("# ------------------------------------------------------------------------------------------ 2a. v17")
    end = sh.index('echo "[m0e] image and base tree ready')
    head = [ln for ln in sh.splitlines() if ln.startswith(("IMAGE=", "IMAGE_INDEX=", "IMAGE_CONFIG=", "IMAGE_SRC=", "IMG_PULL=",
                                                           "IMG_FREE_GB="))]
    # v19: the helpers run under the stage 2b name C2B (its own line) through run_helper / helper_gone
    # v20: the create gate run_helper records into (the launcher defines it before the watchdog), and its state file
    gate = sh[sh.index("# >>> create gate"):sh.index("# <<< create gate")] + "\n"   # v21: its markers
    helpers = next(ln for ln in sh.splitlines() if ln.startswith('C2B="m0e2b_')) + "\n" \
        + sh[sh.index("helper_gone() {"):sh.index("stop_fetcher() {")]
    res, tree = out / "res", out / "tree"
    script = ("set -euo pipefail\n" f'cd "{REPO}"\nM0E="{REL}"\nREPO="{REPO}"\nRESULTS="{res}"\nTREE="{tree}"\n'
              'source serving/m0_20261104_realprobe/box/rp_lib.sh\n' + gate + 'HARD_END=$(( $(date +%s) + 3600 ))\n'
              + "\n".join(head) + '\nDOCKER=(docker)\nmkdir -p "$TREE/python" "$RESULTS/00_image"\nchmod 0755 "$TREE"\n'
              + 'WD_STATE="$RESULTS.wd_state"; : > "$WD_STATE"\n' + helpers + sh[start:end]
              + "echo BLOCK_PASSED\n")
    dfb = out / "dfbin"
    dfb.mkdir()
    (dfb / "df").write_text('#!/bin/bash\n[[ " $* " == *" --output=avail "* ]] && { printf " Avail\\n 250G\\n"; exit 0; }\nexec /usr/bin/df "$@"\n')
    (dfb / "df").chmod(0o755)
    real_free = subprocess.run(["df", "-BG", "--output=avail", "/var/tmp"], capture_output=True, text=True).stdout.split()[-1:]
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=1800,
                       env={**os.environ, "LC_ALL": "C", "PATH": f"{dfb}:{os.environ['PATH']}"})
    (out / "d1.log").write_text(f"real /var/tmp free: {real_free}\n" + r.stdout + r.stderr)
    removed = (res / "tree_files_removed.txt").read_text().splitlines() if (res / "tree_files_removed.txt").exists() else []
    tree_ok = r.returncode == 0 and subprocess.run(["md5sum", "-c", "--quiet", str(M0E / "manifest/tree_m0e.md5")], cwd=tree,
                                                   capture_output=True).returncode == 0
    check("D1 section 2a with the real image: present (no pull), identity, token audit, write test, base tree from "
          "/sgl-workspace/sglang = 297e54fd's 6,062 entries, every md5, the patch, tree_m0e.md5",
          r.returncode == 0 and "BLOCK_PASSED" in r.stdout and tree_ok and (res / "00_image/pull.txt").read_text() == "present\n"
          and len(removed) == 6 and json.loads((res / "00_image/token_audit.json").read_text())["token_variable_present"] is False,
          {"rc": r.returncode, "removed": removed, "err": r.stderr.strip().splitlines()[-2:]})
    if r.returncode != 0:
        print(f"M0E_IMAGE_DRYRUN {sum(RESULTS)}/{len(RESULTS)} OK")
        return 1
    # ---- D2: the overlay inside the image
    ov = out / "ov"
    ov.mkdir()
    r = docker_run(["-v", f"{REPO}:{REPO}:ro", "-v", f"{tree}:{tree}:ro", "-v", f"{ov}:{ov}", "-w", str(REPO), IMAGE,
                    "python3", "-I", f"{REPO}/{REL}/box/make_overlay_m0e.py", "--patch", f"{REPO}/{REL}/patch.diff",
                    "--out", f"{ov}/overlay", "--expect-tree", f"{tree}/python", "--record", f"{ov}/overlay.json"])
    (out / "d2.log").write_text(r.stdout + r.stderr)
    rec = json.loads((ov / "overlay.json").read_text()) if (ov / "overlay.json").exists() else {}
    spec = importlib.util.spec_from_file_location("s2b", M0E / "box/stage2b_score.py")
    S2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S2)
    probs = []
    got = S2.load(ov / "overlay.json", S2.overlay_schema(), "overlay.json", probs) if rec else None
    check("D2 make_overlay_m0e.py in the image: OVERLAY_OK, 0 differences from D1's tree, the image's 5 .so, the import check "
          "names the overlay and the moved muse_spark_nvfp4_moe; the record passes stage2b_score's overlay schema",
          r.returncode == 0 and "OVERLAY_OK" in r.stdout and rec.get("ok") is True and rec.get("compare_error_count") == 0
          and rec.get("patch_md5") == "79ee7d9d931d8658f699fa49fed5a5e9" and len(rec.get("so_image", {})) == 5
          and rec.get("so_image") == rec.get("so_overlay") and rec.get("image_pkg") == "/sgl-workspace/sglang/python/sglang"
          and rec.get("import_line", "").endswith(" True") and got not in (None, S2.REJ) and not probs,
          {"rc": r.returncode, "line": r.stdout.strip().splitlines()[-1:], "probs": probs[:2], "err": rec.get("error")})
    # ---- D3 / D4: the stage 3 probe's realprobe calls, as the stage 3 container runs them (PYTHONPATH = the tree)
    sm = out / "smoke"
    sm.mkdir()
    (sm / "smoke.py").write_text(SMOKE)
    r = docker_run(["-v", f"{REPO}:{REPO}:ro", "-v", f"{tree}:{tree}:ro", "-v", f"{sm}:{sm}", "-w", str(REPO),
                    "-e", f"PYTHONPATH={tree}/python", "-e", "M0E_DEVICE=cpu", "-e", "RP_DEVICE=cpu", "-e", "CUDA_VISIBLE_DEVICES=",
                    IMAGE, "python3", "-u", f"{sm}/smoke.py", str(REPO), REL, str(sm)])
    (out / "d3.log").write_text(r.stdout + r.stderr)
    s = json.loads((sm / "smoke.json").read_text()) if (sm / "smoke.json").exists() else {}
    files = s.get("files", {})
    srv = s.get("server", {})
    check("D3a m0e_probe.modules() in the image: the realprobe copy (pin 7fc77198), gate_lib and the patched admission load; "
          "sglang resolves to the tree", s.get("ok") is True and files.get("realprobe", "").endswith(f"{REL}/box/realprobe_297e54fd.py")
          and files.get("sglang", "").startswith(f"{tree}/python/sglang/")
          and files.get("admission", "").startswith(f"{tree}/python/sglang/srt/layers/moe/muse_spark_wgs/"),
          {k: s.get(k) for k in ("ok", "error")} | {"files": files})
    check("D3b publish_judge() on 297e54fd (the warm-up's first call): the explicit judge flags are accepted, Marlin, the "
          "overlap modes the module refuses are off", "server_error" not in s and srv.get("published", "").startswith("explicit")
          and srv.get("moe_runner_backend", "").lower().endswith("marlin") and srv.get("enable_two_batch_overlap") is False
          and srv.get("enable_single_batch_overlap") is False and srv.get("enable_pdmux") is False,
          {"server": srv, "error": s.get("server_error")})
    want = {"down_proj": ["torch.uint8", [32, 4096, 2048]], "gate_up_proj": ["torch.uint8", [32, 8192, 2048]]}
    tens = s.get("tensors", {})
    check("D3c official_configs / quant_config / real_post_norm / real_layer on 297e54fd: ModelOptFp4Config, the moved norm "
          "and experts classes, the warm-up's synthetic tensors copied into MuseSpark1xFp4Experts byte for byte",
          s.get("quant_config") == "ModelOptFp4Config"
          and s.get("norm") == "sglang.srt.layers.muse_spark.muse_spark_layers.MuseSpark1xRMSNormWithInputScale"
          and s.get("layer") == "sglang.srt.layers.muse_spark.muse_spark_fp4_moe.MuseSpark1xFp4Experts"
          and s.get("copied_equal") is True and s.get("post_expert_norm_is_norm") is True
          and all(tens.get(k) == v for k, v in want.items()) and s.get("ep_rank_patch") == [8, 3],
          {k: s.get(k) for k in ("quant_config", "norm", "layer", "copied_equal", "ep_rank_patch")} | {"n_tensors": len(tens)})
    v16 = s.get("v16_realprobe", {})
    check("D4 fail-first: v16's pinned realprobe.py (29f0846e) on the 297e54fd tree raises ModuleNotFoundError in "
          "real_post_norm and real_layer (the v16 pin is refused by the new base)",
          all(str(v16.get(k, "")).startswith("ModuleNotFoundError") for k in ("real_post_norm", "real_layer")), v16)
    n = sum(RESULTS)
    print(f"M0E_IMAGE_DRYRUN {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
