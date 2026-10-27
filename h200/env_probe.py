#!/usr/bin/env python3
"""Environment probes for the rental (stdlib only; torch-based probes only with --section container).

  python3 h200/env_probe.py --section host      --out results/<stamp>/env_host.json [--lock-clocks]
  python3 h200/env_probe.py --section container --out results/<stamp>/env_container.json [--smoke-ncu] [--smoke-nsys]
  python3 h200/env_probe.py --merge results/<stamp>      # env_*.json + ncu_status.json -> env.json

Every probe is best-effort: failures are recorded, never fatal.
"""
from __future__ import annotations

import argparse
import glob
import importlib
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

JUDGE = {
    "gpu_name": "NVIDIA H200", "sms": 132, "l2_mb": 60, "sm_clock_mhz": 1980, "mem_clock_mhz": 3201,
    "driver": "580.159.03", "image": "lmsysorg/sglang:dev-muse-spark-open",
    "sglang_commit": "a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f", "torch": "2.14.1+cu130", "triton": "3.8.0",
    "cuda": "13.0", "flashinfer": "0.7.0.post1", "deep_gemm": "0.2.1.post1+muse", "sgl_kernel": "0.4.9",
    "tilelang": "0.1.12", "cutlass_dsl": "4.8.0",
}
SMI_FIELDS = ["name", "pci.bus_id", "driver_version", "vbios_version", "memory.total", "clocks.sm", "clocks.max.sm",
              "clocks.mem", "clocks.max.mem", "clocks.applications.graphics", "clocks.applications.memory",
              "power.limit", "power.max_limit", "persistence_mode", "ecc.mode.current", "mig.mode.current",
              "compute_mode", "temperature.gpu", "clocks_throttle_reasons.active", "pstate"]


def run(cmd, timeout=60, shell=False) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=shell)
        return {"rc": p.returncode, "out": (p.stdout + p.stderr).strip()[-4000:], "s": round(time.time() - t0, 2)}
    except FileNotFoundError:
        return {"rc": 127, "out": "not found"}
    except subprocess.TimeoutExpired:
        return {"rc": 124, "out": f"timeout {timeout}s"}
    except Exception as e:  # noqa: BLE001
        return {"rc": 1, "out": f"{type(e).__name__}: {e}"}


def smi() -> dict:
    out = {}
    r = run(["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader"])
    if r["rc"] == 0:
        vals = [v.strip() for v in r["out"].splitlines()[0].split(",")]
        out = dict(zip(SMI_FIELDS, vals))
        out["gpu_count"] = len(r["out"].splitlines())
    else:
        # some fields are unsupported on some drivers: query one by one
        for f in SMI_FIELDS:
            rr = run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader"])
            out[f] = rr["out"].splitlines()[0].strip() if rr["rc"] == 0 and rr["out"] else f"err:{rr['out'][:80]}"
    clk = run(["nvidia-smi", "-q", "-d", "CLOCK"])
    out["clock_query"] = clk["out"][-2500:]
    name = out.get("name", "")
    out["is_h200_nvl"] = "H200" in name and "NVL" in name
    out["is_h200"] = "H200" in name and "NVL" not in name  # the judge's H200 SXM; NVL has other clocks / power
    out["is_sxm_guess"] = out["is_h200"]
    out["mig_enabled"] = "enabled" in str(out.get("mig.mode.current", "")).lower()
    return out


def find_tool(name: str) -> str | None:
    env = os.environ.get(f"OKC_{name.upper()}")  # e.g. OKC_NCU: host install mounted into the container
    if env and os.access(env, os.X_OK):
        return env
    p = shutil.which(name)
    if p:
        return p
    # nsys lives in /opt/nvidia/nsight-systems/<ver>/bin/nsys (ncu in /opt/nvidia/nsight-compute/<ver>/ncu)
    cands = sorted(glob.glob(f"/usr/local/cuda*/bin/{name}")) + sorted(glob.glob(f"/opt/nvidia/nsight-*/*/{name}")) \
        + sorted(glob.glob(f"/opt/nvidia/nsight-*/*/bin/{name}")) + sorted(glob.glob(f"/opt/nvidia/nsight-*/{name}")) \
        + sorted(glob.glob(f"/usr/local/cuda*/nsight-*/{name}")) + sorted(glob.glob(f"/usr/local/cuda*/nsight-*/bin/{name}"))
    cands = [c for c in cands if os.access(c, os.X_OK)]
    return cands[-1] if cands else None


def tool_version(path: str | None) -> str | None:
    if not path:
        return None
    r = run([path, "--version"], timeout=30)
    return r["out"].splitlines()[-1].strip() if r["out"] else None


def host_section(args) -> dict:
    env = {"section": "host", "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "hostname": platform.node(), "uname": platform.uname()._asdict(), "python": sys.version.split()[0],
           "uid": os.getuid(), "cpus": os.cpu_count()}
    try:
        env["os_release"] = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', Path("/etc/os-release").read_text(), re.M))
    except Exception:  # noqa: BLE001
        pass
    try:
        mem = Path("/proc/meminfo").read_text()
        env["mem_gb"] = round(int(re.search(r"MemTotal:\s+(\d+)", mem).group(1)) / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        pass
    du = shutil.disk_usage(str(Path(__file__).resolve().parent))
    env["disk_free_gb"] = round(du.free / 2 ** 30, 1)
    cg = Path("/proc/1/cgroup").read_text(errors="ignore") if Path("/proc/1/cgroup").exists() else ""
    env["in_container"] = (Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()
                           or "docker" in cg or "kubepods" in cg)
    try:
        caps = re.search(r"CapEff:\s*([0-9a-f]+)", Path("/proc/self/status").read_text()).group(1)
        env["cap_eff"] = caps
        env["cap_sys_admin"] = bool(int(caps, 16) & (1 << 21))
    except Exception:  # noqa: BLE001
        pass
    try:
        params = Path("/proc/driver/nvidia/params").read_text()
        m = re.search(r"RmProfilingAdminOnly:\s*(\d+)", params)
        env["rm_profiling_admin_only"] = int(m.group(1)) if m else None
    except Exception as e:  # noqa: BLE001
        env["rm_profiling_admin_only"] = f"unreadable: {e}"
    env["nvidia_smi"] = smi()
    d = shutil.which("docker")
    env["docker"] = {"path": d}
    if d:
        dk = (os.environ.get("OKC_DOCKER") or "docker").split()  # setup.sh passes "sudo -n docker" when needed
        r = run(dk + ["info", "--format", "{{json .Runtimes}}"], timeout=30)
        env["docker"]["info_rc"] = r["rc"]
        env["docker"]["runtimes"] = r["out"][:500]
        env["docker"]["nvidia_runtime"] = "nvidia" in r["out"]
        r = run(dk + ["image", "inspect", JUDGE["image"], "--format", "{{.Id}} {{.Size}}"], timeout=30)
        env["docker"]["image_present"] = r["rc"] == 0
        env["docker"]["image"] = r["out"][:200]
        # the image (~60 GB unpacked) lands in docker's data root, often NOT the disk the repo is on
        r = run(dk + ["info", "--format", "{{.DockerRootDir}}"], timeout=30)
        root = r["out"].strip().splitlines()[-1] if r["rc"] == 0 and r["out"].strip() else "/var/lib/docker"
        env["docker"]["root_dir"] = root
        probe = Path(root)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            env["docker"]["root_free_gb"] = round(shutil.disk_usage(str(probe)).free / 2 ** 30, 1)
        except OSError:
            env["docker"]["root_free_gb"] = None
    for t in ("ncu", "nsys", "nvcc", "cuobjdump", "nvdisasm"):
        p = find_tool(t)
        env[t] = {"path": p, "version": tool_version(p) if t in ("ncu", "nsys", "nvcc") else None}
    if args.lock_clocks:
        env["clock_lock"] = lock_clocks()
    return env


def lock_clocks() -> dict:
    """Try to lock SM clocks to the judge's 1980 MHz (and memory to 3201). Needs root on the host."""
    res = {}
    pre = []
    if os.getuid() != 0 and shutil.which("sudo") and run(["sudo", "-n", "true"], timeout=10)["rc"] == 0:
        pre = ["sudo", "-n"]  # sudo-user VMs (e.g. Nebius ubuntu user)
    res["via_sudo"] = bool(pre)
    for name, cmd in (("persistence", ["nvidia-smi", "-pm", "1"]),
                      ("lgc", ["nvidia-smi", "-lgc", "1980,1980"]),
                      ("lmc", ["nvidia-smi", "-lmc", "3201,3201"])):
        r = run(pre + cmd, timeout=30)
        res[name] = {"rc": r["rc"], "out": r["out"][:300]}
    res["sm_locked"] = res["lgc"]["rc"] == 0 and "not" not in res["lgc"]["out"].lower()
    res["mem_locked"] = res["lmc"]["rc"] == 0 and "not" not in res["lmc"]["out"].lower()
    res["after"] = smi().get("clocks.sm")
    return res


def _ver(dist: str):
    try:
        return md.version(dist)
    except Exception:  # noqa: BLE001
        return None


def container_section(args) -> dict:
    env = host_section(argparse.Namespace(lock_clocks=False))
    env["section"] = "container"
    pk = {}
    for mod, dists in (("torch", ["torch"]), ("triton", ["triton"]), ("sglang", ["sglang"]),
                       ("flashinfer", ["flashinfer-python", "flashinfer"]), ("deep_gemm", ["deep_gemm", "deep-gemm"]),
                       ("sgl_kernel", ["sgl-kernel", "sgl_kernel"]), ("hpc", ["hpc", "hpc-ops"]),
                       ("tilelang", ["tilelang"]), ("cutlass", ["nvidia-cutlass-dsl", "cutlass"]),
                       ("cuda.bindings", ["cuda-bindings", "cuda-python"]), ("numpy", ["numpy"])):
        info = {}
        t0 = time.time()
        try:
            m = importlib.import_module(mod)
            info["import"] = True
            info["version"] = getattr(m, "__version__", None)
            info["file"] = getattr(m, "__file__", None)
        except Exception as e:  # noqa: BLE001
            info["import"] = False
            info["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        info["import_s"] = round(time.time() - t0, 2)
        for dname in dists:
            v = _ver(dname)
            if v:
                info["dist_version"] = v
                break
        pk[mod] = info
    env["packages"] = pk
    # FA3 through sgl_kernel, as the baselines use it
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache  # noqa: F401
        env["fa3"] = True
    except Exception as e:  # noqa: BLE001
        env["fa3"] = f"no: {type(e).__name__}: {str(e)[:120]}"
    # SGLang commit
    commit = None
    f = pk.get("sglang", {}).get("file")
    if f:
        p = Path(f).resolve()
        for parent in list(p.parents)[:6]:
            if (parent / ".git").exists():
                r = run(["git", "-C", str(parent), "rev-parse", "HEAD"], timeout=20)
                if r["rc"] == 0:
                    commit = r["out"].strip()
                    break
    env["sglang_commit"] = commit
    try:
        import torch
        p = torch.cuda.get_device_properties(0)
        env["torch_gpu"] = {"name": p.name, "sms": p.multi_processor_count, "mem_gb": round(p.total_memory / 2 ** 30, 1),
                            "cc": f"{p.major}.{p.minor}", "l2_mb": round(getattr(p, "L2_cache_size", 0) / 2 ** 20, 1),
                            "cuda": torch.version.cuda}
    except Exception as e:  # noqa: BLE001
        env["torch_gpu"] = {"error": str(e)[:200]}
    env["judge_mismatch"] = mismatches(env)
    if args.smoke_ncu:
        env["ncu_smoke"] = smoke_ncu(args.out)
    if args.smoke_nsys:
        env["nsys_smoke"] = smoke_nsys(args.out)
    return env


def mismatches(env) -> list[str]:
    out = []
    pk = env.get("packages", {})

    def ver(m):
        return pk.get(m, {}).get("version") or pk.get(m, {}).get("dist_version")

    for key, mod in (("torch", "torch"), ("triton", "triton"), ("flashinfer", "flashinfer"), ("deep_gemm", "deep_gemm"),
                     ("sgl_kernel", "sgl_kernel"), ("tilelang", "tilelang"), ("cutlass_dsl", "cutlass")):
        v = ver(mod)
        if v is None:
            out.append(f"{key}: missing (judge {JUDGE[key]})")
        elif str(v) != JUDGE[key]:
            out.append(f"{key}: {v} (judge {JUDGE[key]})")
    if not pk.get("hpc", {}).get("import"):
        out.append("hpc: missing")
    if env.get("fa3") is not True:
        out.append("FA3 (sgl_kernel.flash_attn): missing")
    if env.get("sglang_commit") and env["sglang_commit"] != JUDGE["sglang_commit"]:
        out.append(f"sglang commit {env['sglang_commit'][:10]} (judge {JUDGE['sglang_commit'][:10]})")
    if not pk.get("sglang", {}).get("import"):
        out.append("sglang: missing (baselines cannot run -> stand-in SGLang times)")
    g = env.get("torch_gpu", {})
    if g.get("sms") and g["sms"] != JUDGE["sms"]:
        out.append(f"SMs {g['sms']} (judge {JUDGE['sms']})")
    if g.get("l2_mb") and abs(g["l2_mb"] - JUDGE["l2_mb"]) > 1:
        out.append(f"L2 {g['l2_mb']} MB (judge {JUDGE['l2_mb']})")
    s = env.get("nvidia_smi", {})
    if s.get("name") and s["name"] != JUDGE["gpu_name"]:
        out.append(f"GPU '{s['name']}' (judge '{JUDGE['gpu_name']}')")
    if s.get("driver_version") and s["driver_version"] != JUDGE["driver"]:
        out.append(f"driver {s['driver_version']} (judge {JUDGE['driver']})")
    if not env.get("nvcc", {}).get("path"):
        out.append("nvcc: missing (load_inline candidates cannot build)")
    return out


SMOKE_PY = ("import torch; x=torch.ones(1<<22,device='cuda'); y=(x*2).sum(); torch.cuda.synchronize(); print('smoke', float(y))")


def smoke_ncu(out_path) -> dict:
    ncu = find_tool("ncu")
    if not ncu:
        return {"status": "missing"}
    # --clock-control none: ncu's default locks the GPU to BASE clock for the run and can leave it there if killed,
    # undoing setup.sh's nvidia-smi -lgc 1980 (P0 would then time at base clock)
    r = run([ncu, "--target-processes", "all", "--clock-control", "none", "--metrics",
             "gpu__time_duration.sum,dram__bytes_read.sum,launch__registers_per_thread",
             sys.executable, "-c", SMOKE_PY], timeout=300)
    out = r["out"]
    if "ERR_NVGPUCTRPERM" in out:  # ncu may print this and still exit 0: never trust the exit code
        st = "blocked"
    elif "resource was unavailable" in out or "ERR_NVGPU" in out:
        st = "blocked_dcgm"  # DCGM profiling holds the counters: `sudo dcgmi profile --pause` on the host
    elif "dram__bytes_read.sum" in out and r["rc"] == 0:
        st = "ok"
    else:
        st = "error"
    return {"status": st, "path": ncu, "version": tool_version(ncu), "rc": r["rc"], "tail": out[-1200:]}


def smoke_nsys(out_path) -> dict:
    nsys = find_tool("nsys")
    if not nsys:
        return {"status": "missing"}
    d = Path(out_path).parent if out_path else Path("/tmp")
    rep = d / "nsys_smoke"
    r = run([nsys, "profile", "-t", "cuda", "--force-overwrite", "true", "-o", str(rep), sys.executable, "-c", SMOKE_PY],
            timeout=300)
    ok = r["rc"] == 0 and any(Path(str(rep) + ext).exists() for ext in (".nsys-rep", ".qdrep"))
    return {"status": "ok" if ok else "error", "path": nsys, "version": tool_version(nsys), "rc": r["rc"],
            "tail": r["out"][-800:]}


def merge(resdir: Path) -> dict:
    if not any(resdir.glob("env_*.json")):  # no setup.sh run here (local smoke): an env.json built from nothing
        return {"caps": {}}                  # would say gpu=False and make run_all skip every GPU item
    env = {}
    for f in sorted(resdir.glob("env_*.json")):
        try:
            env[f.stem.replace("env_", "")] = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            pass
    for extra in ("ncu_status.json", "nsys_status.json", "probe_gpu.json"):
        f = resdir / extra
        if f.exists():
            try:
                env[f.stem] = json.loads(f.read_text())
            except Exception:  # noqa: BLE001
                pass
    c = env.get("container") or env.get("host") or {}
    h = env.get("host") or {}
    ncu = env.get("ncu_status") or c.get("ncu_smoke") or {}
    caps = {
        "gpu": bool((c.get("nvidia_smi") or {}).get("name")),
        "h200": bool((c.get("nvidia_smi") or {}).get("is_h200")),
        "sglang": bool(((c.get("packages") or {}).get("sglang") or {}).get("import")),
        "torch": bool(((c.get("packages") or {}).get("torch") or {}).get("import")),
        "ncu": ncu.get("status") == "ok",
        "nsys": (env.get("nsys_status") or c.get("nsys_smoke") or {}).get("status") == "ok",
        "docker": bool((h.get("docker") or {}).get("path")),
        "clock_lock": bool((h.get("clock_lock") or {}).get("sm_locked")),
        "nvcc": bool((c.get("nvcc") or {}).get("path")),
        "root": c.get("uid") == 0,
    }
    env["caps"] = caps
    env["judge"] = JUDGE
    (resdir / "env.json").write_text(json.dumps(env, indent=1, default=str))
    return env


def ncu_late(resdir: Path, wait_s: float = 300) -> int:
    """Smoke ncu once nothing else times on the GPU (first P3 experiment). Exit 0 ok, 3 missing / blocked."""
    st = resdir / "ncu_status.json"
    try:
        cur = json.loads(st.read_text()).get("status")
    except Exception:  # noqa: BLE001
        cur = None
    if cur is not None and cur != "ok" and not (resdir / "ncu_install.pid").exists():
        print(f"ncu status from setup.sh: {cur} (not re-smoked; fix the cause and `go.sh N --resume`)")
    elif cur != "ok":
        pidf = resdir / "ncu_install.pid"
        t0 = time.time()
        while pidf.exists() and not (resdir / "ncu_install.done").exists() and time.time() - t0 < wait_s:
            try:
                os.kill(int(pidf.read_text().strip() or 0), 0)
            except (OSError, ValueError):
                break  # installer gone
            print(f"waiting for the ncu install ({time.time() - t0:.0f}s)", flush=True)
            time.sleep(10)
        r = smoke_ncu(str(st))
        st.write_text(json.dumps(r, indent=1))
        cur = r["status"]
        print((r.get("tail") or "")[-600:])
    merge(resdir)
    print(f"METRIC ncu_status={cur}")
    return 0 if cur == "ok" else 3


def nsys_late(resdir: Path, wait_s: float = 240) -> int:
    """P3 experiment env.nsys_smoke (listed right before the first nsys item): setup.sh smoked nsys before its
    background install (nsys_install.pid, or the combined ncu+nsys installer) could finish. Wait for that install,
    smoke nsys again and write nsys_status.json, which overrides env_container's nsys_smoke in merge() -> caps.nsys.
    Exit 0 ok, 3 missing / broken."""
    try:
        c = json.loads((resdir / "env_container.json").read_text())
    except Exception:  # noqa: BLE001
        c = {}
    ns = resdir / "nsys_status.json"
    prev = (json.loads(ns.read_text()) if ns.exists() else (c.get("nsys_smoke") or {})).get("status")
    if prev != "ok":
        t0 = time.time()
        for pid_name, done_name in (("nsys_install.pid", "nsys_install.done"), ("ncu_install.pid", "ncu_install.done")):
            pidf = resdir / pid_name
            while pidf.exists() and not (resdir / done_name).exists() and time.time() - t0 < wait_s:
                try:
                    os.kill(int(pidf.read_text().strip() or 0), 0)
                except (OSError, ValueError):
                    break  # installer gone
                print(f"waiting for the nsys install ({time.time() - t0:.0f}s)", flush=True)
                time.sleep(10)
        r = smoke_nsys(str(ns))
        ns.write_text(json.dumps(r, indent=1))
        prev = r["status"]
        print((r.get("tail") or "")[-400:])
    merge(resdir)
    print(f"METRIC nsys_status={prev}")
    return 0 if prev == "ok" else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["host", "container"])
    ap.add_argument("--out")
    ap.add_argument("--lock-clocks", action="store_true")
    ap.add_argument("--smoke-ncu", action="store_true")
    ap.add_argument("--smoke-nsys", action="store_true")
    ap.add_argument("--merge")
    ap.add_argument("--ncu-status", help="write only the ncu smoke result to this file")
    ap.add_argument("--ncu-late", metavar="RESDIR",
                    help="P3 experiment: wait for a background ncu install, smoke it (GPU), update env.json")
    ap.add_argument("--nsys-late", metavar="RESDIR",
                    help="P3 experiment: wait for a background nsys install, smoke nsys, update env.json")
    args = ap.parse_args()
    if args.ncu_late:
        sys.exit(ncu_late(Path(args.ncu_late)))
    if args.nsys_late:
        sys.exit(nsys_late(Path(args.nsys_late)))
    if args.merge:
        env = merge(Path(args.merge))
        print("caps", json.dumps(env["caps"]))
        return
    if args.ncu_status:
        r = smoke_ncu(args.ncu_status)
        Path(args.ncu_status).write_text(json.dumps(r, indent=1))
        print("ncu", r["status"])
        return
    env = host_section(args) if args.section == "host" else container_section(args)
    js = json.dumps(env, indent=1, default=str)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(js)
    s = env.get("nvidia_smi", {})
    print(f"[env:{env['section']}] gpu={s.get('name')} driver={s.get('driver_version')} sm={s.get('clocks.sm')}/"
          f"{s.get('clocks.max.sm')} mem={s.get('clocks.mem')} ecc={s.get('ecc.mode.current')} "
          f"mig={s.get('mig.mode.current')} RmProfilingAdminOnly={env.get('rm_profiling_admin_only')} "
          f"uid={env.get('uid')} cap_sys_admin={env.get('cap_sys_admin')}")
    for t in ("ncu", "nsys", "nvcc"):
        print(f"[env:{env['section']}] {t}: {env.get(t, {}).get('path')} {env.get(t, {}).get('version') or ''}")
    if env.get("clock_lock"):
        print(f"[env:host] clock lock: sm_locked={env['clock_lock']['sm_locked']} mem_locked={env['clock_lock']['mem_locked']}"
              f" ({env['clock_lock']['lgc']['out'][:120]})")
    if env.get("docker", {}).get("path"):
        dk = env["docker"]
        print(f"[env:{env['section']}] docker: nvidia_runtime={dk.get('nvidia_runtime')} "
              f"image_present={dk.get('image_present')} data root {dk.get('root_dir')} free {dk.get('root_free_gb')} GB")
        if not dk.get("image_present") and (dk.get("root_free_gb") or 1e9) < 80:
            print(f"[env:{env['section']}] WARNING: only {dk.get('root_free_gb')} GB free under {dk.get('root_dir')}: "
                  "the judge image needs ~60 GB unpacked (+ the compressed layers while pulling)")
    s_ = env.get("nvidia_smi", {})
    if s_.get("is_h200_nvl") or s_.get("mig_enabled") or not s_.get("is_h200"):
        print(f"[env:{env['section']}] WARNING: GPU '{s_.get('name')}' MIG={s_.get('mig.mode.current')}: not the "
              "judge's whole H200 SXM -- timings are not judge-comparable")
    if env["section"] == "container":
        for k, v in env["packages"].items():
            print(f"[env:container] {k:<14} import={v.get('import')} version={v.get('version') or v.get('dist_version')}"
                  + (f" ({v.get('error')})" if not v.get("import") else ""))
        print(f"[env:container] sglang commit={env.get('sglang_commit')} fa3={env.get('fa3')}")
        print("[env:container] mismatches vs judge: " + ("; ".join(env["judge_mismatch"]) or "none"))
        for k in ("ncu_smoke", "nsys_smoke"):
            if k in env:
                print(f"[env:container] {k}: {env[k]['status']}")


if __name__ == "__main__":
    main()
