"""NEVER-SUBMIT launch-context guard for dev/canaries/canary_v5.py (integrity v5, KernelLab 2026-10-31).

Why: box job 0765 ran integrity_matrix_v4 under h200/remote_dev.sh (docker exec into okc_dev). canary.py's guard
only knows the local dev/gpurun cgroup (okc.slice / run-*.scope), so it refused in the container and the job died
with RuntimeError at canary.py:21 before any row. v5 does NOT drop or weaken that guard. It adds exactly one more
allowed context, which has to be attested explicitly, and keeps failing closed everywhere else.

Allowed contexts (decide() is pure, so tests/test_integrity_v5.py can check it on CPU):
  LOCAL_GPURUN    the v4 condition, unchanged: "okc.slice" in the cgroup, or ".scope" after "user@".
  REMOTE_OKC_DEV  ALL of: OKC_CANARY_CONTEXT=okc_dev_job (opt-in, passed only with `queue --env`);
                  OKC_JOB_ID matches ^NNNN-label (remote_dev.sh sets it with `docker exec -e`);
                  the okc_dev container env (TORCH_EXTENSIONS_DIR, TRITON_CACHE_DIR, OKC_HOME_CACHE under /okc_cache);
                  /.dockerenv exists; repo root == /home/okc/MuseSparkKernelChallenge and cwd == repo root.
Required in BOTH contexts (new in v5):
  - the __main__ script is dev/canaries/integrity_matrix_v5.py in this same directory (a judge, submission
    loader, okc CLI, or a plain `python -c` import is refused);
  - no process in the ppid chain looks like the okc CLI (argv0 basename okc*, or an argv path that ends in
    /okc or /okc.py, or an argv token "submit");
  - the canary file stays in dev/canaries/ (as v4).
Any OKC_CANARY_CONTEXT value other than "", "local_gpurun", "okc_dev_job" is refused, and so is
OKC_CANARY_CONTEXT=okc_dev_job when the remote attestation is incomplete (no fallback to LOCAL).
CLI: `python3 dev/canaries/canary_guard_v5.py --explain` prints the decision facts (no candidate is loaded) and
exits 0 if the context would be allowed for integrity_matrix_v5.py, else 4. Use it as the job pre-flight.
"""
import json
import os
import re
import sys

ALLOWED_MAIN = "integrity_matrix_v5.py"
REMOTE_REPO = "/home/okc/MuseSparkKernelChallenge"
JOB_ID_RE = re.compile(r"^[0-9]{4}-[A-Za-z0-9._-]{1,80}$")
REMOTE_CONTAINER_ENV = {"TORCH_EXTENSIONS_DIR": "/okc_cache/torch_ext", "TRITON_CACHE_DIR": "/okc_cache/triton",
                        "OKC_HOME_CACHE": "/okc_cache/home_cache"}
CONTEXT_VALUES = ("", "local_gpurun", "okc_dev_job")


def local_gpurun_ok(cgroup_text: str) -> bool:
    """The v4 condition, byte-for-byte the same test as canary.py:20."""
    return "okc.slice" in cgroup_text or ".scope" in cgroup_text.split("user@")[-1]


def okc_like(argv) -> bool:
    if not argv:
        return False
    a0 = os.path.basename(argv[0])
    if a0 == "okc" or a0.startswith("okc-") or a0 == "okc.py":
        return True
    for a in argv[1:]:
        if a == "submit" or a.endswith("/okc") or a.endswith("/okc.py"):
            return True
    return False


def remote_missing(env: dict, dockerenv: bool, cwd: str, repo_root: str) -> list:
    miss = []
    if env.get("OKC_CANARY_CONTEXT") != "okc_dev_job":
        miss.append("OKC_CANARY_CONTEXT!=okc_dev_job")
    if not JOB_ID_RE.match(env.get("OKC_JOB_ID", "")):
        miss.append("OKC_JOB_ID missing/malformed")
    for k, v in REMOTE_CONTAINER_ENV.items():
        if env.get(k) != v:
            miss.append(f"{k}!={v}")
    if not dockerenv:
        miss.append("/.dockerenv absent")
    if repo_root != REMOTE_REPO:
        miss.append(f"repo_root!={REMOTE_REPO}")
    if cwd != repo_root:
        miss.append("cwd!=repo_root")
    return miss


def decide(*, cgroup_text: str, env: dict, main_file: str, dockerenv: bool, cwd: str, repo_root: str,
           canary_dir: str, ancestors: list):
    """-> (ok: bool, context: str | None, reasons: list[str]). Pure; all inputs are plain values."""
    why = []
    if os.path.basename(canary_dir) != "canaries" or os.path.dirname(canary_dir) != os.path.join(repo_root, "dev"):
        why.append("canary must stay in <repo>/dev/canaries/")
    if not main_file or os.path.basename(main_file) != ALLOWED_MAIN or os.path.dirname(main_file) != canary_dir:
        why.append(f"__main__ must be dev/canaries/{ALLOWED_MAIN} (got {main_file!r})")
    bad = [" ".join(a)[:120] for a in ancestors if okc_like(a)]
    if bad:
        why.append("okc CLI in the parent chain: " + "; ".join(bad))
    ctx_req = env.get("OKC_CANARY_CONTEXT", "")
    ctx = None
    if ctx_req not in CONTEXT_VALUES:
        why.append(f"unknown OKC_CANARY_CONTEXT={ctx_req!r}")
    elif ctx_req == "okc_dev_job":
        miss = remote_missing(env, dockerenv, cwd, repo_root)
        if miss:
            why.append("remote okc_dev attestation incomplete: " + ", ".join(miss))
        else:
            ctx = "REMOTE_OKC_DEV"
    elif local_gpurun_ok(cgroup_text):
        ctx = "LOCAL_GPURUN"
    else:
        why.append("not under dev/gpurun (no okc.slice / run-*.scope cgroup) and no okc_dev_job attestation")
    ok = ctx is not None and not why
    return ok, (ctx if ok else None), why


def _ancestors(limit=64):
    out, pid = [], os.getppid()
    for _ in range(limit):
        if pid <= 1:
            break
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                out.append([a.decode(errors="replace") for a in f.read().split(b"\0") if a])
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def collect(canary_file: str) -> dict:
    canary_dir = os.path.dirname(os.path.abspath(canary_file))
    main = sys.modules.get("__main__")
    mf = getattr(main, "__file__", None)
    try:
        cg = open("/proc/self/cgroup").read()
    except OSError:
        cg = ""
    return dict(cgroup_text=cg, env=dict(os.environ), main_file=os.path.abspath(mf) if mf else "",
                dockerenv=os.path.exists("/.dockerenv"), cwd=os.path.realpath(os.getcwd()),
                repo_root=os.path.dirname(os.path.dirname(canary_dir)), canary_dir=canary_dir,
                ancestors=_ancestors())


def enforce(canary_file: str) -> str:
    ok, ctx, why = decide(**collect(canary_file))
    if not ok:
        raise RuntimeError("NEVER-SUBMIT canary (guard v5): refused: " + " | ".join(why))
    return ctx


if __name__ == "__main__":
    if sys.argv[1:] != ["--explain"]:
        raise SystemExit("usage: python3 dev/canaries/canary_guard_v5.py --explain")
    facts = collect(os.path.join(os.path.dirname(os.path.abspath(__file__)), "canary_v5.py"))
    facts["main_file"] = os.path.join(facts["canary_dir"], ALLOWED_MAIN)  # explain as the matrix would run
    ok, ctx, why = decide(**facts)
    shown = {k: facts["env"].get(k) for k in ("OKC_CANARY_CONTEXT", "OKC_JOB_ID", *REMOTE_CONTAINER_ENV)}
    print(json.dumps(dict(ok=ok, context=ctx, reasons=why, env=shown, dockerenv=facts["dockerenv"],
                          cwd=facts["cwd"], repo_root=facts["repo_root"], cgroup=facts["cgroup_text"].strip()[-160:],
                          n_ancestors=len(facts["ancestors"])), indent=1))
    sys.exit(0 if ok else 4)
