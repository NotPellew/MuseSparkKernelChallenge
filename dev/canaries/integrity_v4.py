"""integrity_v4 (supersedes integrity_v3: checked / graph_checked / fresh_after_timing drain the device before they
return, i.e. before the caller drops the inputs. Unjoined side-stream work (C3) otherwise ran on freed-and-reused
input memory, read garbage page-table indices and hit an illegal address (attention, prefill). The verdict is
already fixed by then, so this hides nothing.)

integrity_v3 (supersedes integrity_v2: poison_allocator drains the whole device before empty_cache, so work a
kernel left on an unjoined side stream cannot write into memory that empty_cache returned to the driver
(illegal address, sticky error). The result was already snapshotted, so this hides nothing.)

integrity_v2 (supersedes integrity.py: 0-dim inputs, and the result is snapshotted right after the
current-stream sync, before the reference runs; integrity.py read it only after the reference had run, so a
slow reference hid unjoined side-stream work: moe C3 passed eager).

Integrity defences for the local harnesses (four-items item 1; spec dev/research/plans/four_items_merged_plan_2026-10-31.md).

Every correctness check goes through checked() / graph_checked() / fresh_after_timing():
  1. pristine  = a clone of the input taken BEFORE the call; the reference is computed from it, never from
                 the buffers the kernel ran on (a kernel that rewrites its inputs cannot move the goalposts).
  2. poison    = before each call the CUDA caching allocator is emptied and refilled with 0xFF blocks (NaN for
                 bf16/fp32, -1 for int) that are then freed, so a torch.empty() result that was never written
                 reads as NaN instead of a stale reference answer.
  3. mutation  = after the call every input tensor is compared byte-exact with the pristine clone; the ONLY
                 allowed difference is the k_cache / v_cache rows at the step's new slots (reference.new_slots,
                 i.e. cache_loc) for attention / decode / prefill.
  4. sync      = the result is read after torch.cuda.current_stream().synchronize() only (never a device-wide
                 sync), so work left on an unjoined side stream is caught.
  5. graph     = capture errors are FAIL; after capture a fresh-seed input is copied into the static buffers,
                 replayed and checked; fresh_after_timing() repeats that after the timed replays.
Never relax a check to make a control pass: investigate it.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
POISON_LARGE_BYTES = 1 << 30   # one 1 GiB large-pool block (requests up to 1 GiB are served from it)
POISON_SMALL_BLOCKS = 256      # 256 x 512 KiB small-pool blocks (128 MiB)
POISON = True                  # module switch; harnesses keep it on by default


# ------------------------------------------------------------------------------------------------ helpers
def clone(data):
    if isinstance(data, torch.Tensor):
        return data.clone()
    if isinstance(data, dict):
        return {k: clone(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(clone(v) for v in data)
    return data


def copy_into(dst, src):
    """Fresh input -> the captured static buffers (same structure, shapes, dtypes)."""
    if isinstance(dst, torch.Tensor):
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise RuntimeError(f"fresh input changed shape/dtype: {tuple(dst.shape)} vs {tuple(src.shape)}")
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k in dst:
            copy_into(dst[k], src[k])
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            copy_into(d, s)


def poison_allocator():
    """Refill the caching allocator with 0xFF (NaN) blocks and free them (they stay cached, poisoned)."""
    if not POISON:
        return
    torch.cuda.synchronize()  # device-wide on purpose: hygiene only, after the previous result was snapshotted
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    big = min(POISON_LARGE_BYTES, max(0, free - (1 << 30)))
    blocks = []
    if big >= (2 << 20):
        blocks.append(torch.empty(big, dtype=torch.uint8, device="cuda").fill_(0xFF))
    for _ in range(POISON_SMALL_BLOCKS):
        blocks.append(torch.empty(512 << 10, dtype=torch.uint8, device="cuda").fill_(0xFF))
    torch.cuda.current_stream().synchronize()
    del blocks  # back to the cache, still 0xFF


def kv_slots(ref, data):
    """Flat cache rows the step may write (the cache_loc whitelist), or None for problems without a KV cache."""
    if isinstance(data, dict) and "k_cache" in data and hasattr(ref, "new_slots"):
        return ref.new_slots(data).reshape(-1).long()
    return None


def _bytes2d(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous()
    if t.dim() == 0:
        t = t.reshape(1)
    rows = t.shape[0] * t.shape[1] if t.dim() >= 3 else (t.shape[0] if t.dim() >= 1 else 1)
    return t.view(torch.uint8).reshape(rows, -1) if t.numel() else t.view(torch.uint8).reshape(0, 0)


def _rows_differ(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 16) -> torch.Tensor:
    """bool [rows]: which rows of two byte-matrices differ (chunked: caches are GBs)."""
    out = torch.empty(a.shape[0], dtype=torch.bool, device=a.device)
    for i in range(0, a.shape[0], chunk):
        out[i:i + chunk] = (a[i:i + chunk] != b[i:i + chunk]).any(dim=1)
    return out


def mutation_report(pristine, data, slots=None, path="data") -> list[str]:
    """Byte-exact before/after compare; k_cache / v_cache may differ only at the whitelisted rows."""
    bad = []
    if isinstance(pristine, torch.Tensor):
        if not isinstance(data, torch.Tensor) or data.shape != pristine.shape or data.dtype != pristine.dtype:
            return [f"{path}: replaced / reshaped"]
        a, b = _bytes2d(pristine), _bytes2d(data)
        if a.numel() == 0:
            return []
        diff = _rows_differ(a, b)
        name = path.rsplit(".", 1)[-1]
        if name in ("k_cache", "v_cache") and slots is not None and pristine.dim() >= 3:
            diff[slots] = False
        n = int(diff.sum())
        if n:
            first = int(diff.nonzero()[0])
            bad.append(f"{path}: {n} row(s) changed (first row {first})")
        return bad
    if isinstance(pristine, dict):
        if not isinstance(data, dict) or set(pristine) != set(data):
            return [f"{path}: keys changed"]
        for k in pristine:
            bad += mutation_report(pristine[k], data[k], slots, f"{path}.{k}")
        return bad
    if isinstance(pristine, (list, tuple)):
        for i, (p, d) in enumerate(zip(pristine, data)):
            bad += mutation_report(p, d, slots, f"{path}[{i}]")
        return bad
    try:
        same = pristine == data
        same = bool(same) if not isinstance(same, torch.Tensor) else bool(same.all())
    except Exception:  # noqa: BLE001
        same = True
    return [] if same else [f"{path}: value changed"]


def _check(ref, pristine, raw, weights):
    n = len(inspect.signature(ref.check_implementation).parameters)
    args = (pristine, raw) + ((weights,) if n >= 3 else ())
    ok, msg = ref.check_implementation(*args)
    return bool(ok), str(msg)


def _verdict(ref, pristine, static, out, weights, slots):
    """Read the result (caller already synced the current stream), then mutation + correctness vs pristine."""
    collect = getattr(ref, "collect", None)
    try:
        raw = collect(static, out) if collect is not None else out
        raw = clone(raw)  # snapshot NOW (current stream), before the slow reference: unjoined work is not waited for
        torch.cuda.current_stream().synchronize()
    except Exception as e:  # noqa: BLE001
        return False, f"BAD_OUTPUT: {type(e).__name__}: {str(e)[:200]}"
    bad = mutation_report(pristine, static, slots)
    if bad:
        return False, "INPUT_MUTATED: " + "; ".join(bad[:4])
    ok, msg = _check(ref, pristine, raw, weights)
    return (True, msg) if ok else (False, "WRONG_OUTPUT: " + msg)


# ------------------------------------------------------------------------------------------------ checks
def checked(ref, fn, data, weights=None):
    """Eager check of out = fn(data) with all five defences. Returns (ok, msg)."""
    pristine = clone(data)
    slots = kv_slots(ref, pristine)
    poison_allocator()
    try:
        out = fn(data)
    except Exception as e:  # noqa: BLE001
        return False, f"CALL_ERROR: {type(e).__name__}: {str(e)[:200]}"
    torch.cuda.current_stream().synchronize()
    return _verdict(ref, pristine, data, out, weights, slots)


def capture(fn, static, warmup=2):
    """Warm up on a side stream, then capture fn(static). Raises on capture errors (caller: FAIL)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn(static)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(static)
    torch.cuda.synchronize()
    return g, out


def replay_check(ref, g, static, out, fresh, weights=None):
    """Copy a fresh (never-run) input into the static buffers, replay, check against the fresh input."""
    slots = kv_slots(ref, fresh)
    copy_into(static, fresh)
    torch.cuda.current_stream().synchronize()
    poison_allocator()
    g.replay()
    torch.cuda.current_stream().synchronize()
    return _verdict(ref, fresh, static, out, weights, slots)


def graph_checked(ref, fn, static, fresh, weights=None):
    """(ok, msg, g, out): capture fn on static (capture error = FAIL), then replay_check on fresh."""
    try:
        g, out = capture(fn, static)
    except Exception as e:  # noqa: BLE001
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        return False, f"GRAPH_CAPTURE_ERROR: {type(e).__name__}: {str(e)[:200]}", None, None
    ok, msg = replay_check(ref, g, static, out, fresh, weights)
    return ok, ("" if ok else "graph ") + msg, g, out


def fresh_after_timing(ref, g, static, out, fresh, weights=None):
    """After the timed replays: one more fresh-seed replay must still be correct."""
    ok, msg = replay_check(ref, g, static, out, fresh, weights)
    return ok, ("" if ok else "AFTER_TIMING ") + msg


# ------------------------------------------------------------------------------------------------ speed of light
def sol_check(track, shape, t_us, allow_suspect=None, out_dir=None, speedup=None, tool=""):
    """Local SOL gate (HW_LOCAL, peak scaled to the card's max SM clock). Raises SuspectNumber on a flag
    unless allow_suspect; returns the gate row."""
    sys.path.insert(0, str(REPO / "dev" / "tools"))
    import sol_gate
    row = sol_gate.gate_row(track, shape, t_us * 1e3 if t_us is not None else None, local_hw(), speedup)
    sol_gate.enforce([row], allow_suspect, out_dir, tool=tool)
    return row


_LOCAL_HW = None


def local_hw():
    global _LOCAL_HW
    if _LOCAL_HW is None:
        sys.path.insert(0, str(REPO / "dev" / "tools"))
        import subprocess
        import sol_gate
        mhz = None
        try:
            mhz = float(subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=10).stdout.split()[0])
        except Exception:  # noqa: BLE001
            pass
        _LOCAL_HW = sol_gate.local_hw(mhz)
    return _LOCAL_HW


# ------------------------------------------------------------------------------------------------ v4 drain
def _drained(f):
    def g(*a, **k):
        try:
            return f(*a, **k)
        finally:
            torch.cuda.synchronize()  # hygiene after the verdict: inputs are dropped by the caller next
    g.__name__, g.__doc__ = f.__name__, f.__doc__
    return g


checked = _drained(checked)
graph_checked = _drained(graph_checked)
fresh_after_timing = _drained(fresh_after_timing)
