# Independent Code Review: Speculative System & Serving Measurement Jobs

**Reviewer:** Gemini (Review Sub-Agent for Team NotPellew)  
**Date:** 2026-10-28  
**Scope:** Speculative jobs in [`h200/spec/pending_system.txt`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/pending_system.txt):
- `s-e4-graph-nodes` (`h200/spec/e4-graph-memset-nodes/`)
- `s-e18-clock-power` (`h200/spec/e18-clock-power/`)
- `s-e3-nsys-gaps` (`h200/spec/e3-nsys-gaps/`)
- `s-e15-stock-determinism` (`h200/spec/e15-serve-determinism/`)
- `s-e13-serve-kernels` (`h200/spec/e13-serve-kernels/`)

**Target Environment:** PREEMPTIBLE H200 dev box (Nebius, SM 90a, hourly billing), container `okc_dev` (`lmsysorg/sglang:dev-muse-spark-open`), invoked via `h200/devbox_fill.sh` -> `h200/remote_dev.sh queue`.

---

## 1. Executive Summary & Per-Job Verdicts

All five jobs represent well-scoped, valuable speculative measurements that strictly adhere to OKC rules (no submissions, no cross-call caching tricks, no git touches, isolated outputs). None of the jobs exceed their queue timeouts.

However, **there are 0 BLOCKERS, 6 SHOULD-FIX issues, and 4 NITs**. Most notably:
1. **Safety:** E15 and E13 launch long-lived background SGLang servers with `setsid`. If `cleanup` detects leftover GPU processes, it warns but does not force-kill them (`pkill -9`), which would block the VM's 20-minute idle shutdown and run up cloud bills. Additionally, the watchdog kills only with `SIGTERM` (ignoring hung processes), and E18 detaches `nvidia-smi` into a new session (`start_new_session=True`), risking daemon leaks if Python is SIGKILLed.
2. **Correctness:** E4 has a tensor-slicing bug where `dsts = [empty(...) for _ in NODES]` produces only 3 tensors, so the 4-node benchmark runs 3 operations while dividing by 3 in slope calculation, distorting the slope by 33%. E18 overwrites `nvidia-smi_{mode}.csv` when running the second candidate (`vjeux`), destroying `ours`'s raw trace. E3 computes span as `(last_start + dur) - first_start`, which understates span if earlier concurrent/overlapping kernels end later.

### Per-Job Verdicts

| Job Label | Job Name | Verdict | Primary Reason |
|---|---|---|---|
| `s-e4-graph-nodes` | E4 Memset Nodes | **QUEUE AFTER FIXES** | Multi-node tensor list length bug (`len=3` vs `n=4`) corrupts slope calculation. |
| `s-e18-clock-power` | E18 Clock & Power | **QUEUE AFTER FIXES** | `nvidia-smi` CSV file overwritten on second role; `start_new_session=True` creates orphan leak risk on SIGKILL. |
| `s-e3-nsys-gaps` | E3 nsys Gaps | **QUEUE AFTER FIXES** | Graph span calculation assumes start-order equals completion-order. |
| `s-e15-stock-determinism` | E15 Serve Determinism | **QUEUE AFTER FIXES** | Cleanup trap warns on leaked GPU compute processes without force-killing them (`pkill -9`); watchdog lacks SIGKILL escalation. |
| `s-e13-serve-kernels` | E13 Serve Kernels | **QUEUE AFTER FIXES** | Same cleanup/watchdog process leak risks as E15; lack of pre-flight server cleanup if previous run died. |

---

## 2. Findings Table

| ID | File:Line | Severity | Summary | Concrete Fix |
|---|---|---|---|---|
| **F-01** | [`e4_graph_nodes.py:249`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e4-graph-memset-nodes/e4_graph_nodes.py#L249) | **SHOULD-FIX** | `dsts = [torch.empty(...) for _ in NODES]` creates 3 tensors because `NODES=(1, 2, 4)` has 3 elements. At `n=4`, `dsts[:4]` has only 3 tensors, so only 3 nodes execute while `n=4` is logged. Slope `doc["per_node_us"]` is computed as `(t3 - t1) / 3`, underestimating true 4-node slope by ~33%. | Change to: `dsts = [torch.empty(size, dtype=torch.uint8, device="cuda") for _ in range(max(NODES))]`. |
| **F-02** | [`e18_clock_power.py:145`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e18-clock-power/e18_clock_power.py#L145) | **SHOULD-FIX** | `csv = out_dir / f"nvidia-smi_{mode}.csv"` does not include candidate label (`ours` / `vjeux`). When `run.sh` runs `ours` then `vjeux`, the `vjeux` run overwrites `ours`'s CSV samples on disk. | Change signature of `measure` to take `label: str` and use: `csv = out_dir / f"nvidia-smi_{label}_{mode}.csv"`. |
| **F-03** | [`e18_clock_power.py:73`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e18-clock-power/e18_clock_power.py#L73) | **SHOULD-FIX** | `Sampler.start()` uses `start_new_session=True` under the false assumption that it prevents outliving the job. In reality, `setsid()` detaches `nvidia-smi` from the process group; if python is killed with SIGKILL (e.g. queue timeout), `nvidia-smi -lms 100` is orphaned and continues sampling indefinitely. | Remove `start_new_session=True` so `nvidia-smi` stays in the process group, or use `preexec_fn` with `prctl(PR_SET_PDEATHSIG, SIGTERM)`. |
| **F-04** | [`e15-serve-determinism/run.sh:45-56`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e15-serve-determinism/run.sh#L45-L56)<br>[`e13-serve-kernels/run.sh:45-56`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e13-serve-kernels/run.sh#L45-L56) | **SHOULD-FIX** | In `cleanup()`, `check_leftovers` detects if a GPU compute process is still holding GPU memory, but only echoes a warning and exits. If SGLang worker processes survive `kill -TERM -- "-$SRV"`, they remain active on the GPU, directly blocking the VM's 20-minute idle shutdown. | In `cleanup()`, if `check_leftovers` detects leftover processes, forcefully execute `pkill -9 -f 'sglang|launch_tiny'` and verify GPU memory is freed before exiting. |
| **F-05** | [`e15-serve-determinism/run.sh:66-69`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e15-serve-determinism/run.sh#L66-L69)<br>[`e13-serve-kernels/run.sh:70-73`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e13-serve-kernels/run.sh#L70-L73) | **SHOULD-FIX** | Background watchdog subshell `( sleep "$HARD_S"; kill -TERM -- "-$SRV" ) &` only sends `SIGTERM`. If the server is hung in CUDA or deadlocked, it ignores `SIGTERM` and stays alive. Also, `kill "$WATCH"` in cleanup terminates the subshell but leaves `sleep "$HARD_S"` orphaned. | Update watchdog to escalate: `( sleep "$HARD_S"; kill -TERM -- "-$SRV" 2>/dev/null; sleep 5; kill -KILL -- "-$SRV" 2>/dev/null ) &`. In cleanup: `kill -TERM -- "-$WATCH" 2>/dev/null` or kill child sleep. |
| **F-06** | [`e3_gaps.py:98`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e3-nsys-gaps/e3_gaps.py#L98) | **SHOULD-FIX** | Span calculation `span = (rep[-1]["start"] + rep[-1]["dur"]) - rep[0]["start"]` assumes the kernel that starts last is also the one that finishes last. Because `rep` is sorted strictly by `start`, any earlier concurrent or longer kernel ending after `rep[-1]` causes span underestimation. | Use exact time bounds as in `ncu_summary.py`: `span = max(e["start"] + e["dur"] for e in rep) - min(e["start"] for e in rep)`. |
| **F-07** | [`e15-serve-determinism/run.sh:41`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e15-serve-determinism/run.sh#L41)<br>[`e13-serve-kernels/run.sh:41`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e13-serve-kernels/run.sh#L41) | **NIT** | Pre-flight check warns if a server is already running (`check_leftovers || echo WARNING`), but proceeds to launch a new server, leading to port collision (`bind: Address already in use`). | Add pre-flight cleanup before starting the server: `pkill -9 -f 'sglang|launch_tiny' 2>/dev/null \|\| true; sleep 1`. |
| **F-08** | [`e4_graph_nodes.py:251`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e4-graph-memset-nodes/e4_graph_nodes.py#L251) | **NIT** | `torch_fill_kernel` is defined in `methods` and included in `slopes` tuple at line 307, but omitted from the list in step 2 (line 251). It is silently missing from the per-node cost output. | Add `"torch_fill_kernel"` to the tuple in line 251. |
| **F-09** | [`e4-graph-memset-nodes/README.md:9`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e4-graph-memset-nodes/README.md#L9)<br>[`e4_graph_nodes.py:344`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e4-graph-memset-nodes/e4_graph_nodes.py#L344) | **NIT** | README specifies output filename as `e4_graph.json`, but Python script writes `e4_nodes.json`. | Align filenames: update README to `e4_nodes.json` or script to `e4_graph.json`. |
| **F-10** | [`e13-serve-kernels/run.sh:160`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/e13-serve-kernels/run.sh#L160) | **NIT** | Concurrency summary rows are read via `sorted(out.glob("summary_c*.json"))`, which sorts alphabetically (`c1, c16, c32, c4`). | Sort rows by numeric concurrency: `rows.sort(key=lambda x: x[0])` before printing. |

---

## 3. Detailed Review by Area

### 3.1 Safety & Process Lifecycle
The primary financial risk on the preemptible H200 dev box is a leaked process. The VM's internal shutdown check (`/usr/local/sbin/okc-idle-check`) checks:
```bash
nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q . && exit 0
```
If **any** GPU compute process is running, the internal 20-minute timer will **never** shut the machine down. The external watchdog on the user's host (`h200/devbox_watchdog.sh`) allows a 90-minute leak grace period (`WATCHDOG_LEAK_MIN=90`), meaning a single orphaned SGLang server will bill for at least 1.5 hours of H200 time ($4–$5/hr).

- **E4 (Memset Nodes):** Completely safe. Single Python process, runs in ~25 s, cleans up GPU context on exit.
- **E18 (Clock & Power):** Starts `nvidia-smi` in background. Because it uses `start_new_session=True`, `nvidia-smi` is detached from the process group. If Python is killed abruptly (SIGKILL from queue timeout), `nvidia-smi` continues running. While `nvidia-smi` is not a compute app (so it won't prevent idle shutdown), running orphaned processes wastes CPU and pollutes disk logs. Fix: remove `start_new_session=True`.
- **E3 (nsys Gaps):** Synchronous execution through `h200/nsys.sh`. No daemon processes. Gracefully skips if `nsys` is missing.
- **E15 & E13 (Serving SGLang Servers):**
  - Both scripts start the server in a new session (`setsid env ... bash "$LAUNCHER" > "$OUT/server.log" 2>&1 &`) and assign `SRV=$!`.
  - In `cleanup()`, `kill -TERM -- "-$SRV"` sends SIGTERM to the process group, followed by `sleep 0.5` loops and `kill -KILL -- "-$SRV"`.
  - **Issue F-04:** If worker processes fail to terminate, `check_leftovers` detects them and prints `[e15] WARNING: a python process still holds GPU memory`, but exits without killing them! Adding `pkill -9 -f 'sglang|launch_tiny'` guarantees termination.
  - **Issue F-05:** Watchdog subshell only sends `kill -TERM`. If the server is locked in CUDA driver deadlock, SIGTERM is ignored. Watchdog must escalate to SIGKILL.

### 3.2 Correctness of Measurements
- **Replay & Timing Methodology:**
  - E4 and E18 properly invoke `rc.Timer` with 256 MB cold-L2 read flush and 300 µs spin gate. Replay overhead ($2 \times \text{one} - \text{two}$) is subtracted cleanly.
  - E4's burst timing (64 replays amortized over one event pair) effectively defeats driver CUDA event delta quantization (~2.048 µs) for steady-state sub-microsecond measurements.
  - E18 correctly isolates `prepare()` into separate processes (`ours` vs `vjeux`), avoiding the >100 GiB prepare state memory collision.
- **E15 Verification:**
  - Uses `temperature: 0.0`, `top_p: 1.0`, `ignore_eos: True`, `max_new_tokens: 220`. This is strictly greedy sampling.
  - Prompts are seeded and grown deterministically using `growth = max(8, args.max_new_tokens)` (fixed growth independent of model response).
  - Prompts are hashed (`prompt_sha1`), and `do_compare` verifies SHA1 equality before comparing tokens.
- **E13 Verification:**
  - SGLang `/start_profile` endpoint is called with `activities: ["GPU"]`, `num_steps: 30`, `output_dir`.
  - As noted in the README caveat, with stock SGLang (no drafter), decode batch equals concurrency $c$ ($1, 4, 16, 32$), not $8c$. This is properly documented and accurate for a single GPU.
  - Chrome traces (`.trace.json.gz`) are read, filtered by category (`kernel`, `gpu_memcpy`, `gpu_memset`), and aggregated by kernel name.
- **E3 Verification:**
  - Correctly relies on `_replica_flush` as the delimiter between replays.
  - Fix needed on span calculation (F-06).

### 3.3 Container Compatibility & Prerequisites
- **Extra Sync:** As explicitly documented in [`pending_system.txt`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/spec/pending_system.txt), `devbox_fill.sh` only syncs `h200/spec/`. Therefore, the operator must execute the prerequisite sync:
  ```bash
  bash h200/remote_dev.sh sync okc-h200p h200/vjeux_cmp h200/replica_core.py h200/profile_one.py h200/nsys.sh \
       h200/ncu_summary.py problems/decode_layer serving/tools/tiny_muse
  ```
- **Checkpoint Prerequisite:** E15 and E13 require `/okc_cache/tiny-muse`. If missing, the server fails fast and exits cleanly. The checkpoint must be built beforehand via CPU lane:
  ```bash
  bash h200/remote_dev.sh run --cpu --timeout 10m -- python serving/tools/tiny_muse/make_tiny.py --out /okc_cache/tiny-muse
  ```
- **Syntax & Dependencies:** All scripts pass `py_compile` and `bash -n`. No unsupported packages are imported.

---

## 4. Concrete Code Fixes

### Fix for E4 (`e4_graph_nodes.py`)
```diff
--- a/h200/spec/e4-graph-memset-nodes/e4_graph_nodes.py
+++ b/h200/spec/e4-graph-memset-nodes/e4_graph_nodes.py
@@ -246,8 +246,8 @@ def main(argv=None) -> int:
     # --- 2. N nodes of the same kind (per-node slope)
     for size in NODE_SIZES:
-        dsts = [torch.empty(size, dtype=torch.uint8, device="cuda") for _ in NODES]
-        for name in ("memset_node", "memcpy_node", "torch_copy", "triton_zero_kernel"):
+        dsts = [torch.empty(size, dtype=torch.uint8, device="cuda") for _ in range(max(NODES))]
+        for name in ("memset_node", "memcpy_node", "torch_copy", "triton_zero_kernel", "torch_fill_kernel"):
             fn = methods.get(name)
             if fn is None:
                 continue
```

### Fix for E18 (`e18_clock_power.py`)
```diff
--- a/h200/spec/e18-clock-power/e18_clock_power.py
+++ b/h200/spec/e18-clock-power/e18_clock_power.py
@@ -73,3 +73,3 @@ class Sampler:
             ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits",
              "-lms", str(self.interval_ms)],
-            stdout=self.fh, stderr=subprocess.STDOUT, start_new_session=True)
+            stdout=self.fh, stderr=subprocess.STDOUT)
@@ -144,3 +144,3 @@
-def measure(g, timer, torch, mode: str, seconds: float, out_dir: Path, sample_ms: int) -> dict:
-    csv = out_dir / f"nvidia-smi_{mode}.csv"
+def measure(g, timer, torch, mode: str, seconds: float, out_dir: Path, sample_ms: int, label: str) -> dict:
+    csv = out_dir / f"nvidia-smi_{label}_{mode}.csv"
@@ -223,3 +223,3 @@
-            res = measure(g, timer, torch, mode, secs, out, args.sample_ms)
+            res = measure(g, timer, torch, mode, secs, out, args.sample_ms, doc["label"])
```

### Fix for E3 (`e3_gaps.py`)
```diff
--- a/h200/spec/e3-nsys-gaps/e3_gaps.py
+++ b/h200/spec/e3-nsys-gaps/e3_gaps.py
@@ -98,3 +98,3 @@ def analyse(events: list[dict]) -> dict:
-        span = (rep[-1]["start"] + rep[-1]["dur"]) - rep[0]["start"]
+        span = max(e["start"] + e["dur"] for e in rep) - min(e["start"] for e in rep)
         busy = sum(e["dur"] for e in rep)
```

### Fix for E15 & E13 (`run.sh`)
```diff
--- a/h200/spec/e15-serve-determinism/run.sh
+++ b/h200/spec/e15-serve-determinism/run.sh
@@ -53,3 +53,7 @@ cleanup() {
   wait 2>/dev/null
-  check_leftovers || rc=1
+  if ! check_leftovers; then
+    echo "[e15] FORCE CLEANUP: killing leftover sglang/launch_tiny processes"
+    pkill -9 -f 'sglang|launch_tiny' 2>/dev/null || true
+    sleep 1; check_leftovers || rc=1
+  fi
   exit "$rc"
@@ -67,3 +71,4 @@
 ( sleep "$HARD_S"
   echo "[e15] WATCHDOG: ${HARD_S}s elapsed, killing server group $SRV" >&2
-  kill -TERM -- "-$SRV" 2>/dev/null ) &
+  kill -TERM -- "-$SRV" 2>/dev/null
+  sleep 5; kill -KILL -- "-$SRV" 2>/dev/null ) &
```
*(Apply equivalent cleanup and watchdog enhancements to `h200/spec/e13-serve-kernels/run.sh`)*.
