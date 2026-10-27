# The single-H200 VM: exact commands

The realistic end-to-end venue is our **1×H200** (the `okc-h200` alias from
`h200/ssh_setup.sh`) running the judge's image `lmsysorg/sglang:dev-muse-spark-open`
through `h200/remote_dev.sh`. One GPU is enough because the serving track's
per-GPU shape *is* one EP8 shard — 32 local experts of 256 — and our tiny model
is built to that shape (see README.md).

Not run yet: the VM is stopped. Nothing here calls `okc serve`.

`/okc_cache` is a host mount and `TORCH_EXTENSIONS_DIR=/okc_cache/torch_ext`
(`h200/remote_dev.sh` sets both), so the tiny checkpoint and our `load_inline`
build survive a container restart: step 5's `pip install -e` is the only build,
and step 2's JIT is a no-op after the first run.
`remote_dev.sh` holds the VM's GPU run lock for the whole `run` command, which is
why the server and the client share one invocation: a backgrounded server would
otherwise keep the GPU busy after its lock was released.

```bash
# 0. VM up (starts the billing clock) and the repo synced into it
bash h200/remote_dev.sh up

# before every GPU step: a build killed mid-way leaves torch's `lock` file behind
# (FileBaton.wait only checks that the file exists), and /okc_cache persists across
# containers, so the next `load_inline` would hang forever instead of reusing the .so
bash h200/remote_dev.sh run --cpu --timeout 1m -- rm -f /okc_cache/torch_ext/*/lock

# 1. build + verify the tiny checkpoint inside the image (CPU lane, no GPU lock)
bash h200/remote_dev.sh run --cpu --timeout 10m -- \
  python serving/tools/tiny_muse/make_tiny.py --out /okc_cache/tiny-muse
bash h200/remote_dev.sh run --cpu --timeout 5m -- \
  python serving/tools/tiny_muse/verify_tiny.py /okc_cache/tiny-muse

# 2. serve it and drive it, in one GPU-locked command (~4 min)
bash h200/remote_dev.sh run --timeout 20m -- bash -lc '
  MODEL=/okc_cache/tiny-muse
  python serving/tools/tiny_muse/launch_tiny.sh > /okc_cache/tiny-serve.log 2>&1 &
  srv=$!
  for i in $(seq 180); do
    curl -sf http://127.0.0.1:30000/health_generate >/dev/null 2>&1 && break; sleep 2
  done
  python serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --max-new-tokens 220
  python serving/tools/tiny_muse/client.py --concurrency 4 --turns 3 --max-new-tokens 220
  kill $srv; wait $srv || true
  grep -iE "swa|hierarchical|cuda graph|capture|marlin|dflash|error" /okc_cache/tiny-serve.log | tail -40
'

# 3. the MoE A/B the port needs: Marlin vs ours at T = 8/32/128/256, one H200,
#    judge image, paired and cold-L2 (the problem's own battery)
bash h200/remote_dev.sh run --timeout 40m -- \
  python problems/moe_w4a16/h200_battery.py \
    --cand problems/moe_w4a16/cand_r19_fc.py --sections paired --reps 30
bash h200/remote_dev.sh run --timeout 40m -- \
  python problems/moe_w4a16/h200_battery.py \
    --cand problems/moe_w4a16/r20/cand_r20_fc.py --sections paired --reps 30

# 4. the local probe, but with the image's stack present (confirms sm90 + sgl_kernel)
bash h200/remote_dev.sh run --timeout 10m -- \
  python serving/tools/tiny_muse/local_probe.py

# 5. the patched checkout, on the tiny model (this is the real rehearsal)
bash h200/remote_dev.sh run --timeout 10m -- bash -lc '
  pip install -e serving/sglang/python --no-deps && python -c "import sglang; print(sglang.__file__)"'
bash h200/remote_dev.sh run --timeout 20m -- bash -lc '
  MODEL=/okc_cache/tiny-muse
  python serving/tools/tiny_muse/launch_tiny.sh > /okc_cache/tiny-serve-patch.log 2>&1 &
  srv=$!
  for i in $(seq 180); do
    curl -sf http://127.0.0.1:30000/health_generate >/dev/null 2>&1 && break; sleep 2
  done
  python serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --max-new-tokens 220
  python serving/tools/tiny_muse/client.py --concurrency 4 --turns 3 --max-new-tokens 220
  kill $srv; wait $srv || true
'

# 6. bring the results back and stop the VM (fetch takes a repo-relative path,
#    so copy the /okc_cache log into the repo first)
bash h200/remote_dev.sh run --cpu --timeout 2m -- \
  cp /okc_cache/tiny-serve.log h200/results/dev/tiny-serve.log
bash h200/remote_dev.sh fetch okc-h200 h200/results/dev/tiny-serve.log
bash h200/remote_dev.sh down
```

## What each step answers

| step | question | pass looks like |
|---|---|---|
| 1 | does the loader accept the checkpoint at all? | `verify_tiny: PASS` here, then a load with no `ValueError: Checkpoint weight ... is outside the Muse Spark text model` |
| 2 | does stock SGLang serve it at TP1 with the judge's flags? | `/health_generate` 200, 220 tokens per turn at c=1 and c=4, `grep` shows the graph capture and the SWA decision |
| 3 | how much does our MoE kernel win over Marlin at the per-GPU verify shapes? | paired ratios per shape; the numbers this port is estimated from |
| 4 | does the image's stack change any of the local findings? | `sgl_kernel`/`flashinfer` present, the Triton ops still run |
| 5 | does **our patch** load, capture and serve? | same 220-token turns, plus the patch's own startup self-test line |

## Gaps this venue cannot close

* **EP8 wiring** (`_expert_map`, the `-1` off-rank slots, `is_ep=True` inside
  Marlin, the EP all-reduce): needs 8 GPUs. Close it in the kernel-level test
  described in `../PORT_PLAN_moe.md` §7 (simulated `expert_map`, one GPU) and
  then on the node.
* **The real drafter and the real scheduler**: the first `okc serve check`
  (c=16 → T=128) is the only place they run together. From Nov 5 there are 3
  a day; the first two are also the full-model measurement, so the plan treats
  them as a scarce resource, not as a smoke test.
* **The 816B weight load and JIT inside 90 min**: only the node can time that.
