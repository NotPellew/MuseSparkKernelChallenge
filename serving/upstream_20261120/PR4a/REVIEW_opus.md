# PR 4a review (Opus 5.5, independent, different vendor)

Date: 2026-11-20T10:45Z (UTC). Read-only review of commit `2efa4c4d77732c1d9e2e88ed197beb66f3c09eb7`
(`okc/muse-wgs-moe`, parent `f5cc4856ac`) and of the H200 packet in `h200/` (MD5SUMS as sealed).
Line numbers refer to the files at that commit. Nothing was built or run.

## Verdict: FIX FIRST

The port itself is correct by source reading: the device code is token-identical to G apart from removed
dead fields and offsets (section A). The blockers are in the evidence:

- the tests and the parity run use constant scales and a constant norm gain, so they cannot see several
  kinds of real defect;
- the replay soak compares only the last replay;
- T=1 timing runs with the weights hot in L2;
- three written SGLang JIT rules are not met: a required benchmark, `cache_once`, and where test oracles live.

Every fix is small. None of them changes the kernel.

## A. Port vs G: the builder's arithmetic claim holds (MEASURED by diff, CLAIMED for runtime)

I diffed G's `csrc/*.cuh` (from `serving/m0e_v2i_20261118/G/patch.diff`) against the port. Comments were
stripped, whitespace collapsed and clang-format's string splits joined. The only code differences are:

- `wgs_pipeline.cuh`: `WGS_FIXF` drops the `+ 136*16` float tail, and `MF_INTS` goes from 4096 to
  `MF_DA + 2*JMAX*16` (3200). Every accessor stays inside the new bounds: `wgs_fix`/`wgs_cnt` stay below
  `2*SLOTS*4*(FIXW+1)`, `mfl` stays below 384 + 2*88*16, and the ybuf rows stay below EMAX. The barrier
  `static_assert` is now `== extent(bars)` (12). `ue` is renamed (see N4).
- `wgs_common.cuh`: `p.nloc` becomes the literal `32`. This is exact, because G's `run()` always passed
  `LOCAL_EXPERTS` (= 32) for nloc (G `runner.py`). The dead `Params`/`Smem` fields are gone: `ss`, `ss1`,
  `ssp`, `seq`, `fseq`, `preissued*`, `dync`, `off`, `xbuf_ptr` and `unused_*`. `cnt[64]` becomes
  `cnt[32]`; it is only indexed by `lane` or `e`, both below 32. `eid` gets an explicit `alignas(4)` for
  its `char4` stores. That the removed fields had no reader is shown by all three formats compiling
  (REPORT). The `zero` field is still 0 through `Params p{}`.
- `wgs_kernel.cuh`: the dead stores to the removed fields are gone.
- Launcher: same `kDynamicSmem` formula and same grid (the SM count). Same cooperative attribute. The
  stream comes from `TVMFFIEnvGetStream` (= torch's current stream), as G used
  `getCurrentCUDAStream`. The workspace bases moved (ybuf, mfl and xA no longer sit at offsets inside
  larger buffers). All kernel addressing is relative to them, and the alignment checks cover what
  `cp.async.bulk` and the descriptors need (16 B, no swizzle).
- `runner.py` chunk loop: the same 384-token slicing and the same int32/fp32 conversions as G's `run()`.
  The same grid. `packing.py` transforms are the same code as G, and so is the scale-format rule
  (SC6 = [0x40,0x7E]; G: `prmt and sc6_exact`). The global scales go through the same
  `.to(bf16).float()`.

So with the same inputs, the same build flags (both use -O3 and neither uses fast-math; CLAIMED from
`arch.py:159-162` and G `build.py`), the same SM count and the same caller-supplied w', the kernel
should produce the same bits as G's ordinary chunk loop. G's own evidence for T >= 8192 came from its
grouped path, not this loop, which the builder states.

## B. Findings, ranked by impact

### 1. BLOCKS-PR: the Hopper tests cannot see global-scale, norm-gain, high scale-byte or split-job defects
`test/registered/kernels/ops/moe/test_muse_spark_wgs.py:74-87`, `python/sglang/test/kernels/muse_spark_wgs.py:90-152`

- **One power-of-two scale everywhere.** `gs13 = gs2 = 2^-9` for every expert. A swap of `gate_up_scale`
  and `down_scale`, or indexing either by the wrong expert, gives identical bits. Both are [32] FP32
  tensors, and `runner.py:107-117` splats `*packed[:-1]` positionally into the launcher, so a reorder of
  the `WGSWeights` fields would raise no error. With a power-of-two scale, `bf16(bf16(acc)*gs)` equals
  `bf16(acc)*gs`, so the second BF16 rounding (a Marlin-matching step) is never exercised.
- **Constant norm gain.** `norm = -0.1875` everywhere, so the gain is a constant 0.8125. The per-route
  RMS norm divides out any constant gain, and the down global scale with it; eps = 1e-8 is about
  1e-7 relative here. A kernel that ignored `normw`, read it at permuted columns, or ignored `gsB`
  would pass every bound.
- **Narrow scale bytes.** Scale bytes are drawn from 0x38..0x47 (0x40..0x47 for SC6). PRMT decode is
  therefore exercised for only two exponents. In SC6, `v = byte - 0x40` is at most 7, so the plane bits
  above bit 4 and the third 2-bit piece (`v >> 4`) are always 0 on the GPU. Real Muse Spark layers ran
  the PRMT and PRMT+SC6 builds (build names in the serving logs), with bytes up to 0x7E. The CPU test
  covers the full byte range only for pack and unpack, not for the kernel's decode.
- **No split jobs.** No case gives a local expert more than FT_T = 64 routes in one 384-token chunk.
  The isolation batch has 32 per expert and the mixed batch about 18, so the `q >= 1` job split in
  `route()` (`wgs_common.cuh:226-230`) never runs under the FP64 reference. Only parity's dense batches
  reach it, and only against G.
- **Not looser than G, but weaker.** The bounds and statistics are G's (0.130, 2.70e-3, 2^-4; same
  `block_stats`/`mixed_statistic` code), so they are no looser. G applied them to the real layer's
  weights, scales and norm, though (G `selftest.py`). The same bounds on these inputs prove much less.
  The FP64 reference itself is independent: it dequantizes the raw checkpoint tensors (test
  `raw_expert`), not the bank.

**Fix:**
- per-expert, distinct, non-power-of-two BF16-representable global scales, different for gate/up and down;
- a random BF16 w' per column;
- scale bytes drawn over the full range each format admits (LUT: include 0x00 and the subnormals;
  PRMT: 0x08..0x7E; SC6: 0x40..0x7E), with the global scale chosen to keep the outputs in range;
- one batch where a few experts get more than 64 routes per chunk, for example T=384 with all 8 slots
  local (96 per expert), checked against the FP64 reference.

### 2. WRONG-EVIDENCE: the 2,000-replay soak compares only the final replay
`h200/parity.py:73-77` (also `test_muse_spark_wgs.py:183-187`, every 25th replay)

Every replay fully rewrites `out` from the same inputs, so a race that corrupts replay k is overwritten
by replay k+1. A race that fails on 1 % of replays passes this gate with probability about 0.99. The
packet would then report "replay: 0 differing" as race evidence it does not have. The port changed the
shared-memory and workspace offsets, which can move race windows.

**Fix:** count mismatches per replay on the device. Capture `forward` followed by
`miss += (out.view(int16) != want.view(int16)).sum()` against a static `want`, and check `miss == 0`
after the 2,000 queued replays. Alternatively, capture N calls that write N output slots.

### 3. WRONG-EVIDENCE: T=1 timing reads the weights from L2
`h200/bench.py:178-188`, `make_batch` (one local route per token)

At T=1 each replay touches one expert: about 28.3 MB of packed codes and scales (`score.py:56`). That
fits in H200's ~50 MB L2 (CLAIMED, GH100 spec). 200 back-to-back replays of the same graph therefore
time a hot L2 for every arm. Serving reads 60 layers of different weights cold from HBM.

The bias can go either way. WGS loads its weights with evict-first L2 hints
(`wgs_common.cuh`, "weights stream through once"), while Marlin and Humming may stay resident. The T=1
WGS_FASTER/SLOWER verdict, which is exactly the decode point 4b would use, could therefore be wrong.
SGLang's `.claude/rules/kernel-benchmark.md` requires cold L2 (flushing, or rotating copies "to exceed
L2 several times over"), or a stated reason. T >= 8 touches 8 or more distinct experts (>= 226 MB) and
is mostly cold.

**Fix:** inside each captured graph, rotate through at least 8 distinct experts or weight shards per
timed call, for all arms alike. For example, capture 32 T=1 calls that each route to a different
expert and divide by 32. Alternatively, time with `marker.do_bench` (cold L2 by default).

### 4. WRONG-EVIDENCE: parity with G uses the same blind inputs, so it does not cover the rewired scale and norm arguments
`h200/bench.py:53-55` (used by `parity.py:37`)

Parity is the check that the port's rewritten `Params`, launcher and runner pass the same values as
G. With `gate_up_proj_weight_scale_2 = down_proj_weight_scale_2 = 2^-9` and a constant w', a
`gsA`/`gsB` swap, a wrong expert index into either, or a wrong `normw` pointer would still be
bit-identical. Because both columns of `[32, 2]` are equal, a wrong choice of the gate column
(G's `_stock_gate_global_scale`) would not show either.

I found no such defect by reading the source (section A). The run cannot confirm that, however.
Use the same input fix as in finding 1, with column 1 of `gate_up_proj_weight_scale_2` different from
column 0. The Marlin and Humming arms then also check the gate-column convention through the 2^-4
sample gate.

### 5. BLOCKS-PR: no CI microbenchmark
`add-jit-kernel` SKILL Step 5 says "Add a benchmark (required)": a `bench_*.py` under
`test/registered/kernels/benchmark/moe/`, registered for `base-b-kernel-benchmark`, using `marker`
with cold L2. The commit has none. A small `bench_muse_spark_wgs.py` at T in {1, 8, 32, 256, 1024},
PRMT format, would cover the rule.

### 6. BLOCKS-PR: the test oracle and its inverse live in the operator package
`python/sglang/kernels/ops/moe/muse_spark_wgs/reference.py:1-130`, `packing.py:272-363`

The kernels README says: "Reference/test oracles belong in `sglang.test.kernels`, not in an operator
module." The kernel-organization skill says the same. `forward_native` borrows `BaseFusedOp`'s
required-backend name, but it is not registered: there is no `KernelBackend.TORCH` spec under
`moe.muse_spark_wgs`. As an FP64 per-expert dequant it is also not a serving fallback. The inverse
unpacker (`_CODE_BIT`, `_stage_columns`, `_gate_up_order`, `_unpack_expert`, `_unpack_sc6`) is used
only by the reference and the tests.

**Fix:** move `reference.py` and the inverse into `python/sglang/test/kernels/muse_spark_wgs.py` and
drop the `forward_native` name. Alternatively, register it as the TORCH backend of the same op and say
why it exists; I recommend moving it. This also ends the tests' imports of private names
(`_unpack_expert`, `_gate_up_order`, `_forward_from_checkpoint`, `_wgs_copy`, `_scale_format`).

### 7. BLOCKS-PR: the JIT entry point does not follow the written conventions
`runner.py:50-75`, `wgs_launch.cuh:22-25`

- `@functools.cache` should be `cache_once`. The skill says: "Use `cache_once` -- **not**
  `functools.lru_cache` (incompatible with `torch.compile`)".
- The arch gate and SM count should use `sglang.kernels.arch.current_arch()` (`.cuda`, `.is_sm(9)`,
  `.num_sms`), not `torch.cuda.get_device_capability`, `get_device_properties` and
  `torch.version.hip`. The skill says to query "through `current_arch()` ... not
  `torch.cuda.get_device_*` directly".
- `RuntimeDeviceCheck(...)` should be `CHECK_CUDA(...) << ...`. The skill says older `RuntimeCheck` /
  `RuntimeDeviceCheck` code "is not a reference".

### 8. NOTE: the kernel name collides with the Triton fused-MoE kernel
`wgs_kernel.cuh:13`

`fused_moe_kernel` is also the Triton kernel in the same group
(`kernels/ops/moe/fused_moe_triton_kernels.py:313`). Nsight traces of a serving run would show two
different kernels under one name. Rename it, for example `muse_spark_wgs_kernel`, and update
`score.py:23-24` together with it.

### 9. NOTE: leftovers from removing `nloc` and other dead code
- `wgs_common.cuh:197`: `(lane < 32) ? S.wc[w][lane] : 0` is now always true.
- `wgs_common.cuh:176-179`: the bare `32` here means "local experts", next to `32` meaning warp size.
  Name it, for example `constexpr int kLocalExperts = 32` shared with the launcher.
- `wgs_kernel.cuh:17-19` and `96-98`: `griddepcontrol.wait` / `launch_dependents` are no-ops, because
  the launcher never enables PDL (the comment says so). Either enable PDL through
  `LaunchKernel::enable_pdl(is_arch_support_pdl())` and measure it, or drop both instructions.

### 10. NOTE: misleading names and comments
- `wgs_pipeline.cuh:551`: `unbiased_exp` is not an exponent. Per its own comment it is the first stage
  of the unit that holds the range's last stage; the codespell-driven rename of `ue` picked the wrong
  word. Use, for example, `last_unit_start`.
- `wgs_common.cuh:12`: SC6 "needs every byte in 0x40..0x7F", but the selection excludes 0x7F
  (`packing.py:47-49`).
- "stock" / "stock Marlin" is challenge jargon throughout (`reference.py:37-48`, the epilogue comments
  in `wgs_pipeline.cuh`). Write "the Marlin path" or "Marlin's".
- "WGS" is never expanded in the code or the PR body. Define it once.

### 11. NOTE: the host and device constants are duplicated, and the arguments are splatted positionally
`runner.py:21-27`, `107-117`

The Python sizes mirror the C++ `MF_INTS`, `WGS_FIXF` and `WGS_XROWS`. Drift fails loudly in
`TensorMatcher`, so it is safe, but exporting the sizes from the JIT module would remove the copy.
`*packed[:-1]` and `*workspace` tie the NamedTuple field order to the C++ argument order. Same-shape
fields such as the two [32] FP32 scales can swap silently (see finding 1). Pass named fields, and make
`workspace` and `local_start` keyword-only, as SGLang's style asks ("Prefer keyword arguments").

### 12. NOTE: test-admission and test-cost issues
- `test_muse_spark_wgs_cpu.py:62-67` restates the registry entry. The unit-test-admission rule names
  this a mirror test, and a maintainer will likely ask to drop it.
- `test_native_reference_on_constant_expert` (`:40-59`) uses constant codes and scales, so any
  permutation bug is invisible to it.
- `test_muse_spark_wgs.py:24`, `est_time=360`: three serial JIT builds of a ~1.7k-line wgmma kernel
  come before the FP64 references. Build them up front with `parallel_compile` in a module fixture
  (skill Step 4), and set `est_time` from the H200 `tests.log`.
- `test_negative_control_corrupted_bank` (`:257`) passes silently when the corrupted output is
  nonfinite. That case is also a detection, but assert it explicitly.

### 13. NOTE: provenance is accurate; one wording issue
- The quoted NOTICE lines for team keell0renz, vjeux and alygg77 match the upstream NOTICE copy
  (`problems/moe_w4a16/pubbase_20261102/keell/NOTICE`) word for word, and the zhebrak credit is kept
  (`wgs_pipeline.cuh`, the unit-cost comment).
- The upstream MoE file also credits Matsvei, for the CUDA-context bind helper and the cuBLASLt plan
  pins. Neither is in the port (no cuBLASLt or context-bind code), so leaving that line out is correct
  under Apache-2.0 §4(c).
- `__init__.py:2-3`: "(the LICENSE file at the root of this repository)" now reads as SGLang's LICENSE.
  Say "of that repository".
- The change list in `__init__.py:3-7` is history, which `comment-style.md` sends to git and the PR
  body. Apache §4(b) needs only a prominent change notice, so one sentence ("Modified for SGLang; see
  the PR") would do.

### 14. NOTE: PR-level asks to expect
- The op has no caller in this PR. Under "one implementation per contract" the PR must list the
  Marlin path, Humming (#51768) and the other Muse MoE paths, with time against the bound and which one
  survives. The draft has placeholders for this. Link a tracked 4b issue so the op is not dead code on
  merge.
- Raw inline PTX outside `device::...::ptx` wrappers, `int` instead of fixed-width types, and no
  `__restrict__` (skill Conventions). One sentence in the PR body on the 96-register budget heads off
  a request to rewrite it.
- The commit author is `Codex <codex@users.noreply.github.com>`. Re-author it as the person submitting;
  the contribution guide makes the uploader responsible for the content.
- `configure()` (`runner.py:76`) sets the shared-memory attribute on the current device, not on
  `device`. That is fine with one GPU per process; otherwise the launch fails loudly. `host::init_once`
  keyed by device in the launcher is the SGLang idiom.

### 15. NOTE: the benchmark routing is a best case
`h200/bench.py:66-71`

Every token gets exactly one local route, and the experts cycle uniformly, so up to 32 distinct
experts each get one token. Real EP routing gives 0 to 8 local routes per token, with skew across
experts. The verdicts are valid for this routing, but before 4b sets crossovers from them, add one
row with random top-8 routing over 256 experts.

## C. What I checked and found sound
- The kernel spec: `moe.muse_spark_wgs`, JIT, `CapabilityRequirement.cuda((9,0),(9,0))`. The group
  placement is `ops/moe/` with sources in `jit/csrc/moe/`. The registry import stays lazy. No
  `getattr`/`hasattr`, no non-ASCII, and all files are under 2k lines (largest:
  `wgs_pipeline.cuh` at 1,197).
- CI registration: `base-b-kernel-unit` on `1-gpu-large`, and CPU on `base-a-test-cpu`, with
  `__main__` entries. A CPU-only file is allowed (precedent: `kv_canary/test_utils.py`).
- The JIT arch suffix for SM90 is "a" (`arch.py:94-95`), so the wgmma build targets sm_90a.
- Packet: the 164-test count matches 3 x 53 + 5. The path markers, the per-arm Nsight launch-count
  gates, the paired A/A band, the input digests and the sampled 2^-4 contract check against WGS hold
  up. Dense parity batches at T=384/385/1024 reach EMAX and the 2-job split for every expert.
