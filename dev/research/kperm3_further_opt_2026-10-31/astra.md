# Independent KPERM3 further optimization — Astra

Recorded after `date -u`: **2026-10-31 14:54:44 UTC**. Independent blind lane;
no Opus, KernelLab report, mailbox, broad aggregator, other agent or prior-memory
conclusions consulted. This is mechanism research, not a release audit. Only
this report, its seal and `astra_scratch/` are owned by this lane.

**Yes: KPERM3 has further plausible optimization space. The strongest new
mechanism is to make scale reuse consecutive by transposing packed code words
and changing WGMMA descriptor order. This does not need another activation
layout.** A second opportunity is to produce KPERM3-ordered activations once in
the existing post-pooler norm producer. A third is to perform weight decode
while awaiting activation readiness. None has a measured H200 speedup.

CPU and local sm_120 ALU proofs passed. They establish layout/decode identities,
not Hopper synchronization, reduction-order equivalence, serving quality, or
end-to-end acceleration. Every time below is **CLAIMED analytical floor or
explicit sensitivity example**. There was **no timing run** in this lane.

## Evidence boundary and source pins

The supplied seals matched before source exploration and before/after tests:

```
BRIEF.md       d1b5609cb756389f3b4dfdc7819f9bbe
INPUTS.md5     dd9f117a334983606f740f95cbeed9b9
make_kperm3.py df0a2f6eeb01ca4795c40e2942400ead
kperm3_ast.py  f28fe042b04428143654b286db7aeda8
check_cpu.py   3a8b3f4e562c5257795f06fa9dbdd547
fx_decode.py   c20b8c56eceff59e46dae4451c90b9ad
make_kperm3_v3.py fa9475e6f1562258c1d116dd550b90da
FIXTURE_cand_stack10rnx3w_kperm3.py c2c6c567c2a95e7c38cb21add83c87fc
```

Paths for the last six are exactly those in INPUTS.md5. The complete fixture was
parsed as data, never imported. Only named packer helpers, the CUDA string,
three CUDA ALU functions and the scale-guard function were extracted/executed.
No candidate generated or promoted. Additional permitted context: root/decode
TASK.md and AGENTS.md, serving/PORT_PLAN_moe.md, dev/gpurun and
h200/spec/RUN_TEMPLATE.md. No public-web facts/code were needed. The generator
attributes the existing KPERM3 design to alygg77/okc-muse-spark-kernels @
6cae49a, Apache-2.0; that is supplied-source attribution, not a newly verified
upstream license/revision. All new mechanisms below were derived independently.

Source anchors below refer to the **pinned fixture**, abbreviated F:

- F:5854–5878: DQ7 decompression and bit positions; F:9374–9519: packers.
- F:8075–8100: one weight bulk copy per stage; F:8103–8145: activation producer,
  xready/doneAs waits and global proxy fence.
- F:8159–8221: KPERM3 gather, four 32-bit loads per output uint4, publication.
- F:8229–8267: phase-A BF16 boundaries/SwiGLU and intermediate placement.
- F:8335–8437: consumer stage, BW_F then BX_F, code/scale loads, decode,
  descriptor progression and release ownership.
- F:7925–7927: GS=2 default; comment attributes GS=4 serialization to the
  96-register wide-N variants. This comment is a source claim, not our measurement.
- F:9251–9256: exact scale guard; F:14165–14252: relevant norm/route producers.

## What the present layout already does

Let a physical K position in a 256-column stage be
`p=16*(4*l+j)+8*q+2*t+e`, with `l,j,t in [0,3]` and `q,e in [0,1]`.
KPERM3 maps it to logical column

```
k(p) = 16*(4*t+j) + 4*l + 2*q + e.
```

Thus each lane's two output rows use the same scale pair at a fixed j for all
four l groups. The stage has four distinct scale pairs per lane, not one pair
for the entire stage. The stored scale area is unchanged in size; KPERM3 saves
repeated load/build instructions, not the number of original scale bytes.
The existing gather already has fully covered word sets: fewer load instructions
must not be called fewer HBM bytes.

The coupled phase-A output row permutation is necessary because phase B reads
the permuted intermediate. Leaving it out is numerically wrong; our negative
tests reject that mutant. An output-row permutation must move gate AND up
together, before their elementwise product.

## Ranked mechanisms and causal tests

### 1. Consecutive scale reuse with a code-word transpose

**Mechanism.** Keep KPERM3's logical K map, activation layout, scale plane and
gate/up row order. Change only the code-plane order from
`[l][warp][lane][j]` to `[j][warp][lane][l]`. Execute j outermost, l innermost.
One uint4 now contains the four code words that use the same scale pair. Build
that pair once; consume it four times consecutively. WGMMA uses the original
B descriptor offset `(4*l+j)*16`, rather than consecutive offsets in this
new execution order. No new B buffer or activation permutation is required.

**Proof.** If temporal position is `p'=16*(4*j+l)+c`, select original B position
`16*(4*l+j)+c`. Then original `k` at that position equals
`16*(4*t+j)+4*l+2*q+e`, exactly the corresponding reordered code. The full
256-position equality was checked. The code transpose is also byte-identical
to packing that temporal permutation directly, with an unchanged scale plane.
Both GEMMs retain the ORIGINAL phase-A output row order and xB representation.
See `accounting.json`: `code_word_only_transpose_exact_bytes`,
`descriptor_reorder_equivalent_all_columns`, and
`original_phaseA_rows_and_xB_retained_identity`.

**Why potentially faster.** Arithmetic reuse already exists in KPERM3; this
proposal does not honestly promise another fourfold scale-build reduction.
It shortens the live intervals of decoded scale pairs and makes reuse explicit.
Four prebuilt pairs across a stage become one current pair plus still-needed
raw scale words. Peak saving is compiler-dependent: raw scale words occupy
registers too, so do not automatically count three saved registers. A possible
payoff is escaping WGMMA register-allocation serialization or permitting a
larger commit group in a SEPARATE follow-up arm. Weight loads remain uint4.

**Costs moved.** Descriptor offsets become nonmonotone within a stage; descriptor
construction/scheduling, instruction-cache behavior and B shared-memory access
may offset the live-range benefit. K summation order changes. Same packed
weight bytes, same scale bytes, same activation bytes, same MMA count.

**MEASURED support and contrary evidence.** CPU bit/scale coverage passes for
1,048,576 elements. Local GPU reordered ALU fragments equal current KPERM3
and the independent reference bitwise. But the standalone local decode compiled
to **38 registers vs 36** for baseline, both without spills (`compile.log`).
That is not evidence of lower whole-kernel pressure; the standalone loop
unrolling differs and has no WGMMA/af pipeline. It is a reason to demand the
real Hopper compiler/resource result before forecasting a gain.

**Causal arm/falsifier.** A = current KPERM3; B = code-plane transpose +
descriptor reorder, same GS=2, same NTT. Fix everything else. Inspect actual
SASS live-register allocation/spills and WGMMA serialization, then clean graph
timing with A/A. If no limiting live range/serialization changes and no timing
improvement, this implementation has no supporting performance evidence. Do
not combine it with GS=4 initially. Only after the first comparison, compare
B/GS2 versus B/GS4 to isolate whether headroom enabled amortized commit/wait.

**Microseconds.** Zero change to the HBM/compute floors below. Let H be exposed
register/commit stall time of baseline on the critical path; potential saving
is at most H, minus new descriptor/shared-access cost. A sensitivity example,
not a measured prediction: saving 0.02 µs per critical stage over 32 stages
would be 0.64 µs. If H is zero, expected benefit from this mechanism is zero.

**Correctness/portability.** Lossless one-layout repack; no change to scale
guard, exact fallback, router, TP boundary or BF16 epilogues. Floating-point
accumulation order DOES change, so full-model outcomes must be compared to A/A;
fragment identity alone is insufficient. Both phases need the descriptor
change. Preserve all slot lifetimes and fences.

### 2. Produce the permuted activation once, then gather with uint4 loads

**Mechanism.** In the existing producer AFTER the completed BF16 pooler output,
TP reduction and norm computation, store `x_perm[t,p]=x[t,k(p)]`. Use it as the
single MoE input representation on the accepted WGS path. Then `wgs_gather`
does one contiguous 128-bit load per lane, rather than four scalar loads.
Expert routing still duplicates rows into the stage-major xA layout as today.
No additional permutation kernel or persistent second copy is proposed.

F:14199–14208 and F:14245–14252 already have representation-selecting stores;
they are the architectural insertion point, **not** authorization to repurpose
the existing fp16/non-WGS PERMUTED branch. The new WGS representation must remain
BF16. Route selection and the small-T FP32 router remain unchanged.

**MEASURED support.** The GPU gather test covers all 65,536 uint16 bit patterns,
including signed zero and nonfinite encodings; ordinary KPERM3 gather equals
prepermuted-source vector gather bitwise. Disassembly of this isolated sm_120
fixture gives four `LDG.E` versus one `LDG.E.128`, both with one `STG.E.128`:
`alu_proof.sass:246–294` vs `23–53`. This is an instruction-count observation,
not a bandwidth measurement or Hopper prediction.

**Costs moved.** The producer now pays scatter/index/permutation cost once per
token, instead of each routed row paying four loads. Stores may become less
well coalesced or require a register exchange. Let R be local routed rows and
T input rows. There are 16 stage-warps per 4096-element row, so the source-level
load reduction is `48*R` warp load instructions; no load byte reduction. If a
new kernel is introduced, its launch and 16,384*T read/write bytes must be
charged; that version is deliberately not the initial proposal.

**Causal arm/falsifier.** Measure the producer AND gather together, with A/A,
same outputs and same routes. Include single-route and duplicate-route cases.
Reject an alleged benefit that measures only the gather. If producer overhead
exceeds the gather reduction, the relocation loses for that case. A second
control can prepermute outside the timed microkernel solely to measure the
gather ceiling; that number is explicitly NOT a serving/candidate gain.

**Microseconds.** Same gather traffic floor, 0.0034133 µs per routed row using
the TASK bandwidth. Example: R=256 accounts for 0.8738 µs of ideal read+write
traffic, all still present. If baseline exposed gather issue cost were 0.8 µs
and the producer added 0.2 µs, even eliminating all that issue cost would cap
the net gain at 0.6 µs. Those two costs are hypotheses to measure, not data.

**Correctness/portability.** Compute the norm in its original ordering and
perform the permutation only at final BF16 storage; permute channel gains
consistently if loads are reordered. Never compute norms on TP partials.
The fallback path consumes its original representation; prepare-time backend
selection must choose the producer representation consistently, with no
timed input-value branch or host sync. No extra MoE weight layout is needed.

### 3. Decode the first weight group before waiting for activation readiness

**Mechanism.** Today F:8358 waits BW_F, F:8364 waits BX_F, then F:8371 onwards
loads codes/scales and builds BF16 fragments. Once BW_F completes, that first
weight group depends on no activation values. Place its weight load and first
GS fragments between BW_F and BX_F; wait BX_F before issuing WGMMA. Leave the
later weight-slot release and activation-slot lifetime unchanged.

This is especially plausible for phase B, where x producer waits for
`doneAs[j,st]` while the weight stream is independent (F:8133–8136). KPERM3
reduces scale work, but does not eliminate remaining DQ7+multiply work that
could overlap that wait. No arithmetic or layout change is needed.

**Costs moved.** Pure overlap: same instructions/bytes, potentially longer af
live intervals across a wait, altered scheduling and a possible register cost.
At GS=2, two fragments alone occupy eight 32-bit registers; they already exist
later, but their liveness now starts earlier. Do not predecode a whole stage
and silently consume the register budget.

**Proof boundary.** Source data-dependence argument only; no Hopper test was run.
Generic read-after-BW visibility obligations are identical to the original
weight loads. Keep every required proxy fence, all publication/release order,
and the BX wait before any WGMMA use. Do not infer formal fence removal from
this proposal. This changes neither MMA order nor BF16 boundaries.

**Causal arm/falsifier.** Same layout/GS/order; move only first-group preparation.
Measure exposed BX_F wait separately in an instrumented pass. If BX_F is already
ready after BW_F on the critical path, the overlap opportunity is zero. A
diagnostic extra activation-producer delay can demonstrate causal overlap, but
must never be counted as production speedup. Real routing and A/A decide.

**Microseconds.** With critical stages s, improvement is bounded by
`sum_s min(D_first_s, W_X_s)` minus register/scheduling penalties. A scripted
sensitivity example in accounting.json uses 32 stages, D_first=0.025 µs and
W_X=0.1 µs, yielding a ceiling of 0.8 µs. These are deliberately assumed inputs;
no observation here establishes them. This is the smallest code change and a
reasonable first H200 falsifier if root prefers it to the rank-1 layout test.

### 4. A two-group reuse layout as an ALU-versus-gather causal control

**Mechanism.** An intermediate permutation exposes a continuum between natural
K and KPERM3. For the same `p=16*(4*l+j)+8*q+2*t+e`, use

```
k_half = 128*(l>>1) + 64*(t&1) + 16*j
         + 8*(l&1) + 4*q + 2*(t>>1) + e.
```

Its scale block is `8*(l>>1)+4*(t&1)+j`; the scale is reused across two l groups.
Store scales `[l_hi][warp][g][t_low][j][h]`. Each source scale byte still appears
once; t_hi lanes share the relevant scale pair. Gather can use two uint2 loads
and assemble `(a.x,b.x,a.y,b.y)` instead of four scalar loads. The full gate/up
row order and downstream K map must be coupled to this layout.

**MEASURED.** All 256-column mappings, 1,048,576 packed values/scales and all
accepted scale/code combinations pass CPU/GPU tests. Local SASS contains two
`LDG.E.64`, one `STG.E.128` (`alu_proof.sass:92–150`). However its gather uses
18 registers vs KPERM3's 14; its ALU decoder uses 40 vs 36. This is a deliberately
lower-ranked control, not an unqualified recommendation.

**Costs moved and microseconds.** Packed bytes unchanged; ideally two scale
loads/eight distinct scale pairs per lane/stage instead of one/four. The extra
four scale-pair builds recur across weight units, whereas activation gathering
is done only once per routed row. For a small number of routed rows per expert,
this is probably the wrong trade. It has zero positive bandwidth-floor delta.
Its benefit ceiling is the measured gather improvement minus additional
consumer scale/decode time. Reusing the rank-2 hypothetical 0.8 µs issue budget
would give at most 0.4 µs from halving issue count only under a linear model,
before any scale/address cost. No positive net estimate is justified yet.

**Causal arm/falsifier.** Hold routing and all stage counts fixed; compare full
gather+consumer, profile both. If consumer work rises and gather does not pay
for it, reject this implementation. This control is useful even if it loses:
it distinguishes scale-decode pressure from gather pressure. No shape table
fitting or nearby-shape discontinuity is proposed.

## Floors and limits: what these ideas cannot claim to remove

Scripted in `accounting.json`, from TASK.md's 4.8 TB/s and 989 TFLOP/s convention.
These are **CLAIMED ideal model floors**, not local or H200 measured times:

| Quantity | Derived amount / ideal time |
|---|---:|
| One expert, w13+w2, H=I=4096 | 50,331,648 FP4 elements |
| Codes + one FP8 scale per 16 elements | 28,311,552 bytes; 5.89824 µs cold HBM |
| One 256x256 stage across all four WGs | 36,864 bytes; 0.00768 µs aggregate HBM |
| Both GEMMs per padded token per expert | 0.1017829 µs ideal BF16 tensor math |
| One gathered 4096-element BF16 row | 8,192 bytes read + 8,192 written; 0.0034133 µs |

For one job per distinct expert e, an optimistic tensor floor sums
`0.1017829 * padded_token_count[e]`; HBM and compute floors are combined with
max, not summed. Expert/job splitting can reread weights; cached weights may
move service to L2; activation TMA rereads are not included in the simple
weight-only floor. The stage HBM number is aggregate bandwidth accounting, not
a single CTA's latency. None of the top three proposals reduces compulsory
weight bytes or total dot products. Whole-layer gain is further limited by
MoE's share and TP/EP communication; no standalone ratio implies decode rank.

Source instruction arithmetic, not a compiler count: DQ7 is described as
7 ALU + 2 IMAD per eight weights; four BF16 pair multiplies remain per word.
Across 16 words, 208 such operations plus four two-instruction scale builds
give roughly 216 scalar instructions/lane/stage before loads/MMA/control.
This is why removing eight scale-build operations by doubling scale storage
is not automatically attractive: FP16/BF16-expanded scale storage adds
3,145,728 bytes/expert, **0.65536 µs** at the same HBM ceiling. Full BF16
weight storage expands traffic by **3.5556x**. A prepare-time dequantized BF16
weight bank is excluded under the retained-NVFP4 precision requirement; that
ratio is a traffic counterfactual, not a candidate suggestion. An exact wider
encoding of scale metadata alone must still preserve the original values and
pay its serving-memory/traffic cost, with no second MoE representation retained.

Moving block scales outside an entire dot product is generally impossible:
`sum_k x_k*c_k*s_k != s*sum_k x_k*c_k` when s_k varies. KPERM3 equalizes a
lane's scale across l, but t lanes still use different scale blocks inside
one MMA reduction. The tiny counterexample in accounting.json gives 3 versus
2. A separate per-block accumulation would add reductions/accumulator state;
this is not a free HMUL deletion. This argument closes only that algebraic
shortcut, not all future decode algorithms.

## Tests actually performed and their limits

All receipts are in `astra_scratch/`; commands were run from repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  dev/research/kperm3_further_opt_2026-10-31/astra_scratch/proofs.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OKC_MEM=8G dev/gpurun \
  .venv/bin/python dev/research/kperm3_further_opt_2026-10-31/astra_scratch/gpu_proof.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  dev/research/kperm3_further_opt_2026-10-31/astra_scratch/accounting.py
```

Scripts refuse to overwrite key receipts. Reproduce in a fresh copy of the
scratch directory under this research directory with the same parent paths,
or have root allocate a new appropriately wired research location. Do not
rerun them over sealed receipts. There was one GPU invocation and one nvcc
compilation; no GPU timing, WGMMA, cooperative launch, TMA or H200 access.

**MEASURED CPU** (`cpu_results.json`, `cpu_r2.log`): three layouts each cover
1,048,576 code/scale pairs exactly once; packed size 589,824 bytes per 256x4096
unit. New-layout scale-address mutants mismatch 779,960 and 1,023,616 elements.
All omitted-gate/up-row-permutation mutants fail. Rounded intermediate values
are bit-identical under permutation. The subsequent FP64 down-sums differ by
at most 7.275957614183426e-12 because addition order differs.

The first CPU attempt (`cpu.log`) failed an overstrong bitwise comparison of
those FP64 down-sums. The research assertion was corrected to check exact
rounded-intermediate permutation plus a tight FP64 sum tolerance. That failed
attempt is preserved; it is not hidden or evidence of full-GEMM bit identity.

**MEASURED GPU** (`gpu_results.json`, `gpu.log`): NVIDIA RTX 5070 Ti, sm_120;
three layouts each produce 1,048,576 logical BF16 weights exactly equal to
independent `E2M1(code)*E4M3(scale)*2^-62`. All **1,904** accepted signed-code /
scale combinations occur. Every logical output digest is
`0f73a45cff56ae300b11fcd2f8d0ac58`. All gather variants and producer-handoff
equivalence pass over all 65,536 uint16 patterns.

Exact generated CUDA: `alu_proof.cu`, md5
`46446b64b7317275cf1d52c6c7f9e9f2`; exact loaded library: `alu_proof.so`, md5
`37d89eacd5dc8ccb064b3dadae381351`. Compilation flags/command are in
gpu_results.json. `compile.log` and `alu_proof.sass` expose the actual isolated
build. Register counts and load-width observations apply ONLY to this build.
The scalar-loop test is not a reproduction of production scheduling.

**MEASURED guard** (`accounting.json`): extracted original guard accepts exactly
119 byte values 0x08..0x7e and rejects 137 others. No guard expansion is proposed.
The exact fallback is required unchanged but was not executed by this lane.

The mandatory dev/gpurun wrapper emitted stale external build-lock cleanup
permission errors before the job; the job nevertheless completed. No attempt
was made to repair those directories/helpers. The receipt retains these lines.

Missing: Hopper compile/resource result for the actual WGMMA pipeline, shared
memory/descriptor hardware test, queued replay races, full MoE numerical outcome
rates, fallback runtime, realistic TP/EP integration and any timing. No speedup
or serving qualification is inferred from the local proofs.

## Smallest next H200 falsifier and handoff

`astra_scratch/H200_REQUEST.md` specifies root's next independent causal test:
isolated current KPERM3 versus code-word transpose at GS=2, NTT=1/2/4; A/A,
balanced independent process blocks, clock gates, fresh results, warm-up,
2,000 queued replays, clean graph timing and separate both-arm nsys plus an
internal wait ledger. **Proposed total cap 900 s**, no retries. Compile the
actual Hopper schedule first; do not time the supplied full candidate fixture.
An alternative minimal first test is early decode before BX_F, held separate.

This is a sealed experiment request, **not an implemented/reviewed release**.
The command's root-owned driver/prereg/result variables are explicit future
prerequisites, not claims of runnable tooling. Root must construct/review the
release under its existing authorization; this lane requests no fresh GO and
does not submit, queue, SSH, alter the VM, commit, push or message external parties.

Suggested root KB dispositions after blind comparison: rank 1/2/3 = REVISIT
pending causal H200 evidence; rank 4 = diagnostic control; whole-dot scale
factoring = do-not-use under arbitrary block scales, by the stated algebraic
counterexample. No KB file was changed because this lane owns only its report
and scratch. Original input seals are rechecked at closure; any mismatch is a
STOP_SOURCE_DRIFT, never permission to follow newer shared sources.

Closure `date -u`: **2026-10-31 14:59:45 UTC**. All six primary inputs, brief,
input manifest and initially hashed context files still match. All research
Python files parse. `astra_scratch/ARTIFACTS.md5` seals the proofs, raw receipts,
generated/loaded ALU build and H200 request. The separate `astra.md.md5` seals
this report before handoff/comparison.
