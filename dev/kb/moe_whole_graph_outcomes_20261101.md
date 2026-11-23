# MoE actual whole-graph results, queues 0815–0818

MEASURED actual H200 results, original v2 packets preserved. No accepted gain.
Full evidence and reproducible extraction:
`dev/research/problem_owners_2026-10-31/moe/whole_moe_results_v1/REPORT.md`.

| Arm | Gross OFF → arm, µs | Added latency, original paired 95% CI | Declared result |
|---|---:|---:|---|
| M1 bs1 | 45.219 → 45.696 | +1.055% [+0.626%, +1.487%] | INCONCLUSIVE |
| M4 bs128 | 185.612 → 185.854 | +0.131% [-0.288%, +0.551%] | INCONCLUSIVE |
| M3 bs128 | 185.636 → 186.222 | +0.315% [+0.122%, +0.509%] | INCONCLUSIVE |
| M2 bs128 | 185.557 → 191.551 | +3.230% [+2.747%, +3.716%] | GROSS_GRAPH_REGRESSION |

Absolute values are geometric means of six route-seed/process medians. The
original paired AB/AA log-t95 intervals and 2% multiplicative decision band are
unchanged. All AA controls pass. M1/M3 have small unfavorable intervals that do
not cross the prospective regression boundary; do not silently relabel them.
Descriptive absolute intervals and paired µs differences are in REPORT.md.

MEASURED separate nsys kernel means, OFF→arm: M1 49.932→49.943µs;
M4 160.937→161.847µs; M3 161.015→160.675µs; M2 161.030→166.247µs.
Different profile inputs/passes make these descriptive associations, not clean
finishing-time estimates or summed timing budgets. M3's opposite tiny profile
sign is a useful warning against adopting a profile-only gain.

SOURCE MODEL: M2's four-row grouping at bs128 reduces active final CTAs from
128 to32 with unchanged y bytes; the measured regression agrees with the adverse
prediction but does not isolate geometry from reduction/indexing/spill costs.
M4's actual profile has186local routes: compressing one y store and two reads
from4to2bytes saves4,571,136logical requested bytes,0.95232µs at the declared
4.8TB/s. Added gain work and dynamic spills are not measured by that model.
The same profile's19active experts imply540,033,176logical unique cold bytes
and112.507µs HBM model; that is not observed traffic or removable latency.

M1 uses warp Tensor Core `mma.sync` instead of WGMMA for N8, with identical
padded FLOPs/weight bytes; do not repeat old boilerplate calling it a scalar
FP32 GEMM. M3 reversal preserves the multiset of logical weighted ranges; any
benefit needs placement/locality effects, not improved logical work balance.
Native localSizeBytes OFF/M1=0,M2/M3=8,M4=16; raw Nsight localMemoryPerThread=0
for all. Neither is a dynamic spill-traffic measurement. All have96registers,
576threads and231168dynamic-shared bytes. No occupancy claim is inferred.

Actual cold flush is **one scalar memset plus one reduction kernel** before
each graph, not two reductions; original per-event bucket means must not be
mistaken for per-replay sums. All16profile exports and raw per-operation/queue/
gap/floor/stream lanes are retained. Unknown wait causes remain UNKNOWN;
overlapping host/device/synchronization intervals are never added to clean time.

Disposition: PARK all current implementations for adoption. Conditional REVISIT
rank: M4 live-range/resource control; M1 instruction-vs-slot-release-cadence
control; M3 neutral namespace-plumbing contrast; M2 one-group geometry contrast.
`NEXT_CAUSAL_TESTS.md` gives cheapest materially different tests and falsifiers.
No same-seal rerun, new kernel/compile, combination-as-assumed-gain or new ready
hardware packet. Any native successor requires a NEW explicit root compile
gate; local nvcc remains3/3spent,0left. No failure closes an entire direction.

Owner source/stdlib extraction verified1526MoE-related artifacts/1,637,528,770
bytes against root ARTIFACTS.sha256, zero mismatches, reproduced all original
six-block intervals and validated P4 windows and per-profile kernel CSV-vs-raw
SQLite counts/durations. Other twelve batch jobs and root independent receipt
adjudication are separate. No owner GPU/native/compiler/operations/Git work.
Raw root control: `h200/results/next_ready_20261101T0605Z_control/`; raw MoE
packets under corresponding `_jobs/`. No2000queued-versus-synced stress,
scored/integration or serving qualification follows. VM stop/HOLD remains root.
