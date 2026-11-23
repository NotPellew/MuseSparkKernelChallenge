# I4 contact: runtime-metadata producer normalization (v6 / M256 v2)

Status: prospective source only. No H200 run, no native build, no timing, no READY. The CPU
proof is `dev/research/problem_owners_2026-10-31/bf16/i4_runtime_metadata_delta_v1`.

## The defect, measured

The bf16 I4 contact chain produced `torch_version=torch.__version__` in `worker.native_body`
(v5 `worker.py:355`, M256 v1 `worker.py:455`) and validated it with
`all(type(r[k]) is str and r[k] for k in ('torch_version', 'cuda_version'))`
(v5 `contract.py:202-204`, M256 v1 `contract.py:370-371`).

Under the installed Torch 2.14.1+cu130 the producer expression returns
`torch.torch_version.TorchVersion`. The owner's measured
`i4_actual0870_schema_intake_v1/TYPE_BOUNDARY_PROOF.json` records `strict_str: false`,
`isinstance_str: true`, and the matching `torch/torch_version.py` (sha
`321797843af8af43b49833bf11ac73eef60b9741d15abf219d07223e0c7842e2`) defines that class as
`class TorchVersion(str)`. So the strict gate rejects the real object **after** all 13 checker
cells already returned ok/finite on the H200; the actual0870 record is
`INVALID` at `ValueError: runtime metadata` and stays that way.

The recorded JSON cannot show this: serialization carries only `"2.14.1+cu130"`, so
`validate_recorded_evidence` passes on the saved file and fails only on the in-memory object.
That asymmetry is why a replay of the recorded receipt cannot reproduce the failure.

## The move

One line per packet, at the producer only:

    torch_version=str(torch.__version__)

The validator is untouched. It still rejects a `str` subclass, an empty string, `None`, a
number, `bytes`, and a non-H200 device. No `isinstance` loosening, no device bypass, no fake
contact, no kernel/weight/precision/packing/cap change.

Two prospective packets exist because the exact M256 copy carries the identical bug:

| packet | predecessor | scope | caps |
|---|---|---|---|
| `i4_candidate_contact_v6` | v5, manifest `f22f89a4…` | single-slot contact | 300/480/120/600 s, 0 new I4 builds, existing `a26f9487…` |
| `i4_m256_candidate_contact_v2` | v1, manifest `cf8e03ea…` | dual-slot M128/M256 contact | 300/480/120/600 s, one original dual build only if ROOT admits it |

`PINS.json` for M256 v2 is byte-identical to v1: the same 14 critical pins. For v6 the table is
the v5 table minus one path: v5 pinned `dev/research/problem_owners_2026-10-31/COMMON.md` as
launch-critical, and that file has since been edited by policy, so the pin is stale by prose
alone. v6 follows the M256 convention: `AGENTS.md` and `COMMON.md` are provenance-only snapshots
in `POLICY_PROVENANCE.json`, and 54 launch-critical pins keep their exact v5 hashes. No source
identity was reset.

## What the CPU proof shows

* the real producer statement, extracted by AST from each packet's own worker, executed against
  a stub torch: the v5/v1 form yields a `TorchVersion` and both strict validators raise
  `ValueError: runtime metadata`; the v6/v2 form yields exact `str` and the recorded receipt
  passes;
* `json.dumps` of the subclass and of its `str()` are byte-identical, so the recorded file
  cannot distinguish them;
* empty/null/numeric/bytes version and wrong/empty device are still rejected (7 controls);
* the M256 arm is a declared prefix test only: recorded single-slot JSON plus its own scope and
  the two declared graph counts. Normalized, it passes the metadata gate and stops at the
  honestly missing dual field `weight_order`. Wrong scope and the v1 graph counts are rejected,
  so the prefix is not a loosened validator;
* the 13 checker-true cells of the actual0870 record stay recorded as facts while the run
  outcome stays `INVALID`.

## Do not retry

* Do not "fix" this by relaxing the validator to `isinstance`, by dropping the field, or by
  re-labelling actual0870 — the run failed for a real type mismatch; the record is honest.
* Do not re-run the unchanged v5 (`f22f89a4…`) or M256 v1 (`cf8e03ea…`) identities: both
  deterministically hit the same metadata gate under the declared Torch runtime.
* Do not pin mutable policy prose as launch-critical again: it invalidates a sealed packet on
  an edit that cannot change a kernel.

## REVISIT

A future contact packet should keep generated metadata normalized at the producer and keep the
strict `type(...) is str` gate. If a future Torch changes `torch.__version__` to plain `str`,
the normalization is a no-op and the packets stay valid.
