# Sol focused diff check, round 3

Written after `date -u`: **2026-11-04 18:46:44 UTC**.

**Verdict: OK TO RUN. No blockers found in this diff.** Sol round-2 B1, B2 and R3, and Kimi's dose-band blocker, are closed for the requested narrow decision. This is a source/CPU review, not a measurement of H200 behavior or authorization to start a VM.

All paths below are relative to `serving/m0_20261104_gate/` unless stated otherwise. **MEASURED (review)** means source comparison or execution in this review; fixture outputs are CPU controls, not real-weight kernel results.

## 1. Diff boundary and identities

**MEASURED:** recursively comparing every existing `reviewed_r2/` file with its top-level counterpart finds exactly five changed files:

- `box/gate_lib.py`: removes the scale-content digest computation, import and returned digest fields; the mutation and positions/counts are unchanged (`:159-169`).
- `box/gate_summary.py`: demotes C3 and the two K-expert nominal bands; retains finite positive K doses; adds the mechanical bias field and its prominent explanation; updates the narrow verdict and seal references (`:31-38,125-131,166-215,259-278,290-301`).
- `box/run_gate.sh`: round/seal references and the copied seal only (`:2,47-49,140`).
- `README.md` and `tests/fixtures_cpu.py`: documentation and regression controls for these changes.

New files are `PREREG_v3.md`, `PINS_v3.md5`, `MD5SUMS_v3`, and the two round-3 fixture/mode-check logs in `tests/out/`. The review snapshots themselves are archival additions. There is no other changed producer, manifest, input, defect, statistic, measurement path or resource limit. The preregistration's narrowed claims and coverage-owner row are documentation changes (`PREREG_v3.md:75-122`). No out-of-scope executable change found.

**MEASURED identities:**

| artifact | md5 |
|---|---|
| `PREREG_v3.md` | `9aa14dd2fb5c926ca5a2efcc0d444f3e` |
| `PINS_v3.md5` | `42bef0455b8837815afb8cceb15917d1` |
| `MD5SUMS_v3` | `b74438eceef4e032d8955f6969623bcc` |
| `box/gate_probe.py` | `41b7f7ba64cece5acda987cba52c1036` |
| frozen module | `36e9d2b9711455b78be3d1de0f9525e4` |
| frozen patch | `d3dc7926f67935872d8a0234ffd25c6b` |

`cmp reviewed_r2/box/gate_probe.py box/gate_probe.py` exits 0. The module and patch also pass the complete v3 pin check.

## 2. Mechanical bias viability

**MEASURED: matches the sealed definition.** `BIAS_DENSE` names exactly Q-expert, K-expert and K-expert-neg (`box/gate_summary.py:37`). For each defect, the summary takes the weakest finite absolute signed bias over all instances, compares it with the worst absolute clean block bias from both arms, and requires ratio >= 4 (`:184-198`; clean noise `:146-157`). The new conjunction requires **each** defect's dose gate and **its bias statistic's** separation (`:205`). Separation on excess, ulpmax or batch cannot substitute. Missing/nonfinite defect bias does not qualify. Positive and negative K-expert doses must be finite and strictly positive (`:166-173`); Q-expert keeps its fixed-share band.

**MEASURED independent controls:** a temporary stdlib-only driver called the actual `separation()` over all **64/64** combinations of three bias-separation flags and three dose-validity flags, with two item records, other statistics always separated, and one weak instance controlling the result. Exact R=4 qualified; R=3.99 did not. The negative K sign qualified by magnitude. Another **9/9** controls rejected missing/NaN/infinite defect bias, one for each dense defect and value. Both K signs rejected zero dose and accepted the retained dose.

**Requested realistic false-yes challenge:** I found no realistic case in this diff where the field says yes while the specified three bias separations or their gated doses fail. I do not invent one. The realistic systematic-clean-bias trap is M9h: it still reaches SUPPORTS through other statistics, but the new field correctly says **no**. A yes remains evidence only for these named fixtures, units and achieved doses, not a general absence-of-bias or deployment guarantee (`PREREG_v3.md:61-70,100-111`).

## 3. Closure and actual fixture outcomes

**MEASURED: fixture suite exit 0, `GATE_FIXTURES 67/67 OK`.** Command from the repo root, with a private temporary directory:

```bash
env TMPDIR=<unique-review-dir> OKC_SKIP_STALE_LOCK_CLEANUP=1 \
  OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun \
  .venv/bin/python -B -I serving/m0_20261104_gate/tests/fixtures_cpu.py
```

| requested check | observed result | source |
|---|---|---|
| B1: unsupported C3 hard cutoff removed | M8, absent stock dominant-flip mechanism: exit 0; M9g, far-outside rate: exit 0. C1/C2 remain gates. | `box/gate_summary.py:125-131,259-261`; fixtures `:473-475,520-523` |
| Kimi dose-band blocker | M9c3 sets **both** K signs to retained dose **0.0016990147094213333**, below the old band: SUPPORTS, exit 0. M9c4 retains infinite bias separation and is caught. These are decision controls using that retained number, not fresh real-weight execution. | fixtures `:494-503` |
| Nonzero dose retained | M9c2 sets one K-expert instance's dose to zero while leaving strong statistics: exit 1. | fixtures `:490-492` |
| Honest completion remains possible | P6 runs the actual producer/summary on CPU stand-ins: complete, reproduced, failing instances present, SUPPORTS exit 0, bias viable yes. | fixtures `:430-435` |
| R3: other-statistic success cannot bless bias | M9h: SUPPORTS exit 0, bias viable no; all three dense expert defects separate only on excess. M9i: Q-expert caught without bias, SUPPORTS exit 0, bias viable no. | fixtures `:525-550` |
| B2: reversible scale digests removed | P4c finds no prohibited input metadata in emitted records; P4d/P4e catch old raw-byte and tiny-digest shapes. | fixtures `:410-423` |

R3 is closed by explicitly withdrawing the false implication, not by adding a bias verdict gate (`PREREG_v3.md:19,55-70`). The existing reproduction and negative-verdict controls also pass; no unconditional exit-1/3 replacement was found.

## 4. Seals and scale-data reachability

**MEASURED: all exit 0**, with working directories as indicated:

```bash
# repo root
md5sum -c --quiet serving/m0_20261104_gate/PINS_v3.md5
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
# serving/m0_20261104_gate/
md5sum -c --quiet MD5SUMS_v3
# serving/m0_20261104_gate/reviewed_r2/
md5sum -c --quiet MD5SUMS_v2
```

**MEASURED source trace:** `scale_bytes_defect()` returns only expert/channel/kblock positions and doubled/halved counts (`box/gate_lib.py:168-169`). The unchanged producer retains that record plus `same_build` and output statistics (`box/gate_probe.py:301-306`), not the returned scale tensor or namespace. All three scale fixtures use this same path. No raw scale value or scale-content digest remains reachable through the current result-record schema. Counts still reveal doubling/halving categories, as explicitly allowed; they do not encode the exact scale byte. The sentinel scan is corroboration for this schema, not a general leak-detection proof for future schemas.

## 5. M9h wording judgment

**Yes, clear enough.** Immediately below the narrow verdict, the generated report says **“Bias statistic viable: no”** and **“the replacement self-test may use the signed-bias statistic only if yes”** (`box/gate_summary.py:274-275`), followed by the clean arms' signed bias (`:276-278`). The verdict itself claims only oracle disagreement and named-fixture separation at achieved dose (`:266-268`). The preregistration additionally says that when the field is no, bias is **out of the planned design**, even if SUPPORTS stands (`PREREG_v3.md:68-70`). Thus M9h's SUPPORTS is not represented as support for the bias statistic.

## Scope and cleanup

No VM/box, GPU execution, `okc`, git write, install, child agent, token access or external network was used. Network activity was limited to the fixture's local fake HTTP server. The unique work directory `/tmp/m0gate_review3_sol_VzWwOW` and only its contents were removed after checking results. Only `REVIEW3_sol.md` was written in the repository by this review. Actual H200 doses, reproduction and outcomes remain unmeasured by this review.
