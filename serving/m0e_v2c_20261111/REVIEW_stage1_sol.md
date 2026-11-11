# Narrow stage 1 QA re-check — Sol

**CLAIMED verdict: STAGE 1 CLEAN. Blocking items: none.** The v2b architecture-dependent policy defect is closed
for the common model/configuration and launch environment specified in this review. No new healthy-H200
load-assertion defect was found. This is a stage 1 review, not a new physical or serving qualification.

**MEASURED identity:** patch md5 `75f5bab8c5508f7b3e2645d2ce5fa42a`, 155,628 bytes; MD5SUMS md5
`26d8a9588bef4d958ca27ab34a118c3b`; patch SHA256
`80aed9bc6405861e52c239e4ea340cb0d899c8b0c1b896ae477dffc31409f8c8`.
The original packet's complete seal verifies after testing. Reference patch: `79ee7d9d931d8658f699fa49fed5a5e9`;
base: `297e54fd105e974cdf401e5b4d20253a22c16f90`.
Timestamp from `date -u` before writing: `Wed Nov 11 22:57:17 UTC 2026`.
MEASURED means executed or directly inspected; CLAIMED means inference or judgment. `P:n` means `patch.diff:n` here.

**MEASURED scope:** independent dev-job `20261111T223933-m0e-v2c-sol-recheck-df786560d83a`, finished successfully;
managed scratch removed and artifacts retained. Runner, negative controls, applied trees and independent reproductions
ran from private copies. No GPU execution, nvcc, VM, okc or original-repository Git mutation. This report is the only
repository write. Evidence **E/**:
`/home/yannic/.local/state/dev-job/jobs/20261111T223933-m0e-v2c-sol-recheck-df786560d83a/artifacts/`.

**MEASURED policy and ordering:** P:2999-3018 reads the switch, quantization group, gating, dtype, configured geometry
and global expert count. It reads no device/build fact, tensor metadata/value, runtime context or admission result.
The geometry/group globals have literal initializers, with no production reassignment found. P:2932-2934 computes
eligibility and marks the layer before P:2935 queries the local device or tries optional admission. No admission
outcome clears that mark. P:2971-2976 and P:10-11 disclose the wider refusal.

**MEASURED environment audit:** applied `python/sglang/srt/environ.py:68` reads `os.getenv(self.name)` on each
`EnvField.get()`; the new field at `:2032` is `EnvBool(True)`, with a constant default, no alias and no lazy HIP default.
The policy therefore still reads process-local environment, rather than a collectively agreed server value.
The production source contains the declaration, reads and messages for this switch, with no setter of it found.
Importing this field does not perform a device query. The model constructor stores configuration fields
(`muse_spark_fp4_moe.py:104-127`); `models/muse_spark.py:489-506,592-601` derives geometry and local expert count
from the model and configured EP width. **CLAIMED qualification:** equal, stable launch switch values and equal
model/dtype/parallel configuration give equal policy decisions; this does not enforce consistency of deliberately
different per-process environments. No remaining rank-local hardware/admission dependency was found under that contract.

**MEASURED earlier reproductions:** E/independent.py and E/independent_repros.json rerun the v2/v2b failure scenarios
through the production hook, admission structural subchecks and stock update guard, with CPU/meta device stand-ins.
Healthy, watchdog, import, local-layout, EP-context, scale-value, build and self-test outcomes all retain the same
eligible refusal; the corresponding EP1 ranks all allow updates and stock restore. Wrong expert maps, wrong norm
epsilon, unreadable serving context, TBO, SBO and PD-mux also retain the eligible refusal. A device-query exception
aborts loading after marking, rather than producing an unmarked surviving layer.

**MEASURED mixed-device reproduction:** my additional matrix replaces the fixture's constant switch stub with the
actual applied `Envs`/`EnvBool.get()`. With the same switch on, simulated SM90, SM80, SM100, ROCm and CUDA-less ranks
all refuse updates and restore identically; only SM90 admits fast. With that switch off, every case stays stock and
allows updates/restore. The supplied fail-first controls also reproduce S1-S4 failing on v2 and X1 failing on v2b;
those cases pass on v2c. Evidence: E/independent_repros.json, E/suites/fixtures_cpu.json,
E/negative/N7_fixtures_on_v2.log and E/negative/N8_fixtures_on_v2b.log.

**MEASURED admission/assertion:** my independent probe obtains 33 legitimate simulated fast admissions across EP
sizes 2, 3, 4, 8 and 16, including every EP8 rank, without the new assertion. All four structural subchecks execute;
native shape/dtype/layout checks use meta tensors, global-scale checks use real CPU values, and device/kernel work
uses stand-ins. E/identity.json and E/admission.diff show the complete executable admission AST equals 79ee7d9d's
after removing only the new ROCm rejection; self-test executable ASTs agree as well.
**CLAIMED healthy-judge conclusion:** with stable switch-on CUDA SM90 startup facts, admission's group/gating/BF16/
geometry conditions and its expert-count/EP constraints imply eligibility. Thus an ordinarily constructed healthy
H200 EP8 layer cannot trigger P:2939-2942. Its accepted real-weight numerical criteria are unchanged. The retained
`h200/results/m0e_20261111T104616Z/OPERATOR_READBACK.json:73-74` reports 20 fast admissions for the reference;
this review does not remeasure 20/20 on v2c or record a new stage 3 pass.

**MEASURED kernel identity:** own device proof IDENTICAL, 17/17 (E/suites/device_code_proof.json). Independently
byte-compared build.py, packing.py, runner.py and all five csrc files against the manifest-verified reference tree;
all agree. The load_inline dictionaries and g++ preprocessing proof reproduce the sealed record
(E/suites/compiled_input.log). CUDA SHA256
`b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`; C++ SHA256
`a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740`. No fresh SASS compilation.
Against v2b's applied tree, only the hook and environ differ (E/identity.json).

**MEASURED own runner:** exit 0, 13/13 suites, none skipped; both full base archives apply strictly and match their
14-file manifests. Checker self-test PASS, patch CLEAN, fixtures 112/112, dry run 10/10 planted defects with mixed
and self-test controls true, schema 8/8, compiled-input reproduction and device proof pass. Negative controls exit 0:
16 distinct controls ran, each exited nonzero with every required failure marker, and all 16 were caught.
E/completion_audit.json independently reconciles executed records with the script's 16 `expect_fail` calls and its
derived summary. The v2b 14-versus-15 reporting error is fixed. Evidence: E/suites/, E/negative/NEGATIVE_SUMMARY.txt.

**MEASURED live rules:** fresh unauthenticated API/llms reads are byte-identical to the builder's retained reads;
checker path, suffix, byte and line limits agree, and its nine forbidden words cover the API's five.
Downloaded data readers used Python isolated mode. Evidence: E/live_rules/.

**CLAIMED non-blocking judgment — disclosed cost:** the conservative update refusal on configured Marlin experts
on non-SM90 CUDA/ROCm and under overlap modes is acceptable for an SGLang PR with the stated restart/switch-off
escape. It trades update availability for one common safe policy. The scope is the Marlin loading hook; the stock
Blackwell TRT-LLM branch does not enter that hook. Keep this configuration-based scope and deployment-wide switch
requirement explicit; a narrower hardware-aware policy would need a genuinely common startup decision.

**MEASURED non-blocking lint qualification:** ruff check/format and isort exit 0. Codespell exits 65 for exactly the
three documented compiled-CUDA `ue` findings; clang-format exits 0 with 40 recorded warnings. LINT PASS follows the
runner's disclosed exception policy, not an entirely clean upstream pre-commit run.

**MEASURED limits:** no live server, distributed update, physical heterogeneous deployment, real-weight rerun,
performance measurement or GPU execution occurred. **CLAIMED disposition:** no stage 1 blocker remains in this
narrow re-check; unchanged-device evidence supports the existing qualification without transferring a formal stage
pass to these new patch bytes.
