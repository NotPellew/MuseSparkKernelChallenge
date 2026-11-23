# Actual 0875 recipe diagnosis and the retained-binary M128/M256 contact v3 (2026-11-02)

Author: direct Sonnet 5.5 (effort high) implementation completion. Source-only, CPU/stdlib/static ELF
only: no torch/native/candidate import, no compiler, no GPU/H200/network/git. **Nothing here is an
H200 result, READY, timing or admission.** M256 one build grant stays CONSUMED at 0875, not reset.

## Six-line header
1. MEASURED Inputs: 0875 CALL vs RETURN request (differ only in `extra_ldflags`: `['-lcuda']` ->
   `['-lcuda'] + 9 standard Torch/CUDA flags`), 19/19 checker facts ok (14 eligible, 5 BOARD
   non-eligible), prepare 219.716 s, 2 captures / 4 replays, retained SO 4a9fc41212cb119c9f5aa0374020f200138b323b0fb173cc0fb14b3a96db1640
   (1,724,408 B), payload 4d4341b9..., Ninja `ldflags` == `-shared` + RETURN flags. No performance metrics.
2. Binding Bottleneck: exact metadata/recipe-boundary mismatch (aliased mutable request list), not GPU physics.
3. Causal Prediction: one receipt/loader boundary change (snapshot the incoming request, stop building the
   exact I4 module); no numerical or traffic gain claimed.
4. marginal_k Transition-Shape & Dispatch Check: M128/M256, M127/M257 fallbacks and the tiny router are the
   inherited 19 cells unchanged; not a new measurement.
5. Legality & Portability Check: TASK/BF16 rounding/FP32 tiny router/full unforced default prepare/fallbacks intact.
6. Local preflight.py Receipt: native source/ABI unchanged; no new compile; static ELF facts only
   (ELF64 DYN x86-64, `PyInit_i4_m128_m256_cxx20_4d4341b93ce7cfe4`, NEEDED libcuda.so.1 + libc10/torch/cudart,
   no RPATH); driver SASS unauthenticated.

## Diagnosis (`bf16/i4_actual0875_recipe_diagnosis_v2`, 5 payloads, sealed)
* Earliest differing field: `extra_ldflags` (`list[str]`, `load_inline` default `None`). Every other request
  key, the module name and the payload hash are equal.
* Mutability: the candidate passes a fresh list literal; the v2 contact wrapper stored `kwargs.get(
  'extra_ldflags')` by reference (AST: zero copy calls) and its guard compared the live request to
  `LOADER_RECIPE` before the call; the local `_prepare_ldflags` appends to the supplied list in place and
  returns it (call site `extra_ldflags or []` keeps a non-empty list as the same object). The final
  validator compared the mutated list with the pre-call recipe -> `ValueError: exact original load_inline recipe`.
* Not an unapproved build: the build that actually ran (cache `build.ninja`) used exactly the RETURN flags;
  `-fPIC -std=c++20 -std=c++20` and the three `-O3/-std=c++20/--generate-code` flags equal the call.
* Real-evidence replay: feeding the REAL 0875 worker receipt to the unchanged sealed v2 `validate_result`
  with ONE edit (artifact request := recipe) returns True -> the recipe comparison was the only rejection.
* **Honesty:** the Torch function is the LOCAL judge copy (`.venv-judge`, file sha 9230d798...); the H200
  framework source was never logged. Local reproduction is not H200 source authentication.
  Earlier abbreviation `...a84a20` is the 0875 `worker.json` hash ending, not a binary identity.
* v1 `check.py` (sha 41eaf697...) untouched; 8 negative controls reject unknown flags, dropped flags,
  replaced incoming flag, extra/changed keys, swapped events.

## Successor (`bf16/i4_m256_candidate_contact_v3` + `..._release_v3`, ZERO new I4 builds)
* Worker = sealed v2 worker except `loader_observers`, `native_body`, new `reuse_exact_dual_so` and 3 imports
  (re-derived at every launch by `contract.derived_from_v2`, which also keeps `str(torch.__version__)`).
* Only the exact original I4 `load_inline` (name + payload hash + no positional args + exact key set +
  exact incoming recipe) is answered by a private copy of the retained SO (hash/size checked before and
  after copy, `/proc/self/maps` check later, cache dir must contain only that file). The framework builder
  is never reached for it (AST proof); other module names forward untouched, once.
* Incoming request = deep snapshot, must equal `LOADER_RECIPE`; framework effective linkage is a pinned
  ORIGIN fact (`ORIGIN_EFFECTIVE_LDFLAGS`), not a second accepted recipe; no whitelist, no LIB waiver.
* Pins: the unchanged 14 + 9 origin files (SO, build.ninja, cuda.cu, main.cpp, loaders.jsonl,
  host_artifacts.json, worker.json, host_receipt.json, permanent claim) = 23; AGENTS.md/COMMON.md provenance-only.
* New action `EXACT_EXISTING_DUAL_SO_NO_BUILD`, scope `...EXISTING_SO_NO_BUILD`, semantic key, output prefix
  `bf16_i4_m256_candidate_contact_v3_`, existing durable ledger with one NEW key, no ONCE reset.
* Manifests: packet `d56e88f6dae34466c3a2019d34f6ddb5d52af58a829e791fedf62d4fc1d3fe71`, release
  `ef09dc6cb43e8e6da9cda63b7982e2c6b730a7d505972fbe623883ba18889e5e`, 112 staged rows.
* Proof (`bf16/i4_m256_retained_recipe_delta_v2`): 63/63 CPU controls (5 clean-tree contract/namespace/claim/tamper, 15 origin-join,
  7 worker-derivation, 2 entry, 17 worker-behaviour, 3 static AST/identity, 14 validator controls on the real
  0875 receipt with a SYNTHETIC v3 artifact block). Harness failures along the way (recorded, fixed, not
  claims): `BF` vs `BF16` NameError in derived contract; `python -I` hides the script dir for the entry
  subprocess; a `torch` substring heuristic and an over-broad `a84a20` grep in E1/S3.

## Not claimed / pending
H200 execution, M256 numerics, any CONTACT_PASS, timing, serving, READY, native admission. Fresh runtime
map/context/resources/numerics are required from the future run. Still pending: ONE focused independent exact
test review + owner final, then ROOT admission. This remains the observer-limited missing-data contact; the
untraced-prepare change is a separate author's lane and is not bundled. Original BOARD JIT/compiler counts
remain UNKNOWN. Reproduce: `prove.py pack|prove|seal` under `dev/gpurun` (OKC_NOLOCK=1, MAX_JOBS=1).
