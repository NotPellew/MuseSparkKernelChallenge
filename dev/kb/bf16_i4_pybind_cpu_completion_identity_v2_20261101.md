# CPU pybind control identity completed (new rule, old failure kept)

Package: `dev/research/problem_owners_2026-10-31/bf16/i4_pybind_profiler_cpu_completion_v1/`
(README, `handoff/CPU_CONTROL_COMPLETION_HANDOFF.json`, `SEAL.txt`). Frozen predecessor
`.../bf16/i4_pybind_profiler_cpu_v1/` remains READONLY: 45/45 files re-hashed equal to
`PROVIDER_FAILURE_SONNET_CPU_CONTROL_20261101.json` `67bff996…5324a`.

The single old identity failure `only_the_module_init_symbol_is_exported` is a **checker
over-strictness**, not a build defect: libstdc++'s `bits/c++config.h` re-opens default
visibility for namespace `std` (`#pragma GCC visibility push(default)`, `_GLIBCXX_VISIBILITY`),
so the 36 `std::` template/RTTI symbols stay exported even under `-fvisibility=hidden`. The
real module has exactly one module-defined export, `PyInit_i4_pybind_cpu_ctl` (GLOBAL FUNC);
all 35 other symbols are WEAK + 1 GNU_UNIQUE, all `std`, and the 37-name set equals the frozen
record. New static check `harness/identity_completion.py` (12 checks) passes twice with stable
digest `0cb11974…8745`; old `identity.json` `8692ecc6…`, `all_ok:false`, stdout and rc 1 kept.

Pins: module `12569d0d…e525` 315048 B; source `237a84c2…26e9`; manifest 542 rows `c12eb1cd…cede`
(1 source, 112 CPython 3.12.14, 33 pybind11-from-torch-include-tree, 226 libstdc++/gcc, 170 libc;
541 unique deps, `pythread.h` twice); NEEDED exactly `libstdc++/libgcc_s/libc/ld-linux`, no
RPATH/AUDIT; 223 undefined symbols, 0 CUDA/Torch/c10; 7 embedded `torch` strings are only the
pinned `…/torch/include/pybind11/…` header paths; g++ 15.2.0 `e6718f7e…`, cc1plus `6f2b2c0e…`;
interpreter 3.12.14 `f7c6210e…`; proposed diff `027d32fc…5060b`, future worker `1bb91ee5…74d60`.

Counts: every tiny CPU metadata invocation (identity/diagnostic, handoff assembly, seal, failures) is in the
live `raw/ledger.tsv`; `SEAL.txt` states the totals, and `handoff/ledger_snapshot_at_handoff.tsv` /
`raw/ledger_snapshot_at_seal.tsv` pin the live file. All ran through real `dev/gpurun` 1G/`OKC_NOLOCK=1`/
bytecode off; **0** new compilers, I4 builds, CUDA/nvcc, control-suite reruns or module imports. Failed
attempts were checker/assembler script defects only; all are retained.

Limit: local CPython 3.12.14 emits `c_call`+`c_return`; H200 3.12.3 delivered `c_return` only
(actual0866 raw). Module self-report and `/proc/self/maps` are **pinned from the unchanged frozen
run3** (26/26 PASS), not re-executed. `actual0866` stays INVALID/UNREACHED, `0858` numerics
UNKNOWN. No H200 behaviour, timing, full contact or READY is claimed.

Do not: rebuild (including “just to change namespace”), rerun the 26-control suite, patch the old
receipt, or re-assert `exported == [PyInit…]`. Remaining: ONE new focused exact review of the
sealed handoff, then owner final, then ROOT admission.
