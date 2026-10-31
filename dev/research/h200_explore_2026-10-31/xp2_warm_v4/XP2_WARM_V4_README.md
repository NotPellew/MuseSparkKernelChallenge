# XP2 warm-only v4: minimal finalization repair

Root,2026-10-31 after live16:43:48UTC clock check. New immutable release candidate, not self-approved; no v2/v3/v4 graph-route CUDA warm has run. The pinned v2 kernel and numerical diagnostic screen are unchanged. No timing, profiler, P4, PAIR verdict, serving integration or full-timing release is added.

Scope remains one MINB=2 build plus the same v2 warm payload. Keep660s total,45s cleanup reserve,120s build/480s warm maxima clipped by one shared budget,14m queue timeout, one attempt/no retry. Actual raw child bounds depend on ordinary userspace signal delivery, not interception of SIGKILL or blocked kernel I/O.

Fixes to the independently reviewed v3 release:

- One monotonic origin is taken at main entry before argument/output setup, initial closure and helper import; the inherited Attempt deadline is bound to that same origin.
- A catchable signal is checked after a child step returns, before accepting it or proceeding.
- Final closure/publication is followed by signal/deadline settlement. Intended OK receipts are rewritten INVALID after a signal/deadline crossing during the first write; final signal and deadline state are recorded. This does not claim removal of the instruction-sized race after the last check and terminal publication.
- The eight warm cell keys are compared to the exact NB{1,2,4,8}/{short,long} set, matching previous prose. No warm timing value is read or quoted.

All original v3 files/manifest, v2 closure and reviewed xp1_warm_v2 containment helper remain pinned unchanged. Final mapping identity is still sampled canonical path/dev:inode plus before/after path hashes, not a mapped-memory hash. The same exact224numerical/32graph receipts and static/build gates apply. The numerical threshold is a diagnostic screen, not a worst-case proof. Full XP2 timing remains HOLD separately.

CPU tests exercise actual old/new launcher CLIs with pinned fake build/warm payloads, real catchable signals during final closure/receipt writing, injected publication/setup clock delays, wrong-cell keys and matched valid controls. Adapted original30CPU tests cover real process-tree containment and receipt negatives. CPU mocks do not qualify any production CUDA route.

Only after a NEW exact independent release review, root inside okc_dev/exclusive queue supplies a reviewed literal seal and fresh output:
`python3 dev/research/h200_explore_2026-10-31/xp2_warm_v4/xp2_warm_launcher.py --seal <reviewed literal MD5SUMS digest> --out <fresh result directory>`.
Exit0 only XP2 WARM_V4 OK; exit3 INVALID. Root retains price/start/readback/exclusive queue/stop. No fresh GO question is needed inside standing reviewed-weekend terms.
