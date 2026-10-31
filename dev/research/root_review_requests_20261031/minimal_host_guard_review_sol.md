# Independent minimal host guard source review

Review time: 2026-10-31 20:24 UTC. Scope: ONLY the two named Python sources, read-only source inspection and bounded stdlib AST/predicate probes. No Docker, host service, network, queue, compiler or GPU action executed. Reviewer did not author or modify production sources.

## Decision

**HOLD canary qualification; conditional CLEAR host adapter source.** One concrete false-success defect must be repaired before the canary receipt qualifies the real packet. No other blocking source finding within the expressly trusted-root, drained-queue, independent VM-stop-fuse operational envelope.

Reviewed bytes:

- `h200/batches/testfirst_guard_canary_20261031.py`: md5 `3512482d9be5736563bcc5bdc7e06e34`; sha256 `bd3a378434be9692ba8fdbfe77f6c1765083aff4a484e4e351ec19b8198c6a73`.
- `h200/batches/testfirst_host_packet_20261031.py`: md5 `e1d13ce297c303cc70e10fda8fbfb305`; sha256 `3780da5ef095c70e02b2a38055f24f4085e213743704eb8395c6ec93ab5b16e7`.

## Blocking finding

**P1 — Canary accepts init survival as proof of escaped-payload survival.** `testfirst_guard_canary_20261031.py:72` records every container PID, including the original `sleep infinity` init. After killing the docker-exec client, line 90 accepts ANY recorded survivor and line 91 sets `exec_client_dead_while_container_children_live=True`. Thus a run in which both payload processes disappear with client death but init remains passes this boundary and can later emit PASS when the timer kills init. That does not establish the required detached/TERM-resistant child-survival test. Lines 68–71 also count init and may sample a transient intermediate fork, so process count alone does not identify the doublefork grandchild.

Cheapest proof (executed as a bounded stdlib-only predicate probe): recorded IDs `{101: init, 102: payload, 103: escaped}`; after client death, only `{101: init}`. The exact line-90 `any` predicate returns True. This is MEASURED predicate behavior, not a Docker runtime observation.

Minimal fix direction: capture container-init identity before starting the payload; identify the detached grandchild after the intermediate parent exits (PID/start-time with parent/session metadata or an explicit readiness PID); require that identified non-init process to remain alive after client death. Continue checking all recorded identities are gone after the host timer kills the exact container. No broader hardening is requested.

## Source properties and live prerequisites

Both sources parse successfully with Python stdlib `ast.parse` (MEASURED CPU/source check). Host adapter takes cleanup ownership only after lock, exact canary main ID/image, isolated PID namespace, and single-process quiescence checks (`testfirst_host_packet_20261031.py:59–72`). It registers and reads back an absolute host timer before packet exec (`:77–90`), targets the full ID, uses deadline-bounded waits, and performs whole-container cleanup even after rc0 (`:95–126`). Completion requires client rc0, pre-cutoff completion, stopped container and elapsed time below LIMIT; it does not itself claim packet semantic acceptance.

Conditional source CLEAR depends on the already specified root operations: repaired NO-GPU canary actually passes on this host, exact main ID/image remains pinned, root queue stays drained/exclusive, timer readbacks and stopped/host-PID checks pass, independent VM-stop fuse remains armed, and root separately consumes complete matching packet terminal artifacts, exact hashes and inner rc0. Any host/canary/ownership/deadline/cleanup failure is INVALID and invokes independent VM stop; no retry or widening. These are runtime prerequisites, not completed verification. No software guarantee is asserted against kernel/manager/daemon failure. No GPU correctness, timing, serving or board acceptance is inferred from this review.
