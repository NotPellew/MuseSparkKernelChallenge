# Delivery and pending controls

MEASURED CPU proof: `cpu_tests.log` records 14 passing unittest methods against
the actual new source with private filesystem fixtures and fake host/process/time
boundaries. Includes: exact real queue command/user/home/local route; timer before
enqueue; lock closed before queue; exact ID/label/path and prefix collision
rejection; queued/running cutoff; actual terminal rc mapping (including rc0 in a
failed/cancelled state); malformed rc/state; failed and enqueued-but-timed-out
submission with known/unknown ID; no resubmission; exact cancellation/kill targets;
unchanged direct source; full binary log; metadata conflict refusal; actual X2
entry predicate accepting sufficient remaining time and rejecting late entry;
no completion with missing log, live container, or elapsed beyond total cap.

MEASURED source proof: `source_proof.json` records stdlib AST parsing, old/new
pins, unchanged preflight and container-cleanup blocks, exact diff line counts,
the actual CPU scope memory limits, test environment and private temp properties.
`seal.json` binds delivered files and read-only inputs by MD5 and SHA-256.
The new file is a copy of the source-cleared direct guard, with only the queued
dispatch/consumption/cancellation/log handling, label/serialization validation,
truthful outer metadata and requested operational ceiling changed. No kernel,
timing, seed, population, threshold, caller allocation or batch plan changed.

Pending live controls for root: one independent source review of these exact
pins; recover the earlier BF16 files without rerun; independently authorized
start/preflight, current matching canary and full container/image identity,
drained/exclusive queue, exact absolute host timer readback, visible real job
queued/running and terminal rc, truthful entry metadata, exact full log and packet
finals, whole-container/host-PID cleanup, and invocation elapsed below the caller's
cap. Independent VM-stop fuse and existing operational price/start rules remain
root's responsibility. This delivery performs none of those operations.

The normal idle control observing a real queued/running job remains a live
integration check. The unexpected previous VM STOP cause remains unknown.
Host completion is not numerical, stress, timing, serving or board acceptance.
On uncertain submission, do not start a replacement: reconcile the actual queue
and stopped exact container first. The bounded stock cancellation client may time
out; the independent host kill timer and exact-container teardown remain the
stronger workload boundary.
