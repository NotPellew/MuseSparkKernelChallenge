# H200 followup operational result

BATCH_DONE: ABORTED_BEFORE_SYNC_SSH_READINESS_FAILED.

MEASURED: frozen plan/source list and every 228 file / 481 pin matched before and after operations. Plan SHA256 `86f0f9e6c5157a2388ff33d99fb67f8191c48ae42da6754d16f4678e9aafa708`. Fresh selected eu-north1 gpu-h200-sxm quote was USD 1.10/GPU-hour at 2026-11-01T02:06:58.656930+00:00, effective 01:56 UTC.

MEASURED: one start requested at 2026-11-01T02:07:02.812249+00:00, returned rc0 at 2026-11-01T02:07:36.120415+00:00. Seven bounded SSH checks returned255 (first 2026-11-01T02:07:21.979564+00:00, final 2026-11-01T02:08:06.095131+00:00); a separate pre-up connection timed out. API public static address and alias both 89.169.102.33. Guest/network/sshd cause is UNKNOWN; no guest command succeeded. The readiness loop ran approximately 52 seconds and overlapped the start operation; its final check was approximately 30 seconds after the start operation returned.

All three packets NOT EXECUTED: prefill-i0-build-v3, attention-A-numeric-v3, attention-C-numeric-v3. No queue IDs or packet receipts. No rsync, container up, canary or sequencer invocation. Compiler, capture, newKV, numerics and 2000-queued coverage remain UNKNOWN. Old batches, seals and sources were unchanged. No retries.

MEASURED: HOLD armed before stop request at 2026-11-01T02:08:16.138097+00:00; stop rc0. API confirmed STOPPED at 2026-11-01T02:09:29.854775+00:00. The two-hour local user-systemd stop fuse was disarmed only after that confirmation; final timer/service inactive and not-found. The combined disarm command returned nonzero because the untriggered transient service was unloaded; readback confirms both inactive. No keepalive or keeper enabled.

Root action: establish SSH readiness for a future owned attempt. Earliest next start under one-hour rule: 2026-11-01T03:07:04.045138+00:00. This is eligibility, not authorization or an automatic retry. Preserve this failed operational window; do not infer packet failure.

Evidence: `h200/results/testfirst_followup_20261101T0205Z_control/BATCH_DONE.json`, `ssh_readiness.json`, `vm_start.log`, `vm_stop.log`, `api_network_after_blocker.json`, `vm_final_status.json`, stopfuse readbacks.
