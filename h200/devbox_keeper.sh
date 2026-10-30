#!/usr/bin/env bash
# Keep the PREEMPTIBLE dev box up while it still has work (Yannic 2026-10-28: "keep retrying as is" after Nebius
# stopped it 3x in 30 min). Every 3 min (okc-devbox-keeper timer, no LLM):
#   RUNNING -> remember the VM queue's queued+running count in h200/results/.last_queue
#   STOPPED -> since 2026-10-30 a stop mid-work (count > 0: preemption / price stop) only re-arms HOLD_START and
#              logs it (never a restart); a restart needs h200/WANT_BOX to be fresh (< 2 h; touch it when a lane
#              needs the box for work not yet queued), restart via devbox_ensure.sh (within the vmctl cap).
# At most one restart attempt per 60 min (Yannic); a failed start just waits for the next hour. EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail
cd "$(dirname "$0")/.."
LQ=h200/results/.last_queue; LOG=h200/results/vmctl.log
st=$(bash h200/vmctl.sh status 2>/dev/null | awk '{print $2}')
if [[ "$st" == RUNNING ]]; then
  c=$(ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p 'D=/home/okc/okc_dev; echo $(( $(grep -lsx queued "$D"/jobs/*/state | wc -l) + $(grep -lsx running "$D"/jobs/*/state | wc -l) ))' 2>/dev/null) || exit 0
  [[ "$c" =~ ^[0-9]+$ ]] && echo "$c $(date -u +%s)" > "$LQ"
  exit 0
fi
[[ "$st" == STOPPED ]] || exit 0
[[ -e h200/HOLD_START ]] && exit 0   # batch mode (Yannic 2026-10-29): no auto-start while held
pending=0; lq_ts=0; [[ -f "$LQ" ]] && read -r pending lq_ts < "$LQ"
# 2026-10-29: jobs flushed to the VM AFTER the last RUNNING sample are pending too (the 05:27Z preemption hit right after
# the EG flush, the stale sample said 0, and the batch was wrongly treated as drained)
nw=$(awk -v t="$(date -u -d "@${lq_ts:-0}" +%Y-%m-%dT%H:%M:%S)" '$1 >= t && / NEXTWIN /' "$LOG" 2>/dev/null | wc -l)
(( nw > 0 )) && pending=$(( ${pending:-0} + nw ))
want=0; [[ -e h200/WANT_BOX ]] && (( $(date +%s) - $(stat -c %Y h200/WANT_BOX) < 7200 )) && want=1
# 2026-10-30 (KernelLab 30d, after the 11:18Z preemption): an UNEXPECTED stop mid-batch (jobs pending, no fresh WANT_BOX)
# means HOLD and report, never auto-start. Only an explicit fresh WANT_BOX (release_batch.sh sets it around its own start)
# lets the keeper start the VM.
if (( pending > 0 && want == 0 )); then
  [[ -e h200/HOLD_START ]] || {
    printf 'auto re-armed by keeper %s: UNEXPECTED STOP with %s jobs pending (preemption?): held, not restarted\n' "$(date -u +%FT%TZ)" "$pending" > h200/HOLD_START
    echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) keeper: UNEXPECTED STOP with ${pending} jobs pending (preemption?): HOLD_START re-armed, NOT restarted; the orchestrator decides" >> "$LOG"
    logger -t okc-devbox-keeper "unexpected stop with ${pending} jobs pending: held"
  }
  exit 0
fi
# batch mode (Yannic 2026-10-29): once a batch has drained (stopped with an empty queue), re-arm the start hold
(( pending > 0 || want == 1 )) || { [[ -e h200/HOLD_START ]] || { printf 'auto re-armed by keeper %s: batch drained (VM stopped, queue empty)\n' "$(date -u +%FT%TZ)" > h200/HOLD_START; echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) keeper: batch drained, HOLD_START re-armed" >> "$LOG"; }; exit 0; }
# Yannic 2026-10-28: "try once every hour or so to restart the VM. If you get an error wait." -> at most 1 attempt / 60 min
recent=$(awk -v t="$(date -u -d '-60 min' +%Y-%m-%dT%H:%M:%S)" '$1 >= t && /START (by keeper|attempt by keeper)/' "$LOG" 2>/dev/null | wc -l)
(( recent < 1 )) || exit 0
cap=$(python3 h200/capacity_ok.py 2>&1) || { logger -t okc-devbox-keeper "skip start: $cap"; exit 0; }   # do not spend the hourly attempt when Nebius has no capacity
echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) START attempt by keeper (stopped with ${pending} jobs pending, want=${want})" >> "$LOG"
bash h200/devbox_ensure.sh >/dev/null 2>&1 || echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) keeper: start failed (rc $?), next attempt in ~60 min" >> "$LOG"
exit 0
