#!/usr/bin/env bash
# Fill spare dev-box capacity with SPECULATIVE experiments (Yannic 2026-10-28: "if we have space make sure we use it,
# even far-fetched; speculative testing is allowed"). Run by the local okc-devbox-watchdog timer (every 15 min, no
# LLM). It acts only when the VM is RUNNING (it never starts it for speculative work), the job queue is empty (no
# queued and at most one running job, so real rebase work is never stuck behind more than one speculative job), and
# today's started hours are below the vmctl cap. Then it enqueues the NEXT line of h200/spec/queue.txt and marks it
# as taken.
# queue.txt lines: LABEL|TIMEOUT|COMMAND   (COMMAND runs in the repo root inside okc_dev; '#' lines and blank lines
# are skipped; a taken line gets '#TAKEN <job id> <time> ' prepended). Results: the job logs (remote_dev log/fetch).
set -uo pipefail
cd "$(dirname "$0")/.."
Q=h200/spec/queue.txt
[[ -f "$Q" ]] || exit 0
exec 9>/tmp/okc_devbox_ensure.lock; flock -n 9 || exit 0
st=$(bash h200/vmctl.sh status 2>/dev/null)
[[ "$(awk '{print $2}' <<<"$st")" == RUNNING ]] || exit 0
h=$(sed -n 's/.*started-today \([0-9.]*\) h (cap \([0-9.]*\) h).*/\1 \2/p' <<<"$st")
python3 -c "import sys; a,b=map(float,'$h'.split()); sys.exit(0 if a < b else 1)" 2>/dev/null || exit 0
qs=$(bash h200/remote_dev.sh status okc-h200p 2>/dev/null | sed -n 's/^queue: *\([0-9]*\) queued, \([0-9]*\) running.*/\1 \2/p')
read -r nq nr <<<"$qs"
[[ -n "${nq:-}" && "$nq" -eq 0 && "${nr:-9}" -le 1 ]] || exit 0
line=$(grep -n -v -E '^\s*(#|$)' "$Q" | head -1) || exit 0
[[ -n "$line" ]] || exit 0
ln=${line%%:*}; spec=${line#*:}
IFS='|' read -r label tmo cmd <<<"$spec"
[[ -n "$label" && -n "$tmo" && -n "$cmd" ]] || { sed -i "${ln}s/^/#BAD /" "$Q"; exit 0; }
bash h200/remote_dev.sh sync --host okc-h200p h200/spec >/dev/null 2>&1   # sync takes --host (a bare host is read as a path); rc 23 from root-owned __pycache__ is harmless
id=$(bash h200/remote_dev.sh queue okc-h200p --timeout "$tmo" --label "spec-$label" -- bash -lc "$cmd" 2>/dev/null | tail -1)
[[ -n "$id" ]] || exit 0
sed -i "${ln}s/^/#TAKEN $id $(date -u +%H:%MZ) /" "$Q"
echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) SPEC $id $label" >> h200/results/vmctl.log
logger -t okc-devbox-fill "queued speculative job $id ($label)"
