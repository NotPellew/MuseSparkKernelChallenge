#!/usr/bin/env bash
# Weekend standing GO (Yannic 2026-10-31 ~10:05 CET): "If the price does not move you can have the box the whole weekend no pauses",
# then (~10:15 CET): "Keep it up at under 2$/h" -> the guard now lapses only when the price reaches OKC_WEEKEND_MAX_PRICE (2.00).
# Run every 15 min by the okc-weekend-keepalive user timer while h200/WEEKEND_GO exists (armed by the orchestrator):
#  1. PRICE GUARD: the eu-north1 H200 spot price must stay BELOW OKC_WEEKEND_MAX_PRICE (2.00 USD/GPU-h). At or above it:
#     re-arm h200/HOLD_START, drop h200/WANT_BOX + h200/WEEKEND_GO, re-enable the idle watchdog, log PRICE MOVED. Running jobs are
#     NOT killed; the orchestrator asks Yannic right away.
#  2. Otherwise keep the box available: touch h200/WANT_BOX (the keeper may restart it after a preemption, at most once an hour)
#     and refresh the VM's NO_IDLE_SHUTDOWN flag (the VM honours it for 90 min), so it never idles itself off.
#  3. After OKC_WEEKEND_UNTIL (Monday 07:00 CET) the GO ends by itself: HOLD_START re-armed, watchdog re-enabled.
# The 30-min idle watchdog timer is paused while the GO holds (it would stop an idle VM: "no pauses").
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT (bash reads scripts incrementally).
set -uo pipefail
cd "$(dirname "$0")/.."
UNTIL=${OKC_WEEKEND_UNTIL:-2026-11-02T06:00:00Z}
MAX_PRICE=${OKC_WEEKEND_MAX_PRICE:-2.00}
LOG=h200/results/vmctl.log
ts() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }
lapse() {  # lapse REASON
  printf '%s %s\n' "$1" "$(date -u +%FT%TZ)" > h200/HOLD_START
  rm -f h200/WANT_BOX h200/WEEKEND_GO
  systemctl --user start okc-devbox-watchdog.timer 2>/dev/null
  echo "$(ts) weekend-keepalive: $1: HOLD_START re-armed, WANT_BOX dropped, idle watchdog re-enabled; running work continues until the orchestrator decides" >> "$LOG"
  logger -t okc-weekend "$1"
}
[[ -e h200/WEEKEND_GO ]] || exit 0
if (( $(date -u +%s) >= $(date -u -d "$UNTIL" +%s) )); then lapse "weekend GO ended (until $UNTIL)"; exit 0; fi
price=$(timeout 60 "$HOME/.nebius/bin/nebius" --profile okc-vm-control billing v1alpha1 spot-price list --format json 2>/dev/null | python3 -c '
import json,sys
d=json.load(sys.stdin)
for it in d.get("items",[]):
    if it.get("compute_instance",{}).get("platform")=="gpu-h200-sxm" and it.get("region")=="eu-north1":
        print(it["price"]["value"]); break' 2>/dev/null)
if [[ -z "$price" ]]; then echo "$(ts) weekend-keepalive: price lookup failed (state kept; next check in 15 min)" >> "$LOG"; exit 0; fi
if ! python3 -c "import sys; sys.exit(0 if float('$price') < float('$MAX_PRICE') else 1)"; then
  lapse "PRICE MOVED: eu-north1 H200 spot $price >= $MAX_PRICE (weekend GO lapses; ask Yannic)"; exit 0
fi
touch h200/WANT_BOX
st=$(bash h200/vmctl.sh status 2>/dev/null | awk '{print $2}')
if [[ "$st" == RUNNING ]]; then
  ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p 'touch /home/okc/okc_dev/NO_IDLE_SHUTDOWN' 2>/dev/null \
    && echo "$(ts) weekend-keepalive: price $price ok, VM RUNNING, NO_IDLE_SHUTDOWN refreshed" >> "$LOG" \
    || echo "$(ts) weekend-keepalive: price $price ok, VM RUNNING, NO_IDLE_SHUTDOWN refresh FAILED (ssh)" >> "$LOG"
else
  echo "$(ts) weekend-keepalive: price $price ok, VM $st (WANT_BOX fresh: the keeper restarts it, at most once an hour)" >> "$LOG"
fi
