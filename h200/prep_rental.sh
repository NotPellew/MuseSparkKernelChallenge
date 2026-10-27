#!/usr/bin/env bash
# LOCAL, right before the rsync to the rental (never on the rental). Read-only towards okc: `okc status` only, never
# check / submit. Steps:
#   1. fetch every okc check the rental manifests switch on (okc status <job> --json writes its profile/log next to
#      the checked file, e.g. dev/r2/profiles/<file>.<job>.json; that is the tool's own behaviour)
#   2. refresh prefill's check_state.json (its manifest reads that file, env vars do not reach the container)
#   3. print the branch every manifest will take + the manual builds a returned check makes possible
#   4. preflight.sh, then the planner for the day (go.sh --dry-run --day D)
# usage: bash h200/prep_rental.sh [--day next|saturday|sunday] [--minutes 60] [--reserve 3] [--pull-min 9] [--no-fetch]
#   --minutes / --reserve: what you will pass to go.sh; --pull-min: expected image pull + container setup (minutes
#   of go.sh's budget spent before run_all starts; ~5-12 on Nebius, 0 if the image is already cached)
# Runs in ~1-2 min (okc status ~3 s per job). Uses .venv-judge python (CPU only).
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$H200")"
PY="$REPO/.venv-judge/bin/python"; [[ -x "$PY" ]] || PY=python3
DAY=next MIN=60 RESERVE=3 FETCH=1 PULL=9
while [[ $# -gt 0 ]]; do
  case "$1" in
    --day) DAY="$2"; shift 2 ;;
    --minutes) MIN="$2"; shift 2 ;;
    --reserve) RESERVE="$2"; shift 2 ;;
    --pull-min) PULL="$2"; shift 2 ;;
    --no-fetch) FETCH=0; shift ;;
    -h|--help) awk 'NR > 1 && !/^#/ {exit} NR > 1' "$0"; exit 0 ;;
    *) echo "prep_rental.sh: unknown arg $1"; exit 1 ;;
  esac
done
export PATH="$HOME/.okc/bin:$PATH"
cd "$REPO" || exit 1

# plan `next` (refreshed 2026-10-25 ~04:00 UTC after round 9): the board files' scored runs (their profiles are the
# calibration / anchor references in h200/BOARD.json: first existing glob wins, scored run before the exact-file check)
# and the round-9 leads' exact-file checks (h200/LEADS.json). Add a job here when a lead gets its own check.
NEXT_JOBS=(
  "9f74265e3cf84621 bf16 board cz7_f3 scored run (1.342x)"
  "b33a05d037b74a2e attention board r4d scored run (1.852x)"
  "4faa57f1d8974d4a moe board r15_f1 scored run (1.741x)"
  "d31ad0dd05b24509 decode board o8a scored run (1.686x)"
  "25f816511f41480a prefill board r8_f2 scored run (1.393x)"
  # round-9 leads (h200/LEADS.json): the anchors of the r9 nearby runs
  "c94d30f8ae544244 attention lead r9b exact-file check (1.985x)"
  "714d4becfd0c4a6d decode o9h exact-file check (1.684x; o9i = same kernels / routes, unchecked)"
  "921000ff885942a4 prefill lead r9f2 exact-file check (1.410x)"
)
# job -> what it decides on the rental (the queued checks as of 2026-10-24 00:05 UTC; ALL returned by 04:25 UTC)
# Saturday / Sunday plans only (old manifests' branches); fetched with --day saturday|sunday
OLD_JOBS=(
  "90e5719608d64036 bf16 G (10_r2g = dev/r2/cand_best.py, SUBMIT file): passed -> calib.r2g + nearby.r2g"
  "c54b7bc2b4cc4b5e bf16 E (alt/r2e.py): lead only if G fails"
  "fe4ba0d57bdb47b5 bf16 F (alt/r2f_sweep.py): never returned -> its sweep runs Sunday"
  "6a246b9cfc5f4113 attention r2d: 1.556x < r2a_frozen -> _build_f2.sh not needed (S1 sits behind the 40-min cut)"
  "8eb3f8034dbb426f attention r2a_frozen (SUBMIT file): calib.r2a_frozen + sat_nearby_r2a_frozen"
  "3166ada878b8490c moe r6_c3t: fallback (bs=40 self-test) -> hybrid + XD A/B off, lab.sat_selftest_diag on"
  "f868e0f2c7214bee moe r6c8_lab: Sunday r7c8 sweep needed only if it never returns / XD won"
  "516a7e8d32e5412a moe scored run of the incumbent (board)"
  "25c3397341174986 moe r5a_lab: RETURNED 1.000x = H200 self-test failure of the compact CPA ring (bs=40)"
  "8e003102b3c64eaf decode f1b: LEAD (FP32 norm!) -> SUBMIT file = 21_cand_f1b_nw (own check), sat.nearby_lead_nw"
  "a5d215bdfaf24cf0 decode f1a"
  "ce4d73fefd8a4114 decode r2s: RETURNED passed 1.462x (calibration point only)"
  "379b4fd63cc84144 decode r2e: 1.476x < f1b -> f3 not worth building"
  "ad39fa0aac9c4a5f decode scored run (board)"
  "e15271ba5102415e prefill F1 (SUBMIT file): pass -> sat.f1_nearby_tsweep (all nearby + T-sweep)"
  "9268a22a08a945f4 prefill r2e (racy): its sweep tables make sun.r2e_moe_sweep optional"
  "6114f0dfc431442c prefill F0 (racy): no new information expected"
  "17e88335f9404a0c compress cz_check3: returned -> compress.sat.cz2_lab switched off (manifest)"
  "64125780b6e9408d compress cz_check4: returned -> compress.sat.cz2_lab switched off (manifest)"
  # round 3 (2026-10-24 ~08:00 UTC): the new submit leads' checks + the lab checks their rules cite
  "916f5b4ea1d14e69 attention r3 SL frozen v2 (round3/10_, NEXT SUBMIT; okc_hash MATCH): rental runs nearby + 13/14 duel"
  "2e0dda1dd5fd4c01 attention r3a TUNE (SL v1 twin of 12_): 1.718x"
  "22f682fdee9147f0 moe r8 frozen (round3/10_r8_f1cpa = cand_r8_f1cpa + '# h200' line, NEXT SUBMIT): >= 1.62 + 'fused path ok'"
  "a4e2cc35372e4944 moe r8a lab (times the 10_r8 table): 1.642x"
  "3b1b92185e764d92 decode cand_f1b_bf16nw (22_, the decode SUBMIT file): passed 1.498x"
  "68e303b0b8714e2c decode R3-1 TUNE3 (lsk in-layer): 1.505x"
  "61dea5d63f884a69 decode R3-2 (round3/10_ + cbnd LAB rows): back -> its [plans_r3b] beats the guess duels"
  "aa95f4eaa22e46ab bf16 r3a (tmap router entries adopted in prepare): 1.289x"
  "d3b6bc2600c34b54 bf16 r3c lab (rk lost everywhere): 1.290x"
)

if [[ $FETCH == 1 ]]; then
  if ! command -v okc >/dev/null 2>&1; then
    echo "prep: okc not in PATH ($HOME/.okc/bin): skipping the fetch (manifests use whatever profiles are in the repo)"
  else
    if [[ $DAY == next ]]; then JOBS=("${NEXT_JOBS[@]}"); else JOBS=("${NEXT_JOBS[@]}" "${OLD_JOBS[@]}"); fi
    echo "== 1. okc status (read-only) for ${#JOBS[@]} jobs"
    for row in "${JOBS[@]}"; do
      job="${row%% *}"
      st="$(timeout 120 okc status "$job" --json 2>/dev/null | "$PY" -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("? (okc status failed)"); sys.exit()
r = d.get("result") or {}
if d.get("status") != "done":
    print(d.get("status") or "?")
else:
    sp = r.get("speedup")
    print(("passed" if r.get("passed") else "FAILED") + (f" {sp:.4f}x" if isinstance(sp, (int, float)) else ""))
')"
      printf '  %-17s %-22s %s\n' "$job" "$st" "${row#* }"
    done
  fi
  echo "== 2. prefill check_state.json"
  "$PY" "$H200/candidates/prefill_layer/tools/check_state.py" 2>&1 | tail -4
fi

echo "== 3. board files (h200/BOARD.json) and round-9 leads (h200/LEADS.json) the next plan reads (load time)"
OKC_NOLOCK=1 "$PY" - <<'EOF'
import glob, hashlib, json
from pathlib import Path
b = {k: v for k, v in json.loads(Path("h200/BOARD.json").read_text()).items() if not k.startswith("_")}
for t, v in b.items():
    f = Path(v["file"])
    sha = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
    src = Path(v.get("source", ""))
    live = hashlib.sha256(src.read_bytes()).hexdigest() if src.is_file() else None
    prof = next((p for p in v["profile"].split(";") if glob.glob(p)), None)
    print(f"  {t:<9} {f.name:<26} judge {v['judge']}x  pin {'OK' if sha == v.get('sha256') else 'MISMATCH'}"
          f"  source {'same' if live == sha else ('CHANGED' if live else 'missing')}  profile {Path(prof).name if prof else 'NONE'}")
for t, v in {k: v for k, v in json.loads(Path("h200/LEADS.json").read_text()).items() if not k.startswith("_")}.items():
    f = Path(v["file"])
    sha = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
    print(f"  lead {t:<18} {f.name:<44} judge {v.get('judge')}  pin {'OK' if sha == v.get('sha256') else 'MISMATCH'}")
EOF
[[ $DAY == next ]] || {
echo "== 3b. branches the old manifests take (saturday / sunday plans only)"
OKC_NOLOCK=1 "$PY" - <<'EOF'
import importlib.util, sys
from pathlib import Path
H = Path("h200/experiments").resolve()
sys.path.insert(0, str(H))
def load(n):
    s = importlib.util.spec_from_file_location(f"m_{n}", H / f"{n}.py"); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
b = load("bf16_proj")
print(f"  bf16      G={b.G_STATE} E={b.E_STATE} F={'returned' if b.F_PROF else 'pending'} -> lead {b.LK} "
      f"({'judged: calib.' + b.LK if b.LEAD_JUDGED else 'not judged: sat.tournament with tests'})")
a = load("attention_decode")
f2 = (Path(a.REPO) / a.F2).exists()
print(f"  attention lead {Path(a.LEAD).name} (round 3: nearby + 13/14 duel + SL ncu on Saturday); fallback "
      f"{Path(a.R2A).name}" + ("" if f2 else " (05_r2d_frozen not built: not needed)"))
d = load("decode_layer")
print(f"  decode    LEAD {d.LEAD_WHY}; duels vs {Path(d.LEAD_NW).name}; calibration {d.CALIB_LABEL}; "
      f"f3 {'BUILT' if d.HAVE_F3 else 'not built'}")
p = load("prefill_layer")
print(f"  prefill   F1 check: {p.F1_STATE} -> " + {"pending": "sat.f1_gate", "pass": "sat.f1_nearby_tsweep",
      "pass_fallback": "sat.f1_gate (judge pass ran the Marlin fallback)",
      "fail": "sat.f1_replay_debug + sat.f1_replay_marlin"}.get(p.F1_STATE, "?") + f"; old r2e (9268a22a): {p.D_STATE}")
m = load("moe_w4a16")
print(f"  moe       lead {Path(m.R8).name} (round 3, K3 PDL-load fix; check {m.R8_JOB[:8]}): sat_r8_vs_inc + "
      f"sat_sass_k3_r8 + nearby first; buggy r6/r7 hybrids demoted to buggy_k3pdl/ (r6_c3t check: {m.C3T_STATE})")
EOF
}
for j in 17e88335f9404a0c 64125780b6e9408d; do
  ls dev/compress/profiles/*."$j".json problems/*/profiles/*."$j".json 2>/dev/null | head -1 \
    | grep -q . && echo "  compress  check $j returned: compress.sat.cz2_lab is switched off by the manifest"
done

echo "== 4. preflight"
PF="$(bash "$H200/preflight.sh" 2>&1)"; PFRC=$?
grep -E "FAIL|PREFLIGHT|candidates|validate:" <<<"$PF" | grep -v "^ok"
if [[ $PFRC -ne 0 ]] || grep -q "PREFLIGHT FAILED" <<<"$PF"; then
  echo "prep: PREFLIGHT FAILED (rc $PFRC): fix it before the rsync"; FAILED=1
fi
echo "== 5. plan for go.sh $MIN --reserve $RESERVE --day $DAY, assuming the pull + setup take $PULL of its minutes"
echo "      (run_all budget $((MIN - RESERVE - PULL)) min; minute 0 below = when run_all starts)"
bash "$H200/go.sh" "$((MIN - PULL))" --reserve "$RESERVE" --day "$DAY" --dry-run 2>&1 | sed -n '/^ start/,$p'
exit "${FAILED:-0}"
