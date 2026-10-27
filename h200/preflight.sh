#!/usr/bin/env bash
# Local pre-rental check (CPU only, ~20 s): syntax of every script, strict manifest validation (load errors,
# duplicate names, unknown keys, missing files / profiles), frozen calibration copies, candidate files, the replica's
# statistics vs every okc JSON, and the 60/120-minute plans. Run it after track agents add experiments/candidates.
# usage: bash h200/preflight.sh            (uses .venv-judge python if present, else python3)
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$H200")"
PY="${PY:-$REPO/.venv-judge/bin/python}"; [[ -x "$PY" ]] || PY=python3
ok=1
fail() { echo "FAIL: $*"; ok=0; }
for f in "$H200"/*.sh; do bash -n "$f" || fail "syntax $f"; done
if command -v shellcheck >/dev/null 2>&1; then shellcheck -S warning "$H200"/*.sh || fail shellcheck
else echo "(shellcheck not installed: skipped)"; fi
PYTHONDONTWRITEBYTECODE=1 "$PY" -m py_compile "$H200"/*.py "$H200"/experiments/*.py || fail "python syntax"
# top-level candidates/<folder>/*.py are tournament files (except '_'-prefixed ones, which tournaments ignore):
# they must be complete submission files. '_' files and files in subfolders (alt/, sunday/, lab/, tools/ ...) are
# helpers or explicitly referenced files: they only have to compile (an explicitly referenced submission file still
# gets the okc-line check through the manifests' own validation when it runs).
for f in "$H200"/candidates/*/*.py "$H200"/candidates/*/*/*.py; do
  [[ -f "$f" ]] || continue
  PYTHONDONTWRITEBYTECODE=1 "$PY" -c "import ast,sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])" "$f" \
    || fail "candidate does not compile: $f"
  base="$(basename "$f")"; parent="$(basename "$(dirname "$(dirname "$f")")")"
  if [[ "$base" != _* && "$parent" == candidates ]]; then
    head -1 "$f" | grep -q "^# okc: problem=" || fail "candidate lacks '# okc: problem=' first line: $f"
  fi
  if head -1 "$f" | grep -q "^# okc: problem=" && grep -qE "^\s*(import|from)\s+reference\b" "$f"; then
    fail "candidate imports reference (judge rejects): $f"
  fi
done
"$PY" "$H200/run_all.py" --validate || fail "manifests (run_all.py --validate)"
"$PY" "$H200/freeze_calib.py" --check || fail "frozen calibration copies (python3 h200/freeze_calib.py)"
"$PY" "$H200/selftest_stats.py" | tail -1 | grep -q "ALL MATCH" || fail "selftest_stats mismatch"
PLAN="$("$PY" "$H200/run_all.py" --plan 2>&1)" || fail "planner crashed"
echo "$PLAN" | grep -E "^plan|^estimated"
echo "$PLAN" | grep -qE "Traceback|failed to load|duplicate experiment" && fail "planner reported errors"
# the day plans as go.sh --day runs them. next (the default plan since 2026-10-24): 46 min = a 60-minute rental on a
# new VM (go.sh 58 --reserve 3, ~9 min pull + setup), 106 min = 120 minutes on a new VM; saturday / sunday (superseded,
# kept runnable): 52 min = a 65-min go.sh minus pull + reserve
for spec in next:46 next:106 saturday:52 sunday:52; do
  day="${spec%%:*}"; bud="${spec##*:}"
  [[ -f "$H200/order_$day.txt" ]] || continue
  DP="$("$PY" "$H200/run_all.py" --dry-run --budget "${bud}m" --plan-name "$day" --order "$H200/order_$day.txt" \
        --caps +h200,+sglang,+ncu,+nsys,+nvcc 2>&1)" || fail "$day planner crashed"
  echo "$DP" | grep -qE "Traceback|failed to load" && fail "$day planner reported errors"
  echo "$DP" | grep -E "^estimated" | sed "s/^/$day ($bud min budget): /"
done
"$PY" - "$H200/BOARD.json" <<'EOF' || fail "BOARD.json: a board pin is missing or not byte-identical"
import hashlib, json, sys
from pathlib import Path
repo = Path(sys.argv[1]).resolve().parents[1]
bad = 0
for t, v in json.loads(Path(sys.argv[1]).read_text()).items():
    if t.startswith("_"):
        continue
    f = repo / v["file"]
    ok = f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == v["sha256"]
    print(f"board {t:<9} {v['file']}: {'ok' if ok else 'MISMATCH / missing'}")
    bad += not ok
sys.exit(1 if bad else 0)
EOF
"$PY" - "$H200/LEADS.json" <<'EOF' || fail "LEADS.json: a round-9 pin is missing or not byte-identical"
import hashlib, json, sys
from pathlib import Path
repo = Path(sys.argv[1]).resolve().parents[1]
bad = 0
for t, v in json.loads(Path(sys.argv[1]).read_text()).items():
    if t.startswith("_"):
        continue
    f = repo / v["file"]
    ok = f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == v["sha256"]
    src = repo / v["source"] if v.get("source") else None
    live = "" if src is None else (" (source same)" if src.is_file() and hashlib.sha256(src.read_bytes()).hexdigest()
                                   == v["sha256"] else " (source CHANGED or missing: re-pin if intended)")
    print(f"lead  {t:<18} {v['file']}: {'ok' if ok else 'MISMATCH / missing'}{live}")
    bad += not ok
sys.exit(1 if bad else 0)
EOF
echo "candidates (tournament files per folder; '_' and subfolders not counted): $(for d in "$H200"/candidates/*/; do n=$(find "$d" -maxdepth 1 -name '[!_]*.py' | wc -l); [[ $n -gt 0 ]] && printf '%s=%s ' "$(basename "$d")" "$n"; done)"
[[ $ok == 1 ]] && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; exit 1; }
