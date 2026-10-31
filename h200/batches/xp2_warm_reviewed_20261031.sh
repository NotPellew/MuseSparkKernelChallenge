#!/usr/bin/env bash
# Reviewed warm-only payload, extracted verbatim from xp2_review_sol.md.
set -uo pipefail
X=dev/research/h200_explore_2026-10-31/xp2_softmax_pair
fail() { echo "XP2_WARM INVALID $*"; exit 3; }
test ! -e "$OUT" || fail "results path already exists"
mkdir -p "$OUT" || fail "mkdir"
test "$(md5sum "$X/MD5SUMS" | cut -d " " -f1)" = 110536fd76d8436d509c7445d4f0d83a || fail "manifest pin"
test "$(md5sum "$X/XP2_PREREG.md" | cut -d " " -f1)" = 114f0a2eaa7874d0d70dfe9f318f8b8d || fail "prereg pin"
(cd "$X" && md5sum -c MD5SUMS) || fail "package pins"
cp "$X/MD5SUMS" "$OUT/MD5SUMS.pinned" || fail "pin receipt"
md5sum "$X/MD5SUMS" "$X/XP2_PREREG.md"
timeout -k 10 300 python3 "$X/xp2_build.py" "$OUT" 2 > "$OUT/build2.log" 2>&1 || fail "build2; see log"
timeout -k 10 480 python3 "$X/xp2_run.py" --mode warm \
  --so "$OUT/xp2_minb2.so" --out "$OUT" > "$OUT/warm.log" 2>&1 || fail "warm; see log"
test "$(md5sum "$X/MD5SUMS" | cut -d " " -f1)" = 110536fd76d8436d509c7445d4f0d83a || fail "post-warm manifest pin"
(cd "$X" && md5sum -c --quiet MD5SUMS) || fail "post-warm pins"
echo "XP2_WARM PASS numerical-screen-only; no timing or scientific verdict"
