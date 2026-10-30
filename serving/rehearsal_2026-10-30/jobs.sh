#!/usr/bin/env bash
# Single-H200 serving rehearsal: box job entry points (repo root inside okc_dev = the judge image).
#   bash serving/rehearsal_2026-10-30/jobs.sh prep        # preflight + build /okc_cache/rh/{shard62,shard2} (cpu lane)
#   bash serving/rehearsal_2026-10-30/jobs.sh portcheck   # port kernel path vs reference + stock Marlin, all builds
#   bash serving/rehearsal_2026-10-30/jobs.sh arm stock|ourswgs|ours   # shard62, c=1/4/16/32, profiles, repeat c=16
#                                                   (ourswgs = the port's default layout; ours = split, NOT released)
#   bash serving/rehearsal_2026-10-30/jobs.sh det image|stock|ourswgs  # shard2, 2 server starts x 2 passes, logprobs
#   bash serving/rehearsal_2026-10-30/jobs.sh summary     # D1-D7 for both result sets (summarize.py --mode ...)
# Results: h200/results/serving_rehearsal/{prep,portcheck,shard62,det}/. Every mode exits != 0 on failure; summary
# exits 1 if either summary is invalid (missing / rejected input, INVALID rule), else 4 if a gate failed (D2 / D5).
set -uo pipefail
cd "$(dirname "$0")/../.."
R=serving/rehearsal_2026-10-30
OUT=${RH_OUT:-h200/results/serving_rehearsal}
RH=${RH_CACHE:-/okc_cache/rh}
MODE=${1:?mode}; ARG=${2:-}
mkdir -p "$OUT"
echo "RH_JOB $MODE $ARG start $(date -u +%FT%TZ) host $(hostname)"

overlay() {
  # the image's installed SGLang + patch_c1b.diff (bundled Rust extensions included); the source-only serving/sglang
  # tree cannot start a server (0671). Built once per patch md5 under $RH/overlay, re-verified by every job.
  local pm; pm=$(md5sum "$R/out/patch_c1b.diff" | cut -c1-8)
  python3 $R/make_overlay.py --patch "$R/out/patch_c1b.diff" --out "$RH/overlay/$pm" || { echo "RH_FAIL overlay"; exit 15; }
  export RH_TREE=$RH/overlay/$pm/python
}

preflight() {
  # sync gate: every file this job runs must be the reviewed one
  md5sum -c --quiet "$R/MD5SUMS" || { echo "RH_FAIL md5 mismatch vs $R/MD5SUMS (stale sync?)"; exit 10; }
  nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,memory.used,memory.total,power.limit --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -q . && { echo "RH_FAIL GPU not idle"; nvidia-smi; exit 11; }
  python3 -c "import torch, sglang; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'image sglang', sglang.__file__)"
  # torch FileBaton has no dead-owner check: a build killed earlier leaves a lock that blocks the next load forever
  find "${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}" -maxdepth 2 -name lock -mmin +20 -print -delete 2>/dev/null | sed 's/^/stale lock removed: /'
}

case $MODE in
  prep)
    md5sum -c --quiet "$R/MD5SUMS" || { echo "RH_FAIL md5 mismatch"; exit 10; }
    mkdir -p "$OUT/prep" "$RH"
    { df -BG "$RH" | tail -1; free -g | head -2; nproc; } | tee "$OUT/prep/host.txt"
    need=95; have=$(df -BG --output=avail "$RH" | tail -1 | tr -dc 0-9)
    for m in shard62:62 shard2:2; do
      d=$RH/${m%%:*}; n=${m##*:}
      if [[ -f $d/DONE ]] && grep -q "layers=$n " "$d/DONE"; then echo "have $d"; continue; fi
      [[ $n == 62 && $have -lt $need ]] && { echo "RH_FAIL $have GB free on $RH, need $need for shard62"; exit 12; }
      rm -rf "$d"
      t0=$SECONDS
      python3 $R/make_shard.py --out "$d" --layers "$n" || { echo "RH_FAIL make_shard $n"; exit 13; }
      echo "make_shard $n: $((SECONDS - t0)) s" | tee -a "$OUT/prep/host.txt"
    done
    overlay
    du -sh "$RH"/* | tee -a "$OUT/prep/host.txt"
    ;;
  portcheck)
    preflight
    overlay
    PYTHONPATH=$RH_TREE TORCH_CUDA_ARCH_LIST=9.0a python3 -u $R/port_check.py --h200 --out "$OUT/portcheck/port_check.json" 2>&1 | tee "$OUT/portcheck.log"
    rc=${PIPESTATUS[0]}; grep -q "PORT_CHECK OK" "$OUT/portcheck.log" || rc=1; exit $rc
    ;;
  arm)
    preflight
    overlay
    [[ -f $RH/shard62/DONE ]] || { echo "RH_FAIL no $RH/shard62 (run prep)"; exit 14; }
    [[ $ARG == stock || $ARG == ourswgs || $ARG == ours ]] || { echo "RH_FAIL arm $ARG"; exit 2; }
    python3 -u $R/rehearse.py --model "$RH/shard62" --arm "$ARG" --rungs 1,4,16,32 --turns 3 --prompt 4096 \
      --profile-rungs 1,16,32 --repeat-rung 16 --out "$OUT/shard62" --deadline 2520 --prewarm   # job timeout 45 min
    exit $?
    ;;
  det)
    preflight
    overlay
    [[ -f $RH/shard2/DONE ]] || { echo "RH_FAIL no $RH/shard2 (run prep)"; exit 14; }
    rc=0
    for s in s0 s1; do  # two server starts, each with two passes over the same prompts (flush_cache between)
      python3 -u $R/rehearse.py --model "$RH/shard2" --arm "$ARG" --tag "$s" --rungs 4,16 --turns 2 --prompt 2048 \
        --passes 2 --logprob --out "$OUT/det" --startup-timeout 600 --deadline 700 --prewarm || rc=$?   # 2 x 700 s < 25 min
    done
    exit $rc
    ;;
  summary)
    md5sum -c --quiet "$R/MD5SUMS" || { echo "RH_FAIL md5 mismatch"; exit 10; }
    python3 $R/summarize.py "$OUT/shard62" --mode shard62 --cand ourswgs --portcheck "$OUT/portcheck/port_check.json"; r1=$?
    python3 $R/summarize.py "$OUT/det" --mode det --cand ourswgs; r2=$?
    echo "RH_SUMMARY shard62 rc=$r1 det rc=$r2"
    for r in $r1 $r2; do [[ $r != 0 && $r != 4 ]] && exit 1; done
    [[ $r1 == 4 || $r2 == 4 ]] && exit 4
    exit 0
    ;;
  *) echo "mode: prep|portcheck|arm|det|summary"; exit 2 ;;
esac
