#!/bin/bash
# Feed probe jobs. usage (repo root or anywhere):
#   PC, no GPU:  bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh build   # sm_90a builds in the judge image -> ~/okc_fp29_ext
#                LOCALWARM_NOPUSH=0 ... build                              #   (+ push them to the box cache when the box is RUNNING)
#                bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh sass    # SASS counts of the builds (cuobjdump in the image)
#   box:         bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh run     # the measurement (inside the judge container)
cd "$(dirname "$0")/../../.."
P=dev/probes/feed_probe_2026-10-29
echo "FP_JOB $1 start $(date -u +%FT%TZ) md5:" $(md5sum $P/fp_c1b.py $P/fp_stream.py $P/fp_run.py $P/fp_common.py $P/fp_warm.py problems/moe_w4a16/unitready/cand_push_c1b.py | cut -c1-8)
case $1 in
  build) LOCALWARM_NOPUSH=${LOCALWARM_NOPUSH:-1} LOCALWARM_CACHE=${LOCALWARM_CACHE:-$HOME/okc_fp29_ext} \
           bash dev/tools/localwarm.sh $P/fp_warm.py problems/moe_w4a16/unitready/cand_push_c1b.py ident ;;
  sass)  docker run --rm -v "$PWD":/work -v "${LOCALWARM_CACHE:-$HOME/okc_fp29_ext}":/fp -v "$HOME/okc_torch_ext":/c1b:ro -w /work \
           lmsysorg/sglang:dev-muse-spark-open python3 $P/fp_sass.py /fp /c1b ;;
  run)   # S3: FP_PROCS (default 2) separate processes in sequence, results fp_*_h200_p<k>.*, then the agreement check.
         # Timeouts: process 1 FP_TIMEOUT (1200 s: it also compiles anything not warmed), process 2 FP_TIMEOUT2 (540 s);
         # 1740 s fits the 30 min queue slot. Fails loudly (exit 1) on any failed process or a failed agreement check.
         R=h200/results/feed_probe_2026-10-29; mkdir -p $R; rm -f $R/fp_*_h200_p[0-9].csv $R/fp_h200_p[0-9].json
         rc=0
         for k in $(seq 1 ${FP_PROCS:-2}); do
           tmo=${FP_TIMEOUT:-1200}; [[ $k == 1 ]] || tmo=${FP_TIMEOUT2:-540}
           FP_PROC=$k timeout $tmo python3 -u $P/fp_run.py; r=$?; echo "FP_RC_P$k:$r"; [[ $r == 0 ]] || rc=1
         done
         python3 -u $P/fp_run.py --agree || rc=1
         echo "FP_RC:$rc"; exit $rc ;;
  *) echo "usage: $0 build|sass|run"; exit 2 ;;
esac
