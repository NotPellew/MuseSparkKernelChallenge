#!/bin/bash
# Feed probe jobs. usage (repo root or anywhere):
#   PC, no GPU:  bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh build   # sm_90a builds in the judge image -> ~/okc_fp29_ext
#                LOCALWARM_NOPUSH=0 ... build                              #   (+ push them to the box cache when the box is RUNNING)
#                bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh sass    # SASS counts of the builds (cuobjdump in the image)
#   box:         bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh run     # the measurement (inside the judge container)
cd "$(dirname "$0")/../../.."
P=dev/probes/feed_probe_2026-10-29
echo "FP_JOB $1 start $(date -u +%FT%TZ) md5:" $(md5sum $P/fp_c1b.py $P/fp_stream.py $P/fp_run.py $P/fp_common.py problems/moe_w4a16/unitready/cand_push_c1b.py | cut -c1-8)
case $1 in
  build) LOCALWARM_NOPUSH=${LOCALWARM_NOPUSH:-1} LOCALWARM_CACHE=${LOCALWARM_CACHE:-$HOME/okc_fp29_ext} \
           bash dev/tools/localwarm.sh $P/fp_warm.py problems/moe_w4a16/unitready/cand_push_c1b.py ident ;;
  sass)  docker run --rm -v "$PWD":/work -v "${LOCALWARM_CACHE:-$HOME/okc_fp29_ext}":/fp -v "$HOME/okc_torch_ext":/c1b:ro -w /work \
           lmsysorg/sglang:dev-muse-spark-open python3 $P/fp_sass.py /fp /c1b ;;
  run)   timeout ${FP_TIMEOUT:-1800} python3 -u $P/fp_run.py; echo "FP_RC:$?" ;;
  *) echo "usage: $0 build|sass|run"; exit 2 ;;
esac
