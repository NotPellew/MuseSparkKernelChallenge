#!/usr/bin/env bash
# Run on CPU after STOPPED. RAW is immutable. The analysis directory must be new.
set -eu -o pipefail
: "${DEV_JOB_SCRATCH:?run offline scoring in a pinned PC dev-job}"
box=$(realpath "$(dirname "$0")")
seal=$1
raw=$(realpath -e "$2")
control=$(realpath -e "$4")
bash "$box/run.sh" "$seal" --check
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
sides=$(python3 -B "$box/score.py" --arms "$raw" "$control" "$seal")
mkdir -- "$3"
out=$(realpath "$3")
for side in $sides; do
  [[ $(wc -l < "$raw/$side/capture.sha256") == 1 ]]
  [[ $(cut -c65- "$raw/$side/capture.sha256") == "  request.nsys-rep" ]]
  (cd "$raw/$side" && sha256sum --status -c capture.sha256)
  mkdir "$out/$side"
  docker run --rm --pull=never --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --user "$(id -u):$(id -g)" \
    -v "$raw/$side:/raw:ro" -v "$out/$side:/out" --entrypoint /usr/bin/nice "$image" -n 19 ionice -c3 nsys \
    export --type sqlite -o /out/request.sqlite /raw/request.nsys-rep
done
python3 -B "$box/score.py" "$raw" "$out" "$control" "$seal"

