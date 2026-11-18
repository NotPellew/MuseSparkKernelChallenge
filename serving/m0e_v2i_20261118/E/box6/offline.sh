#!/usr/bin/env bash
# Run on CPU after STOPPED. RAW is immutable. The analysis directory must be new.
set -eu -o pipefail
box=$(realpath "$(dirname "$0")")
seal=$1
raw=$(realpath -e "$2")
control=$(realpath -e "$4")
mkdir -- "$3"
out=$(realpath "$3")
bash "$box/run.sh" "$seal" --check
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
for arm in stock B E; do
  side="trace-$arm"
  (cd "$raw/$side" && sha256sum -c capture.sha256)
  mkdir "$out/$side"
  docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" \
    -v "$raw/$side:/raw:ro" -v "$out/$side:/out" --entrypoint nsys "$image" \
    export --type sqlite -o /out/request.sqlite /raw/request.nsys-rep
done
python3 -B "$box/score.py" "$raw" "$out" "$control" "$seal"

