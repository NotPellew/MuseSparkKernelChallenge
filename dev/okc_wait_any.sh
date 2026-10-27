#!/usr/bin/env bash
# Exit when any of the given okc jobs is no longer queued/running; print its status line.
export PATH=$HOME/.okc/bin:$PATH
while true; do
  for j in "$@"; do
    out=$(timeout 60 okc status "$j" --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); r=d.get('result') or {}
print(d.get('status'), r.get('passed'), r.get('speedup'), r.get('speedup_ci'), (r.get('error') or '')[:200])" 2>/dev/null)
    case "$out" in queued*|running*|"") ;; *) echo "$j $out"; exit 0;; esac
  done
  sleep 90
done
