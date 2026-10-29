#!/bin/bash
# usage: run_oneshot.sh <dir> <cmd...>   (prompt passed as last arg)
d=$1; shift; cd "$(dirname "$0")/$d"; P="$(cat ../PROMPT_oneshot.md)"
s=$(date +%s); timeout 2100 "$@" "$P" > answer.md 2> err.log; e=$?
echo "exit $e elapsed $(( $(date +%s)-s ))s" | tee -a err.log > status.txt
