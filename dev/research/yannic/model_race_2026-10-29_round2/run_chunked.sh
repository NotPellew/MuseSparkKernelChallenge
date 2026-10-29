#!/bin/bash
# usage: run_chunked.sh <dir> <kind grok|kimi>
d=$1; k=$2; cd "$(dirname "$0")/$d"; : > answer.md; : > err.log
s=$(date +%s); budget=2100
turn(){ local msg="$1" cont="$2" rem=$(( budget - ($(date +%s)-s) )); [ $rem -le 20 ] && { echo "budget exhausted before: ${msg:0:40}" >> err.log; return 1; }
  local t=$(( rem < 720 ? rem : 720 )); local ts=$(date +%s)
  if [ $k = grok ]; then timeout $t grok -m grok-4.7 --tools "" $cont -p "$msg" > part.txt 2>> err.log; e=$?
  else timeout $t kimi -m kimi-code/k3.1-pro $cont -p "$msg" --output-format stream-json > part.jsonl 2>> err.log; e=$?
    python3 -c 'import json,sys
for l in open("part.jsonl"):
  try: o=json.loads(l)
  except: continue
  if o.get("role")=="assistant" and isinstance(o.get("content"),str): print(o["content"])' > part.txt; cat part.jsonl >> raw.jsonl; fi
  cat part.txt >> answer.md; echo >> answer.md
  echo "turn '${msg:0:30}' exit $e $(( $(date +%s)-ts ))s bytes $(wc -c < part.txt)" >> turns.log; return 0; }
turn "$(cat ../PROMPT_chunked_turn1.md)" ""
for n in 2 3 4 5 6 7 8; do turn "Now answer ONLY ## Puzzle $n, same format (Final answer first, then elaboration, claim numbers continuing)." "-c" || break; done
turn "Now write ONLY the ## Claims section covering all your claims C1.. from puzzles 1-8, one line each: C<n> | puzzle | identity or statement | exact/approx/estimate." "-c"
echo "elapsed $(( $(date +%s)-s ))s" > status.txt
