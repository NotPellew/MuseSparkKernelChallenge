#!/usr/bin/env bash
# Exit (and so notify the orchestrator) when MemAvailable drops below $1 GB (default 4); print the top RSS processes.
lim_kb=$(( ${1:-4} * 1024 * 1024 ))
while true; do
  avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if (( avail < lim_kb )); then
    date -u; free -h; ps -eo pid,rss,etimes,args --sort=-rss | head -8 | cut -c1-200; exit 0
  fi
  sleep 15
done
