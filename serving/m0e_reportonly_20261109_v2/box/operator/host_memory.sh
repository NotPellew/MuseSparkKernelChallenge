#!/usr/bin/env bash
set -uo pipefail
end="$1"
while (( $(date -u +%s) < end )); do
 date -u '+SAMPLE %Y-%m-%dT%H:%M:%SZ'
 free -m
 cat /proc/loadavg
 awk '/^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree):/ {print}' /proc/meminfo
 ps -eo pid,ppid,comm,rss,vsz --sort=-rss | head -21
 sleep 5
done
