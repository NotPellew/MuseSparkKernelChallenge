#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 3
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 -B "$here/probe.py" --seal "$1" --binary "$2" --out "$3"
