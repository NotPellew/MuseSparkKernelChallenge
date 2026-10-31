#!/usr/bin/env bash
# v2.3 reduced-only entry. NOT RUN-READY until complete seal + independent review.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${KPIP_REDUCED:-1}" != 1 ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v23_requires_reduced'; exit 3
fi
if [[ ! "${KPIP_V23_SEAL:-}" =~ ^[0-9a-f]{32}$ ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v23_seal_required'; exit 3
fi
# Verify before any local Python import. Full execution closure is in the new manifest.
if [[ ! -f MD5SUMS ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v23_manifest_missing'; exit 3
fi
actual=$(md5sum MD5SUMS) || { printf '%s\n' 'KPIP VERDICT INVALID v23_manifest_unreadable'; exit 3; }
if [[ "${actual%% *}" != "$KPIP_V23_SEAL" ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v23_seal_mismatch'; exit 3
fi
md5sum --status -c MD5SUMS || { printf '%s\n' 'KPIP VERDICT INVALID v23_closure_mismatch'; exit 3; }
export KPIP_REDUCED=1 KPIP_V2_SEAL="$KPIP_V23_SEAL" PYTHONNOUSERSITE=1
exec "${PY:-python3}" -I -B kpip_supervisor.py
