#!/usr/bin/env bash
# v2.2 reduced-only entry. NOT RUN-READY until complete seal + independent review.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${KPIP_REDUCED:-1}" != 1 ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v22_requires_reduced'; exit 3
fi
if [[ ! "${KPIP_V22_SEAL:-}" =~ ^[0-9a-f]{32}$ ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v22_seal_required'; exit 3
fi
# Verify before any local Python import. Full execution closure is in the new manifest.
if [[ ! -f MD5SUMS ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v22_manifest_missing'; exit 3
fi
actual=$(md5sum MD5SUMS) || { printf '%s\n' 'KPIP VERDICT INVALID v22_manifest_unreadable'; exit 3; }
if [[ "${actual%% *}" != "$KPIP_V22_SEAL" ]]; then
  printf '%s\n' 'KPIP VERDICT INVALID v22_seal_mismatch'; exit 3
fi
md5sum --status -c MD5SUMS || { printf '%s\n' 'KPIP VERDICT INVALID v22_closure_mismatch'; exit 3; }
export KPIP_REDUCED=1 KPIP_V2_SEAL="$KPIP_V22_SEAL" PYTHONNOUSERSITE=1
exec "${PY:-python3}" -I -B kpip_supervisor.py
