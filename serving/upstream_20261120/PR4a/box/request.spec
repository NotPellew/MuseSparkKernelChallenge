NAME=pr4a_20261120_batch
GRP=( pr4a-moe-compare )
RDIRS=( h200/results/pr4a_20261120_gate h200/results/pr4a_20261120_measure )
WARM=()
CLOCK_GROUPS=()

# release_batch.sh sources this before lifting HOLD_START. --check is offline.
if [[ ${MODE:-} == release ]]; then
    python3 -B "${BASH_SOURCE[0]%/*}/release.py" --admission "${PR4A_ADMISSION_OPS:-}" || exit 1
fi
