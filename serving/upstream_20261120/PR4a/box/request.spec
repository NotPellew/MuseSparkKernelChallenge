NAME=pr4a_20261120_r1_batch
GRP=( pr4a-moe-compare-r1 )
RDIRS=( h200/results/pr4a_20261120_r1_gate h200/results/pr4a_20261120_r1_measure )
WARM=()
CLOCK_GROUPS=()

# release_batch.sh sources this before lifting HOLD_START. --check is offline.
if [[ ${MODE:-} == release ]]; then
    python3 -B "${BASH_SOURCE[0]%/*}/release.py" --admission "${PR4A_ADMISSION_OPS:-}" || exit 1
fi
