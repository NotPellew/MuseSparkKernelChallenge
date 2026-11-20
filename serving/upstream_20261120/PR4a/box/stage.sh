#!/usr/bin/env bash
# CPU-only staging. Carry the four exact snapshots and the short merge-base history.
set -Eeuo pipefail
box=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd "$box/../../../.." && pwd -P)
source "$box/config.sh"
source "$repo/$packet_rel/pins.sh"
sgl=$repo/serving/sglang_upstream
bash "$repo/$packet_rel/run.sh" --check "$repo" "$sgl"
[[ ! -e "$box/stage" ]] || { echo 'stage already exists' >&2; exit 3; }
tmp=$(mktemp -d "$box/.stage.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR=$tmp
gr() { git --no-lazy-fetch -C "$sgl" "$@"; }
gr rev-list --boundary "$BASE" "$WGS" "$HUMMING" "^$HUMMING_BASE" > "$tmp/commits"
sed -n 's/^-//p' "$tmp/commits" > "$tmp/shallow"
grep -Fxq "$HUMMING_BASE" "$tmp/shallow"
{
    sed 's/^-//' "$tmp/commits"
    for rev in "$BASE" "$WGS" "$HUMMING" "$HUMMING_BASE"; do
        gr rev-parse "$rev^{tree}"
        # git archive's attribute walk also reads objects outside its pathspec.
        gr ls-tree -r -t "$rev" | awk '$2 == "tree" || $2 == "blob" {print $3}'
    done
} | LC_ALL=C sort -u | gr pack-objects --stdout --threads=1 --compression=3 --no-reuse-delta > "$tmp/sglang.pack"
rm "$tmp/commits"

# Explicit public index and target tags for the B image's linux/amd64 CPython 3.12.
if [[ $# == 2 && $1 == --reuse-wheels ]]; then
    cp -a --reflink=auto -- "$(realpath "$2")" "$tmp/wheels"
elif [[ $# == 0 ]]; then
    mkdir "$tmp/wheels"
    PIP_CONFIG_FILE=/dev/null python3 -m pip --isolated --disable-pip-version-check --no-cache-dir download \
        --index-url https://pypi.org/simple --only-binary=:all: --no-deps \
        --platform manylinux_2_28_x86_64 --platform manylinux_2_24_x86_64 \
        --platform manylinux2014_x86_64 --platform linux_x86_64 \
        --implementation cp --python-version 3.12 --abi cp312 \
        --dest "$tmp/wheels" -r "$box/requirements.txt"
else
    echo 'usage: stage.sh [--reuse-wheels VERIFIED_WHEEL_DIRECTORY]' >&2
    exit 3
fi
mv -T "$tmp" "$box/stage"
