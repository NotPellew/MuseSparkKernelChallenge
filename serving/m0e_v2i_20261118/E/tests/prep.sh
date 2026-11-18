#!/bin/bash
# Prepare an empty managed scratch directory for an independent local rerun.
set -euo pipefail
p=$(realpath "$(dirname "$0")/..")
s=${DEV_JOB_SCRATCH:?}
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
mkdir "$s/base" "$s/b"
curl --disable --fail --silent --show-error --location \
    https://codeload.github.com/sgl-project/sglang/tar.gz/297e54fd -o "$s/base.tgz"
(cd "$s" && echo '585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591  base.tgz' | sha256sum -c -)
for directory in "$s/base" "$s/b"; do tar -xzf "$s/base.tgz" --strip-components=1 -C "$directory"; done
(cd "$p/../B" && echo '8f97133774f5acf97cd6e2a034392291  patch.diff' | md5sum -c -)
patch --directory "$s/b" --batch --silent --fuzz=0 -p1 < "$p/../B/patch.diff"
python3 -m venv "$s/lint"
"$s/lint/bin/pip" --disable-pip-version-check install --no-cache-dir \
    ruff==0.15.1 isort==7.0.0 codespell==2.4.1 clang-format==20.1.7
python3 -B "$p/tests/package.py"
python3 -B "$p/tests/pins.py"
