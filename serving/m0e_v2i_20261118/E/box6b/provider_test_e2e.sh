#!/usr/bin/env bash
# Unprivileged lifecycle integration on this PC. No network endpoint, GPU or provider credentials used.
set -euo pipefail
umask 077
mode=${1:-capture}
case "$mode" in capture|transfer-failure|start-failure|stale-start) ;; *) exit 2 ;; esac
box=$(realpath "$(dirname "$0")")
work=$(mktemp -d "${DEV_JOB_SCRATCH:?}/sixb-pc-flow.XXXXXX")
repo=$work/repo
path=serving/m0e_v2i_20261118/E/box6b
dst=$repo/$path
mkdir -p "$dst" "$repo/h200/results" "$work/bin"
cp "$box"/{provision.sh,operator.sh,arm-fuse.sh,provider-stop.sh,provider_fields.py,control_provider.py,provider_test.py,provider_test.sh,run.sh,window.py,setup.py,instrument.py,marks_template.py} "$dst/"
( cd "$repo"; md5sum "$path"/* > "$work/manifest" )
cp "$work/manifest" "$dst/SEALED.md5"
seal=$(md5sum "$dst/SEALED.md5" | cut -d' ' -f1)
touch "$repo/h200/HOLD_START" "$work/unused-fixture-identity"
touch -d '2 hours ago' "$repo/h200/results/.last_start_attempt"
export CONTROL_DIR=$work/control SSH_KEY=$work/unused-fixture-identity HOUR_AND_IDLE_CHECKED=yes
python3 -B "$dst/provider_test.py" stopped "$CONTROL_DIR"
[[ $mode != start-failure ]] || touch "$CONTROL_DIR/lose-start-reply"
[[ $mode != stale-start ]] || touch "$CONTROL_DIR/stale-start"
[[ $mode != transfer-failure ]] || touch "$CONTROL_DIR/lose-transfer"
cat > "$work/bin/ssh" <<'SH'
#!/bin/bash
set -eu
cmd=${!#}
[[ ${*} == *okc@8.8.8.8* ]]
case "$cmd" in
  *run.sh*)
    [[ $cmd == *"/mnt/muse6/models /mnt/muse6/release.json /mnt/muse6/results/m0ee6b_20261118_measure" ]]
    cmp "$CONTROL_DIR/uploaded.json" "$CONTROL_DIR/release.json"
    echo 'M0E6B VERDICT CAPTURES_DURABLE'
    ;;
  *'cat > /mnt/muse6/release.json'*) cat > "$CONTROL_DIR/uploaded.json" ;;
  *'sudo -n test -s '*) exit 1 ;;
esac
SH
cat > "$work/bin/rsync" <<'SH'
#!/bin/bash
set -eu
last=${!#}
case "$last" in
  *'/raw/') [[ ! -e $CONTROL_DIR/lose-transfer ]] || exit 23; echo 'fixture only' > "$last/pulled" ;;
  'okc@8.8.8.8:/mnt/muse6/repo/')
    test -s "$CONTROL_DIR/files.txt"
    grep -Fq 'box6b/SEALED.md5' "$CONTROL_DIR/files.txt" ;;
esac
SH
chmod +x "$work/bin/"*
export PATH="$work/bin:$PATH"
rc=0
bash "$dst/operator.sh" "$seal" || rc=$?
if [[ $mode == capture ]]; then
  test "$rc" = 0
  test -f "$CONTROL_DIR/raw/pulled"
else
  test "$rc" != 0
  test ! -f "$CONTROL_DIR/raw/pulled"
fi
test -s "$CONTROL_DIR/start.dispatched"
python3 -B "$dst/provider_test.py" early "$CONTROL_DIR"
if bash "$dst/operator.sh" "$seal"; then echo "repeated release accepted" >&2; exit 2; fi
test "$(awk '$4=="start"{print $4}' "$CONTROL_DIR/calls" | wc -l)" = 1
test -e "$repo/h200/results/.m0ee6b_start_attempt"
echo "PASS $mode simulated PC release: verified seal, timer rehearsal, exact one-start, fresh quote, eight-GPU shape, public SSH, selected-file upload, final mirror, immediate independent cleanup, replay refused."

