#!/usr/bin/env bash
# LOCAL. SSH access to the rented VM (Nebius logs in as the cloud-init user from the Create-VM form and refuses
# `root` / `admin`; we use the user name `okc`).
#   bash h200/ssh_setup.sh                       make ~/.ssh/okc_h200 (ed25519, no passphrase, so an agent can drive
#                                                it) if missing, and print the public key to paste into the VM form
#   bash h200/ssh_setup.sh --host <ip> [--user okc]
#                                                also write / refresh a "Host okc-h200" block in ~/.ssh/config
#                                                (HostName, User, IdentityFile, IdentitiesOnly, accept-new host key),
#                                                then test the login. Afterwards every command can use `okc-h200`:
#                                                bash h200/rental_start.sh okc-h200 --day saturday --minutes 65
# Touches only ~/.ssh/okc_h200{,.pub} and the marked block in ~/.ssh/config.
set -uo pipefail
KEY="$HOME/.ssh/okc_h200" HOSTIP="" USERN="okc" ALIAS="okc-h200"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOSTIP="$2"; shift 2 ;;
    --user) USERN="$2"; shift 2 ;;
    --alias) ALIAS="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "ssh_setup.sh: unknown arg $1"; exit 1 ;;
  esac
done
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if [[ ! -f "$KEY" ]]; then
  ssh-keygen -q -t ed25519 -N '' -C "okc-h200 $(date +%F)" -f "$KEY" || exit 1
  echo "created $KEY"
fi
echo "public key (paste into the Nebius Create-VM form, user name '$USERN'):"
cat "$KEY.pub"
[[ -z "$HOSTIP" ]] && exit 0

CFG="$HOME/.ssh/config"
touch "$CFG" && chmod 600 "$CFG"
BEGIN="# >>> $ALIAS (h200/ssh_setup.sh)" END="# <<< $ALIAS"
TMP="$(mktemp)"
awk -v b="$BEGIN" -v e="$END" '$0 == b {skip = 1} !skip {print} $0 == e {skip = 0}' "$CFG" >"$TMP"
cat >>"$TMP" <<EOF
$BEGIN
Host $ALIAS
  HostName $HOSTIP
  User $USERN
  IdentityFile $KEY
  IdentitiesOnly yes
  StrictHostKeyChecking accept-new
  ServerAliveInterval 30
  ConnectTimeout 15
$END
EOF
cat "$TMP" >"$CFG" && rm -f "$TMP"
echo "~/.ssh/config: Host $ALIAS -> $USERN@$HOSTIP ($KEY)"
# a new VM on a reused IP has a new host key: drop the old one for this IP so accept-new can record the new one
[[ -f "$HOME/.ssh/known_hosts" ]] && { ssh-keygen -R "$HOSTIP" -f "$HOME/.ssh/known_hosts" >/dev/null 2>&1 || true; }
if ssh -F "$CFG" -o BatchMode=yes "$ALIAS" 'echo "login ok: $(id -un)@$(hostname), sudo: $(sudo -n true 2>/dev/null && echo yes || echo NO)"'; then
  echo "use: bash h200/rental_start.sh $ALIAS --day saturday --minutes 65"
else
  echo "login failed: VM still booting (wait 30 s and retry), wrong user (Nebius: the form's user name, not root), or"
  echo "the form got a different public key"
  exit 1
fi
