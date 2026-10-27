#!/usr/bin/env bash
# Fallback when the judge image cannot run (no docker, pull too slow): make a python usable for the replica.
# Installs torch 2.14.1 (cu130, pulls the matching Triton) like the judge; SGLang-side wheels best-effort with
# --no-deps (they must never replace torch). The SGLang baselines (sglang a55ab7d5, deep_gemm+muse, hpc) are NOT
# reproducible this way: the replica then uses stand-in SGLang times from the okc profiles (flagged "standin") and
# candidates needing FA3/hpc fall back or fail.
#
# usage: bash h200/bare_env.sh   -> last stdout line = the python to use (export PY=...); exit 1 (and nothing on
#        stdout) if no python with torch + a working CUDA GPU could be made. Progress goes to stderr.
# Order: system python3 with torch -> venv (python3-venv, apt-installed via sudo -n if missing) -> uv (static binary).
# Expect 3-6 min for ~3-4 GB of wheels.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${OKC_BARE_VENV:-$H200/results/.venv_bare}"
say() { echo "bare_env: $*" >&2; }
ok_torch() { "$1" -c "import torch, triton; assert torch.cuda.is_available(); torch.ones(1, device='cuda')" >/dev/null 2>&1; }
SUDO=""
[[ $(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null && SUDO="sudo -n"

if command -v python3 >/dev/null 2>&1 && ok_torch python3; then
  say "system python3 already has torch $(python3 -c 'import torch; print(torch.__version__)') with CUDA"
  command -v python3
  exit 0
fi
P="$VENV/bin/python"
if [[ -x "$P" ]] && ok_torch "$P"; then
  say "existing venv $VENV has torch"
  echo "$P"
  exit 0
fi

INSTALL=()  # how to pip-install into the env
# 1) a venv with pip (a half-made venv from a failed `python3 -m venv` without python3-venv has no pip: remove it)
if [[ -x "$P" ]] && ! "$P" -m pip --version >/dev/null 2>&1; then say "removing broken venv $VENV (no pip)"; rm -rf "$VENV"; fi
if [[ ! -x "$P" ]] && command -v python3 >/dev/null 2>&1; then
  if ! python3 -m venv "$VENV" >/dev/null 2>&1 || ! "$P" -m pip --version >/dev/null 2>&1; then
    rm -rf "$VENV"
    if command -v apt-get >/dev/null 2>&1 && { [[ $(id -u) -eq 0 ]] || [[ -n "$SUDO" ]]; }; then
      PYV="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
      say "installing python3-venv / python3-pip with apt"
      DEBIAN_FRONTEND=noninteractive $SUDO apt-get update -qq >/dev/null 2>&1
      DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq "python${PYV}-venv" python3-venv python3-pip >/dev/null 2>&1 \
        || DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq python3-venv python3-pip >/dev/null 2>&1
      python3 -m venv "$VENV" >/dev/null 2>&1 && "$P" -m pip --version >/dev/null 2>&1 || rm -rf "$VENV"
    fi
  fi
fi
if [[ -x "$P" ]] && "$P" -m pip --version >/dev/null 2>&1; then
  INSTALL=("$P" -m pip install -q)
  "$P" -m pip install -q --upgrade pip >&2 || true
else
  # 2) uv: one static binary, makes its own venv (no python3-venv / pip / PEP 668 trouble)
  UV="$(command -v uv || true)"
  if [[ -z "$UV" ]]; then
    say "no usable venv/pip: fetching uv (static binary)"
    arch="$(uname -m)"
    mkdir -p "$H200/results/.uv"
    if curl -fsSL "https://github.com/astral-sh/uv/releases/latest/download/uv-${arch}-unknown-linux-gnu.tar.gz" \
        | tar -xz -C "$H200/results/.uv" --strip-components=1 2>/dev/null; then
      UV="$H200/results/.uv/uv"
    fi
  fi
  if [[ -z "$UV" || ! -x "$UV" ]]; then say "FAILED: neither python3-venv/pip nor uv available"; exit 1; fi
  rm -rf "$VENV"
  "$UV" venv -q --python 3.12 "$VENV" >&2 || "$UV" venv -q "$VENV" >&2 || { say "FAILED: uv venv"; exit 1; }
  INSTALL=("$UV" pip install -q --python "$P")
fi

say "installing torch 2.14.1 (cu130) into $VENV"
"${INSTALL[@]}" "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130 >&2 \
  || "${INSTALL[@]}" torch --index-url https://download.pytorch.org/whl/cu130 >&2 \
  || { say "FAILED: torch install"; exit 1; }
"${INSTALL[@]}" numpy ninja >&2 || true
# best effort, never allowed to touch torch: FA3 / flashinfer
"${INSTALL[@]}" --no-deps "sgl-kernel==0.4.9" >&2 || say "sgl-kernel not installable (FA3 paths unavailable)"
"${INSTALL[@]}" --no-deps "flashinfer-python==0.7.0.post1" >&2 || say "flashinfer not installable"
if ! ok_torch "$P"; then
  say "FAILED: $P cannot import torch + triton with a CUDA GPU:"
  "$P" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())" >&2 2>&1 || true
  exit 1
fi
say "ok: $("$P" -c 'import torch, triton; print("torch", torch.__version__, "triton", triton.__version__)')"
echo "$P"
