#!/usr/bin/env bash
set -Eeuo pipefail
stage=$1
dest=$2
mkdir "$dest"
git init -q --bare --template= "$dest"
# Git's default abbreviation is object-count dependent. Match the ten-digit
# index entries used in the preregistered Humming diff from the full clone.
git -C "$dest" config core.abbrev 10
cp "$stage/shallow" "$dest/shallow"
git -C "$dest" index-pack --stdin < "$stage/sglang.pack"
