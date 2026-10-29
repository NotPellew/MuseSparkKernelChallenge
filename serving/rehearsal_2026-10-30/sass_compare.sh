#!/usr/bin/env bash
# Inside the judge image: compare the SASS of each port extension (/port/sgl_msfm_c1b_<tag>) with c1b's
# (/c1b/okc_moe_w4a16_c1b_<tag>). Addresses and the per-module name strings are the only expected differences.
same=0; n=0
for d in /port/sgl_msfm_c1b_*_sm90a; do
  tag=${d#/port/sgl_msfm_c1b_}
  c=/c1b/okc_moe_w4a16_c1b_$tag
  [[ -d $c ]] || { echo "MISSING c1b build for $tag"; continue; }
  so_p=$(ls -t $d/*.so | head -1); so_c=$(ls -t $c/*.so | head -1)
  n=$((n+1))
  # kernels only: drop the header lines and the /*addr*/ prefixes; keep instructions + encodings
  cuobjdump -sass "$so_p" | grep -E "^\s+/\*[0-9a-f]+\*/|Function :" | sed -E 's#^\s+/\*[0-9a-f]+\*/##' > /tmp/p.sass
  cuobjdump -sass "$so_c" | grep -E "^\s+/\*[0-9a-f]+\*/|Function :" | sed -E 's#^\s+/\*[0-9a-f]+\*/##' > /tmp/c.sass
  np=$(grep -c . /tmp/p.sass); nc=$(grep -c . /tmp/c.sass)
  if cmp -s /tmp/p.sass /tmp/c.sass; then same=$((same+1)); echo "IDENTICAL  $tag ($np lines)"
  else echo "DIFFERENT  $tag (port $np / c1b $nc lines)"; diff /tmp/p.sass /tmp/c.sass | head -6; fi
done
# negative control: two different builds must compare DIFFERENT with this pipeline
a=$(ls -d /port/sgl_msfm_c1b_*wgs1*_sm90a | head -1); b=$(ls -d /c1b/okc_moe_w4a16_c1b_*tiny1_okc_epi40*_sm90a | head -1)
cuobjdump -sass "$(ls -t $a/*.so | head -1)" | grep -E "^\s+/\*[0-9a-f]+\*/" | sed -E 's#^\s+/\*[0-9a-f]+\*/##' > /tmp/a.sass
cuobjdump -sass "$(ls -t $b/*.so | head -1)" | grep -E "^\s+/\*[0-9a-f]+\*/" | sed -E 's#^\s+/\*[0-9a-f]+\*/##' > /tmp/b.sass
cmp -s /tmp/a.sass /tmp/b.sass && echo "CONTROL_FAILED (WGS == TINY?)" || echo "control: WGS vs TINY differ ($(grep -c . /tmp/a.sass) vs $(grep -c . /tmp/b.sass) lines)"
[[ $n -gt 0 && $same -eq $n ]] && echo "SASS_IDENTICAL $same/$n" || echo "SASS_MISMATCH $same/$n"
