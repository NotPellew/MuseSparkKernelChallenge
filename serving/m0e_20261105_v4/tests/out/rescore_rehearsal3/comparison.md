# Rescoring rehearsal 3's REAL receipts with the v4 stage 2b scorer (no GPU; MEASURED)

Three scorings of the same receipts: ORIGINAL = the gate/score json the rehearsal wrote (v3 scorer, original path);
V3-COPY = v3's scorer on a /tmp copy; V4-COPY = v4's scorer on another /tmp copy. The copies' only difference from the
original is their path, which the client-command check embeds (--save-ids <results>/02b_tiny/<arm>/ids_<load>.json).

## stock_a: original 1, v3-copy 3, v4-copy 3 findings
- package findings: original [], v3-copy [], v4-copy []
- v4-copy == v3-copy (paths normalised): True
- v3-copy minus original (relocation only): ["stock_a c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "stock_a c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ..."]
- original minus v3-copy: []
- original findings: ['server: stock_a: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh']

## stock_b: original 1, v3-copy 3, v4-copy 3 findings
- package findings: original [], v3-copy [], v4-copy []
- v4-copy == v3-copy (paths normalised): True
- v3-copy minus original (relocation only): ["stock_b c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "stock_b c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ..."]
- original minus v3-copy: []
- original findings: ['server: stock_b: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh']

## patched: original 3, v3-copy 5, v4-copy 5 findings
- package findings: original [], v3-copy [], v4-copy []
- v4-copy == v3-copy (paths normalised): True
- v3-copy minus original (relocation only): ["patched c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "patched c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ..."]
- original minus v3-copy: []
- original findings: ['server: patched: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh', "log: patched: want exactly one per-rank summary '[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)', ", 'log: patched: want 2 per-layer refusals by _check_ep, found 0']

## final: original 6, v3-copy 12, v4-copy 12 findings
- package findings: original [], v3-copy [], v4-copy []
- v4-copy == v3-copy (paths normalised): True
- v3-copy minus original (relocation only): ["stock_a c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "stock_a c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "stock_b c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "stock_b c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "patched c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ...", "patched c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency' ..."]
- original minus v3-copy: []
- original findings: ['server: stock_a: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh', 'server: stock_b: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh', 'server: patched: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh', "log: patched: want exactly one per-rank summary '[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)', ", 'log: patched: want 2 per-layer refusals by _check_ep, found 0', 'handoff: MemAvailable 25872 MiB < 180000']

v4 final verdict label: STAGE 2 FAIL (output match: not informative; not agreement evidence); agreement {"c1": {"turns": 3, "stock_a_vs_stock_b": 0, "patched_vs_stock_a": 0, "patched_vs_stock_b_report_only": 0, "rule": "patched_vs_stock_a >= stock_a_vs_stock_b; stock_a_vs_stock_b == 0: not informative (STAGES.md 423953bf)", "status": "not informative"}, "c4": {"turns": 12, "stock_a_vs_stock_b": 0, "patched_vs_stock_a": 0, "patched_vs_stock_b_report_only": 0, "rule": "patched_vs_stock_a >= stock_a_vs

## What the v4 rule (a)-(f) saw on the real records (MEASURED)
- facts from setup: image_pkg /sgl-workspace/sglang-muse-spark/python/sglang, overlay_pkg /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/overlay/python/sglang, so_image {'srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so': 'f9ad03012f47fed0d5593cbb6662b8e1', 'srt/rust_extensions/_grpc.cpython-312-x86_64-linux-gnu.so': '79b1e7aa5deb591e355ca1535c4a5902', 'srt/rust_extensions/_multimodal.cpython-312-x86_64-linux-gnu.so': '30aed94ee3c2c2ab7d8ba6f6d1765f2a', 'srt/rust_extensions/_server.cpython-312-x86_64-linux-gnu.so': '15a1b7ab1cf5122bfffbfa5ebc428549'}
- stock_a: (a) processes [(262, 'python3 -m sglang.la', None, 'readable', 517), (308, '/opt/sglang/bin/pyth', None, 'readable', 10), (309, 'sglang::scheduler', None, 'readable', 530), (310, 'sglang::detokenizer', None, 'readable', 512)]
  (d) schedulers [309], its package maps ['/sgl-workspace/sglang-muse-spark/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so'] (want root /sgl-workspace/sglang-muse-spark/python/sglang)
  (e) raw package files ['/sgl-workspace/sglang-muse-spark/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so'] == aggregate ['/sgl-workspace/sglang-muse-spark/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so']: True
  (f) aggregate md5s ['f9ad03012f47fed0d5593cbb6662b8e1'] vs so_image ['f9ad03012f47fed0d5593cbb6662b8e1', '79b1e7aa5deb591e355ca1535c4a5902', '30aed94ee3c2c2ab7d8ba6f6d1765f2a', '15a1b7ab1cf5122bfffbfa5ebc428549']
  proof_problems -> []
- stock_b: (a) processes [(703, 'python3 -m sglang.la', None, 'readable', 517), (744, '/opt/sglang/bin/pyth', None, 'readable', 10), (745, 'sglang::scheduler', None, 'readable', 530), (746, 'sglang::detokenizer', None, 'readable', 512)]
  (d) schedulers [745], its package maps ['/sgl-workspace/sglang-muse-spark/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so'] (want root /sgl-workspace/sglang-muse-spark/python/sglang)
  (e) raw package files ['/sgl-workspace/sglang-muse-spark/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so'] == aggregate ['/sgl-workspace/sglang-muse-spark/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so']: True
  (f) aggregate md5s ['f9ad03012f47fed0d5593cbb6662b8e1'] vs so_image ['f9ad03012f47fed0d5593cbb6662b8e1', '79b1e7aa5deb591e355ca1535c4a5902', '30aed94ee3c2c2ab7d8ba6f6d1765f2a', '15a1b7ab1cf5122bfffbfa5ebc428549']
  proof_problems -> []
- patched: (a) processes [(890, 'python3 -m sglang.la', '/var/tmp/m0e3reh_uMu3vK/scratch/stage2b/overlay/python', 'readable', 517), (931, '/opt/sglang/bin/pyth', '/var/tmp/m0e3reh_uMu3vK/scratch/stage2b/overlay/python', 'readable', 10), (932, 'sglang::scheduler', None, 'readable', 530), (933, 'sglang::detokenizer', None, 'readable', 512)]
  (d) schedulers [932], its package maps ['/var/tmp/m0e3reh_uMu3vK/scratch/stage2b/overlay/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so'] (want root /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/overlay/python/sglang)
  (e) raw package files ['/var/tmp/m0e3reh_uMu3vK/scratch/stage2b/overlay/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so'] == aggregate ['/var/tmp/m0e3reh_uMu3vK/scratch/stage2b/overlay/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so']: True
  (f) aggregate md5s ['f9ad03012f47fed0d5593cbb6662b8e1'] vs so_image ['f9ad03012f47fed0d5593cbb6662b8e1', '79b1e7aa5deb591e355ca1535c4a5902', '30aed94ee3c2c2ab7d8ba6f6d1765f2a', '15a1b7ab1cf5122bfffbfa5ebc428549']
  proof_problems -> []
