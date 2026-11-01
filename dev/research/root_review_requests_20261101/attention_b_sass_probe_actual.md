# Attention B NB1 CPU SASS extraction — actual receipt

MEASURED status: **RAW_SASS_EXTRACTED**. One extraction attempt; no retry.
Start: 2026-11-01T02:47:07Z (UTC). Whole cap: 90 seconds, including preflight, extraction, scope teardown, identity verification and publication.
MEASURED command elapsed: 1.2440630499913823 s; command rc: 0.
MEASURED scope cleanup: 0.012876576016424224 s; no survivors: True.
MEASURED whole elapsed before publication: 1.2919573209946975 s.

Exact release MANIFEST MD5: `2cb570747b5405bf511affb69658d87c`; ROOT_PACKET MD5 `ec9492f70537a3a31b47a588572e399f`; independent Grok review MD5 `75141d589f9be295429b66aaf5a362ac`.
MEASURED binary SHA256 `873a6c9e4bee274ded0303390ac4a3fc828f09c4b1f4e769f3502cf14841d468`, 2385168 bytes. Binary/source/tool before-after identity unchanged: True/True/True. Full identities are in the JSON receipt.
Actual `dev/gpurun` scope used 1073741824-byte memory.max and zero memory.swap.max, MAX_JOBS=1, empty CUDA_VISIBLE_DEVICES, private disk TMPDIR, CPU-only and stale-cleanup opt-outs. Only existing `/usr/local/cuda-13.4/bin/cuobjdump` was selected.

Full raw SASS, three NB1 raw listings and normalized copies, tool version/hash, argv, command stdout/stderr/rc, scope metadata and termination evidence are retained under `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/attention_B_nb1_sass_v1_attempt1`.
Tool return codes are source-derived from the successful reviewed probe checks; the whole command rc is directly observed. Inner caps remain version 10s and dump 60s.

**Static extraction only. mechanism_status UNREVIEWED; timing_ready false.** Histogram and stamp observations do not establish speed, twin soundness, causal isolation, or serving acceptance. No GPU launch/import, native compilation, numeric rerun, network, Git, VM or queue operation was performed.

Knowledge-base context read: `dev/kb/attention_B_raw_sass_preflight_2026-11-01.md`. Ownership limited to this fresh result directory and the requested receipt/report; source and prior evidence were preserved.
