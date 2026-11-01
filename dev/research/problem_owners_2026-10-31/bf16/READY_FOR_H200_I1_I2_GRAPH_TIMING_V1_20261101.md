# READY FOR H200 TEST — I1/I2 real graph timing

Two SEPARATELY selectable new timing packets. Each has NEW independent exact
Grok PASS + final owner source/CLI acceptance. Cap **2520s per selected packet**;
no second-review hold, no automatic rerun. Root owns live price<2/exclusivity/
clock admission/VM/queue/HOST deadline/container teardown/fetch/stop.

- Release envelope `graph_timing_release_v1/`: SHA256 `25ab39bbf2b329265b2c8f70ee901d59657620caf245f4aef3c66cff52fc3403`, MD5 `73a99ff8e759f267e9c39649f0068e66`.
- I1 manifest MD5 `0cfcaa84f717c065bb50b3d6002886bb`, SHA256
  `19746972fc6a8c3be71a86c2f7e582228dacda6232c0a5b09a9d1a14a85f826c`,38payloads.
- I2 manifest MD5 `7f42f99562501863d2b99414d6bcd200`, SHA256
  `02b6d4fc4658af71717139c79f6507fa372749583a0b5dd3a6d205c28a284087`,36payloads.
- Independent review `graph_timing_grok_review_v1/REVIEW.md`, SHA256 `40d708b73cc288427614c959fcff01a05d9f3f4593df0782099ea8b39f52be18`;
  review inventory SHA256 `c9f263dc11299563f84f96e76806bb72f0f94b58b813970d8732a936622aea59`,12payloads. No High/Medium blocker.

Exact root-only commands (repo cwd, fresh absent outputs):

```sh
python3 dev/research/problem_owners_2026-10-31/bf16/graph_timing_v1/entry.py --packet I1 --binary h200/results/testfirst_recovery_20261101T0055Z_control/recovered_bf16_i1/build/bf16_tinyo_v2_2ce16cb04921.so --output h200/results/bf16_graph_timing_v1_I1_20261101T023650Z --seal-md5 0cfcaa84f717c065bb50b3d6002886bb
python3 dev/research/problem_owners_2026-10-31/bf16/graph_timing_v1/entry.py --packet I2 --binary h200/results/testfirst_recovery_20261101T0055Z_jobs/bf16-i2-sidecar-o8_packet/build/bf16_i2_o8_d54e66441272.so --output h200/results/bf16_graph_timing_v1_I2_20261101T023650Z --seal-md5 7f42f99562501863d2b99414d6bcd200
```

Execute ONLY selected packets. `STAGING_FILES.json` lists exact files and fetched
native binaries; no whole ignored results sync. I1 binary SHA256
9232dd547799b639414e0affa0c51134129de47d8dc029fb7b5b63e05bfd5a1e, I2
05a3d978cfe6f4cccb158202129a2ef4b24f2cfc24f328f57c12f25da18265f7.
Reuse binary; ABI/load failure INVALID, NO compiler fallback. Each ONCE absent
at owner final. Never delete a claim or rename a result for another draw.

Warm1 →clean18 (six balanced A/B/AA orders, fresh processes) →profile4 A/B/B/A
→exports4 →analysis1. 8192 cold-L2 replays,1GiB flush floor, actual >L2 readback,
gross graph events/no fixed subtraction, paired CI/1% band/A/A stability, original
checker/path/no-fallback and actual native-image/mapping gates. Actual supported
1830SM/3201memory readback and100ms P4/ten busy samples must pass. Both-arm nsys
is separate, mandatory; operation/queue/gap/lane/time-moved outputs come from raw
profiles, not invented phases. Runtime schema/demangling/kernel-name/clock/ABI
premises remain UNRUN and fail closed; no threshold rescue.

MANDATORY interpretation: `graph_timing_release_v1/INTERPRETATION.md`. The known
Low989TF/s label is not an I1/B FP32 SIMT compute floor; SIMT peak stays null,
no hard floor gate, raw values unchanged. nsys is descriptive, HBM traffic
unmeasured, driver SASS unauthenticated. No official full-shape/race/scored/serving
qualification or speed claim follows from prior contacts. These are NEW timing
experiments, not old I1/I2 correctness reruns. I3 compiler-exec count UNKNOWN.
No owner native/compiler/GPU/VM/queue/git actions; all prior seals/results retained.
