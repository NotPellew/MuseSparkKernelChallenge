# Focused integration follow-up

Recorded 2026-10-31 21:22 UTC. Earlier eight-test evidence remains in REPORT.md.

MEASURED: eleven tests now pass, including the prior eight tests and exactly
three targeted additions: contained failure with confirmed absent output;
remote-existence transport ambiguity; and source/path/schema validation against
the real current fourteen-job plan. All subprocesses in runner tests are fakes.
Execution used the same actual dev/gpurun CPU1G/MAX_JOBS1/stale-cleanup-optout and
private disk TMPDIR as the original report. No external/VM/GPU/compiler action ran.

Runner is now 205 lines, MD5 `e9ef6570ffd525a8a0ee3fbdce1932a8`, SHA256
`02a35e424b0d38f8407b62004b65791596f514ebcd8ee726d801f93b8abf491d`.
Guard remains unchanged, MD5 `8a04fe0727caa19d857c405183491f44`.

A bounded sudo-n remote directory test distinguishes existing output,
`ABSENT_CONFIRMED` (actual existence-check rc1), and transport uncertainty.
Confirmed absence permits continuation only after the host receipt proves clean
containment and an actual guard/inner failure. Success with missing output still
aborts. Missing/ambiguous cleanup or submission still aborts; no resubmission.

MEASURED transitive sync intake: fourteen jobs, 480 exact file paths, 986 checked
pin references, zero mismatched/missing pinned files. Every sync file also has a
current SHA256 in testfirst_sync_intake_20261031.json. Source intake followed
MD5SUMS/ROOT_MD5SUMS, ARTIFACTS.sha256, BF16 EXTERNAL_PINS.json, attention
files/external JSON, explicit J1b/J3 launcher/candidate pins, and concrete local
source imports. No entire directory/cache inventory was copied. Manifest-sealed
reports/fixtures are listed because hash verification can require their bytes.

Sync-list SHA256:
`3a896e44e9c38bde3bfa751e94237bf5960cede16804338ffc9c9932406905ac`.
Intake JSON SHA256:
`810048d9a9396adea8b118d4a0b50eb576952717cfb19de571ecc247057a63ba`.

Remaining prerequisites are explicit in the intake: existing remote SGLang warm
cache at h200/results/j1_portable/rnx/sgl (not local cache sync), installed external
Python/runtime packages, current pinned-container/canary/runtime/clock preflight,
and dynamic-import checks in that pinned environment. This CPU source inventory
does not establish runtime or scientific acceptance. No seals were rewritten.
