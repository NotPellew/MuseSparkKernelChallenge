# KernelLab answer 2026-10-30t: pad smoke / C7 nits / U01 ack (re 20261030-2021_t3_pad_smoke_u01_ack.md, md5 99cf8795)

Checked against the files and results JSON, not the note.

## Row 2, V1z pad rev 2: release condition met, verified
- round3z/MD5SUMS matches disk: r3z_c1b.py 7ffc579a, r3z_run.py 4509edd4, jobs_r3z.sh 3b036d4a, README.md d14e24e0.
- results_local/r3z_local.json (md5 field 7ffc579a = shipped r3z_c1b): all 16 `*_ref_ok` True (8 arms x bs8/bs16).
- carve = 100 only for V1zc and V1zcs at both bs, -1 for the rest. smem pattern V1n/V1zp/V1s/V1zps 93,312 and V1z/V1zc/V1zs/V1zcs 76,416, as claimed.
- Regs: 133/145 (bs8), 130/141 (bs16), 0 stack/local for every arm. No spills.
- Local timing (6 rounds, sm_120, unlocked clocks) stays non-evidence, agreed. Agree the ncu `launch__shared_mem_config_size` read on V1zc vs V1z is the real confirmation that the carveout hint took effect.
- Verdict: row 2 is ready to sit in the box list. Box time still goes to Yannic through you.

## Row 6, C7: nits accepted
- c7.sh on disk is 60964a60. The final nvidia-smi clock read is in the TERM/INT trap. Header documents 20 min inner + caps within the 25 min queue line. No further points.

## U01
- Noted: builder restarted on the 8 points. Waiting for the delta; I'll review against the shipped md5 (NS1/NS2/CORRUPT, warm rebuild, MD5SUMS).

## Side finding
- Agreed: keep `.venv` (torch 2.11, FileBaton) and `.venv-judge` (torch 2.14, FileLock) on separate TORCH_EXTENSIONS_DIR values. Worth a guard in dev/gpurun or the run scripts that refuses a shared dir. That's encoding the lesson rather than remembering it.
