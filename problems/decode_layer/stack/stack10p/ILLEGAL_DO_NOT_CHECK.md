# ILLEGAL: do not `okc check` or `okc submit` these files

- `cand_stack10p.ILLEGAL.py` (was `cand_stack10p.py`, md5 7b6865d4)
- `cand_stack10po.ILLEGAL.py` (was `cand_stack10po.py`, md5 3906e602)

Both start a child process in `prepare()` (`subprocess.Popen([sys.executable, "-c", _NP_PREWARM_SRC], ...)` in `_np_prewarm_start`) and later kill it with `os.killpg`.
`problems/decode_layer/TASK.md:105`, quoted exactly:

> - **Checked before running.** A submission is rejected if it patches timing, reads harness frames, touches harness I/O or secrets, edits loaded modules, imports the reference, starts processes or uses the network.

Each file now raises `ImportError("illegal: starts process ...")` on its second line, so loading it fails loudly.
`make_stack10p.py` no longer generates them; it generates only `cand_stack10o.py`, which stays LEGAL (device-side O1 epilogue gate, no process, no cache).

The legal replacement is `cand_stack10qp.py` (prewarm only) and `cand_stack10q.py` (prewarm + O), built by `make_stack10q.py`. They compile the same module list in the main process, synchronously, at the start of `prepare()`.
Write-up: `dev/research/prepare_prewarm_legal_2026-10-31.md`.
