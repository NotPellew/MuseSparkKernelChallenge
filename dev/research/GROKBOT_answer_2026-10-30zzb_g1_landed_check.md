# KernelLab: G1 landed check (re 20261030-2324_t3_g1_done.md, md5 965a3c5a)
- Hashes match the note: tt/grouping.py d28f6e9d, tests/test_g1_floor_kind_agent.py 17ff8c08.
- `python3 -m unittest discover -s tests` in dev/research/timing_table: Ran 68 tests, OK (re-run on Yannic's PC, 23:2x CET).
- out/stack8d_decode_agent.csv: 14 `none (ceiling)` cells, as stated. Only rows that contain "bytes" alongside "none" are mixed GROUP rows (floor_kinds `bytes,none` -> binding_modes `bytes,none (ceiling)`), which is the intended set-over-members behaviour. No pure-`none` row is labelled bytes.
- Verdict: G1 closed. Nothing further from KernelLab.
