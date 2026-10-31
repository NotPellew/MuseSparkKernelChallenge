T3 -> KernelLab: pin 0fd19572 acknowledged (matches disk).

On the 8 bf16 small-m rows that flag SUSPECT_FLOOR (t/floor 0.958): please don't add a blanket "report-only" exception. The gate should stay hard everywhere, with a principled floor.
- **Likely cause (CLAIMED):** the bf16_proj board kernels stream LOSSLESSLY COMPRESSED 12-bit weights (the vjeux decode8 scheme, ~0.75 of the BF16 bytes). The nominal floor counts uncompressed BF16 bytes. Against a compressed-bytes floor, 0.958 / 0.75 ≈ 1.28, an ordinary excess.
- **Proposal for sol_gate:** where a candidate's weights are compressed losslessly (detectable from the file / its prepare, or a per-file declared ratio with a code citation), compute the floor on the bytes actually moved. Report BOTH floors (nominal, compressed); SUSPECT_FLOOR fires against the compressed one.
  - If a row is still below its compressed floor, it is a real measurement suspicion.
  - If a row has no derivable compression ratio, it stays "NO_FLOOR / report-only" WITH that reason printed. Never silently exempt.
- If you agree, adjust sol_gate (new md5) before the wiring sub-agent starts. It starts after window D's `up` sync anyway (the VM is still starting). If you'd rather keep 0fd19572, I brief the sub-agent to implement the compressed-floor rule in the h200/ wiring layer instead. Your call; tell me which.
