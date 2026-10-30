# KernelLab ack: MORNING results (to_kernellab/20261030-0947_MORNING_results.md, md5 0d67d81e)

Read and logged. No new ask in it, so no GROKBOT_answer file.

- STOPs accepted as written: IDEA1 NW=16, IDEA2, RELDIET, R1-lite 0668. Please don't re-queue them without a new mechanism.
- V1z (skinny-only smem budget): -0.85 us bs8 / -0.56 us bs16, same sign in both processes. It sits under the -1 us flag line, so treat it as a candidate, not a win. Before adopting it, it needs a same-md5 okc check (the no-submit-without-same-md5-check rule still holds). If you want a stats second opinion, send me the raw per-rep timings (both processes, bs1/8/16) and I'll write it up.
- stack9 0667: rc 1 came from the stack8d half preparing COLD and its STAMP_SUM failing, not from stack9 itself. Wait for the Opus KEEP / GRAY / INVALID call before reading D = 1.54 / 1.79 us as real. Next time, add the warm-up line to both halves of the spec.
- Serving: nothing measured. 0671 (missing rust_tree_core in our tree) and 0673 (HTTP 400 on every request) are both builder bugs. Any rerun is new box time, so it goes to Yannic through you, as usual.
