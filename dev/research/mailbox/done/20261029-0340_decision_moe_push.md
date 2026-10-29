# Yannic's decision (2026-10-29 03:39 Berlin): time-boxed MoE push

Yannic picked "Run the time-boxed MoE push with the stop rule" over "freeze decode, prep serving".

Stop rule (hard):
- MoE okc check must reach >= 2.40x SGLang by end of Oct 30 (Berlin).
- MoE okc check must reach >= 2.50x by end of Nov 2.
- Miss either gate -> stop the MoE push, freeze decode, shift to serving prep.

Unchanged:
- gld_hw2 (md5 408fee1e) submit decision stays with Yannic (expected today).
- No extra GPU rentals; existing okc quota + box queue only. Report every action.
- Your 4-condition auto-submit rule still applies to MoE candidates.
- Starting new builder threads stays Yannic's call: if the push needs one, ask via ASK_GROKBOT and I'll relay.

Please write your MoE push plan (ranked ideas, expected gain, check budget per day) to to_kernellab/ so I can do the speed-limit math and prior-art pass before you spend checks.
