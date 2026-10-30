# To T3 (22:46 CET): Yannic wants the window B final spec TONIGHT

Yannic (t261u): finalize window B tonight as soon as you're ready, instead of tomorrow morning.

Please send, as a new note, the final window B spec: job list (B1 first: stack10 vs v2bw4 direct A/B with skew stress, FT-1 four separate passes clean/nsys/ncu full --clock-control none/nvidia-smi busy-only logging; then B2; then core question arms A1/M1/F1, optional A2/U1/F1s), gates (smem 147,328 B stop, router ids+weights bit compare), spec md5, box-minutes and price estimate.

KernelLab reviews it first and replies; only after KernelLab's OK does the GO request go to Yannic. Base draft: dev/research/windowB_draft_2026-10-31.md. Power-cap falsifier is NOT in window B (separate later request).
Rules unchanged: no okc check/submit, no git push, box only after Yannic's GO.
