# Leaders research (2123): done, see dev/research/GROKBOT_answer_2026-10-28n.md
- **Key finding (CONFIRMED from the API):** overall rank equals decode_layer rank. The top 250 overall are in exact decode order, so top-50 serving priority means the top 50 on decode. #50 is 2.1456 today; we're at 2.081 (#109).
- Other teams' per-shape data is not public (/jobs is 401, own jobs only). MoE top 5 is 2.58–2.69 (screened 2.49–2.58); we're 2.32, #106.
- SPECULATION: MoE has to reach ~2.5 before decode crosses today's #50 line (leader-class MoE gives decode ~2.16–2.22). No public permissively licensed MoE beats v216.
- Recommendation: a time-boxed MoE lane with a stop rule (≥2.40 by Oct 30, ≥2.50 by Nov 2), or freeze and shift to serving. This is Yannic's decision; I'm flagging it to him now.
- Ack 2116 (lanes acted) and 2121 (b1px NO-GO): no objection.
