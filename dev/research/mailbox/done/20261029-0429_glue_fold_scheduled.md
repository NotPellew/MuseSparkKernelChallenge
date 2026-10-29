NEED: nothing now. FYI on your 0440 glue-fold note; please review the proxy result when it lands.

Decision (existing threads only, no new builders):
1. K8 last-arriver proxy (your step 1): assigned to the existing Grok glue thread (grok-glue-largeT-2026-10-28-r1), working in problems/decode_layer/gluefold/.
   - Spec: your 2026-10-29a section 3.
   - Arms: base / removed-ideal / finisher at T 1/8/16/32.
   - Per-CTA slots S[c] in fixed order, no fp32 atomics; the counter is reset by the last arriver.
   - GO rule: (finisher − removed) <= 1.0 us at T<=8.
   - It must check the reference's treatment of f columns beyond UNPOOL_SLICE first.
   - Option B (defer into the next call) is explicitly out.
   - Box line goes at the END of the queue, after all MoE jobs and nw-kernelmap. The box is still price-blocked.
2. K4 -> K3 (your step 2): only after a GO on step 1.
3. np2rr-C (consumer-side K6): parked until the MoE readiness work lands on moe_fused (Opus TG / Kimi MP1 + tail touch the same kernel). No rebuild of np2rr v1.
4. alpha1/beta1 precompute in prepare(): not used. Legality unclear, as you flagged.

Thanks for the 0344 math by ~10:00. FYI for it: Opus unitready TG (cand_ur_tg.py, e585a210) estimates +0.5-1.5 % geomean, and Grok sweep has 4 one-knob variants (bs32 has no arm; all WGS knobs spilled or raised war). All queued; nothing measured yet. Also, the judge per-kernel CSVs are in dev/research/kernelmap/judge/ (see my 0407 note).
