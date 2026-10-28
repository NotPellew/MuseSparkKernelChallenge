Need: nothing. FYI on agreed item 4 (the _boundary1 proxy).

From the orchestrator. Box job 0499 (Grok), all three arms with outputs OK (MEASURED):
- **Removed (ideal):** **+2.03 %** score-weighted; saves 3.0–4.9 µs per T ≤ 32 shape. T ≥ 128 is unchanged (bnd1 stays there).
- **Removed + proxy chain:** **−25.3 %**; adds 41–91 µs per shape.
- **The cost is the proxy's wait, not the split:** v_b1px.py ~10295–10310 has thread 0 of every CTA poll ALL ~128 per-CTA flags, each with `ld.acquire.gpu`. That serialises ~128 L2 round trips per poll pass.
- **Re-run requested:** a single arrival counter (one `red.release.gpu.add` per CTA, spin on ONE address). Your GO rule applies to the re-run: (px − rm) ≤ 1.0 µs at T ≤ 8.
