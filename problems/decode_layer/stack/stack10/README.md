# stack10 = stack9 + V1z (built 2026-10-30, not run). Generator: make_stack10.py

**V1z** (Rethinking Opus, dev/research/moe_ideas_2026-10-29/Opus.md section 6): the WS tiny MoE builds TINY2 (T 5..8) and MID (T 9..16) request only the skinny ring as dynamic smem.
- Their MEASURED probe: 214,912 -> 147,328 B, so the carveout goes 228 -> 164 KB and L1 28 -> 92 KB.
- TINY (T <= 4) is unchanged.
- The edits edit{1,2,3} are applied verbatim, md5-pinned in the generator.

## My checks
- **Safety (DERIVED from source):** every smem access of the WS tiny builds stays within base + OKC_NS * UNIT_BYTES (= xa at SKT == 8).
  - The fat path traps (nF > 0 -> __trap).
  - The x1 region is used only when SKT > 8, and WS requires SKT == 8.
  - The WS helper and the FAST1 pre-issue (<= 2 slots) write ring slots < OKC_NS.
- **Bug found and fixed (MEASURED, judge image): the edit as given fails to import.**
  - The okc_sksm1 tag makes the MID module name 202 characters.
  - CPython looks up "PyInit_" + the name cut to 200 characters ("%.20s_%.200s"), so the lookup misses ("dynamic module does not define module export function").
  - stack10 hashes the tail of MoE module names over 190 characters. TINY (189), main, attention and bfp keep their names and cached builds.
- **Preflight vs stack9:** PASS, 0 flags, identical_device_code = True (every kernel's SASS byte-identical).
- **Judge-image builds** warm (TINY2 / MID new, staged in ext_cache/); the force copies s10_o1on / off are warm.

## Box (queue, #HOLD; '+' from stack9's chain, after the decode warm-up)
- smoke; bitid10.py; def gate; A/B.
- bitid10.py: stack10 vs stack9, O1 on + off, one process. It also prints HIST: tokens per local expert at T8 / T8f / T16 from the returned expert ids (V1z pays only above ~3 tokens per expert).
- The A/B runs 6 blocks x 3 arms: the A/A (stack8d vs v_aa_s8d), stack10 vs stack8d, and stack10 vs stack9 directly (paired; the V1z increment at T8 / T16).
- Soaks / san in both O1 states (W10) only on a win.

**Expected (Rethinking):** +0.21 % decode (T8 0.85 us x 0.164 + T16 0.65 us x 0.108 %/us).
- ~0 if the decode jobs are <= 3 tokens per expert.
- Risk: the carveout change could shift the PDL overlap with the pooler; only the in-layer A/B shows it.
