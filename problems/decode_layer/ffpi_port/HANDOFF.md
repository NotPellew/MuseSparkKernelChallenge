# Decode port of the MoE holes FFPI (WGS final pass 2 from smem). HANDOFF (Opus #1, 2026-10-29)

Yannic approved the port (decode T >= 32: d32 / v16 / v32) once FFPI wins its standalone MoE A/B vs c1b
(problems/moe_w4a16/holes, cand_ffpi.py b13c6952; lines opus-ffpi-smoke / -ab on #HOLD for KernelLab).

## Files
- `make_ffpiport.py <base> -o <out>`: applies make_ffp.py's in-place hunks (single source) to any decode base whose WGS final
  is c1b's text, adds `#define OKC_FFP 1` before OKC_WGSFINSS, renames the one okc_moe_w4a16 load_inline module (+ `_ffpi_`),
  stamps line 2. Fails closed (anchor counts, fence counts, applied twice, 1 MB limit). No runtime / prepare switch.
- `cand_stack8b_ffpi.py`: the port on stack8b f26366b8 (prepared, NOT queued: stack8b's submit failed, base may change).

## Gates (local, judge nvcc 13.0) on stack8b
- preflight vs stack8b PASS; 92 kernels identical; only moe_main (WGS moe_fused) differs: instr 23638 -> 23632,
  LDS 602 -> 618, LDG 269 -> 253; 0 spills, regs 96.
- WGS main loop byte-identical incl. registers: 21679 / 23696 instrs (91.5 %, branch targets normalized,
  problems/moe_w4a16/holes/sass_diff.py); first difference = the post-barrier tid re-read.
- war 2 = stack8b's two sites (problems/moe_w4a16/holes/war_sites.py), same instructions.

## Next (only after the standalone REAL WIN)
1. Regenerate on the then-current decode base; preflight + sass_diff + war_sites again.
2. localwarm (problems/decode_layer/rebase/lab/warm_build.py), then the decode gate / spans / A/B with an A/A control,
   sanitizers (synccheck / memcheck kns=moe_fused) at a WGS shape.
