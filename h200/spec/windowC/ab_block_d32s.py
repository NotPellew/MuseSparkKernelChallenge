#!/usr/bin/env python3
"""ab_block.py restricted to ONE shape: the scored decode d32 SLIDING case (batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft).

problems/decode_layer/rebase/lab/ab_block.py cannot restrict shapes (it loops over lab's local_check.SCORED with seed 4242 + index), so this wrapper imports
it and changes only its SCORED list and the case seed, then calls its unmodified main(): the load/prepare order, the capture order, the cold-L2 flush, the
event timing, the empty-graph correction and the output JSON are ab_block.py's own. The case seed stays 4242 + 4 = 4246, the seed that shape had in window
B's 12-shape blocks, so the INPUT is identical to the one behind the window-B reading.
  python3 h200/spec/windowC/ab_block_d32s.py <A.py> <B.py> <out.json> [AB|BA] [reps]            (same arguments as ab_block.py)
  AB_D32S_DRYRUN=1 python3 ... (any args)  prints the selected shape and seed and exits (CPU, no candidate loaded)
Written 2026-10-31 by the window-C builder (Sonnet 5.5). Not run on a GPU.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "problems/decode_layer/rebase/lab"))
import ab_block as ab  # noqa: E402  (imports torch, local_check, reference; runs nothing)

IDX = 4
WANT = "batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft"
TEXT = ab.lc.SCORED[IDX]
assert TEXT == WANT, f"lab's SCORED[{IDX}] is no longer the d32 sliding shape: {TEXT!r}"
SEED = 4242 + IDX
_orig_parse = ab.lc.parse_case


def parse_case(text, seed):
    assert text == TEXT and seed == 4242, (text, seed)   # ab_block.main() asks for index 0 -> 4242; anything else = the protocol changed
    return _orig_parse(text, SEED)


ab.lc.SCORED = [TEXT]
ab.lc.parse_case = parse_case
if os.environ.get("AB_D32S_DRYRUN") == "1":
    print(f"ab_block_d32s: shape {TEXT!r} seed {SEED} (window B index {IDX}); would run ab_block.main() with argv {sys.argv[1:]}")
    sys.exit(0)
if __name__ == "__main__":
    ab.main()
