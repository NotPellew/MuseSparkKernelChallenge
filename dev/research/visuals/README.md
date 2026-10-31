# Decode-layer visuals (stack10 vs v2bw4)

Open `index.html` (offline; no CDN). Pages: `timeline.html` (lane diagram per decode step, compare mode), `kernels.html`
(every kernel: exec, wait before / after, causes, exec vs floor), `lifecycle.html` (harness → prepare() → capture → timed replays).

## Rebuild (CPU only)
```bash
OKC_NOLOCK=1 dev/gpurun python3 -B dev/research/visuals/build/extract.py      # sqlite -> data/trace_*.json; floors via timing_table/build_table.py
OKC_NOLOCK=1 dev/gpurun python3 -B dev/research/visuals/build/model.py        # + FT-1 rows, stamps, judge profiles, prepare logs -> data/model.json
python3 -B dev/research/visuals/build/build_pages.py                          # -> *.html + this README
```

## How the numbers are made
- Kernel start / end per replay: `CUPTI_ACTIVITY_KIND_KERNEL` of the FT-1 P2 nsys sqlite, cut into shapes by the `_ft1_marker` kernels of
  the plan JSON and into replays by `_replica_flush`; medians over the replays with the modal kernel sequence (24 / 24 kept per shape).
  Read with FT-1's own `h200/spec/ft1/ft1_report.nsys_side` / `ft1_trace.attribute` (unchanged). Launch config and stream id: same table.
  Host lane: `CUPTI_ACTIVITY_KIND_RUNTIME` `cudaGraphLaunch` joined by correlationId.
- Floors: the window-B FINAL config (`dev/research/windowB_results_2026-10-31/configs/final/windowB_ft1/decode_*.json`) run through
  `dev/research/timing_table/build_table.py` with an `ft_nsys` bridge of all 12 shapes (`data/bridge/`, written in `ft1_phase_split.write_bridge`'s
  format). Check (`data/check_final_tables.json`, written by `extract.py`): stack10: 42 kernel rows on 5 shapes x 30 shared columns, 0 differences; v2bw4: 44 kernel rows on 5 shapes x 30 shared columns, 0 differences.
- Causes: generated in `build/model.py`; every line carries a tag (from trace / from stamps / from source / computed / judge / log / inference /
  hypothesis / mechanism, not cause / not measured). Hypothesis and mechanism lines are copied from `h200/results/ft1/decode/ft1_decode.csv`.
- Durations in the lifecycle view: only from the logs below; anything without a log line is labelled "not measured".

## Inputs (md5)
| path | md5 | bytes |
|---|---|---|
| `dev/research/timing_table/measured_floors_earlier/tt_stream.json` | `d0c87c2d9d31239a15a9c732a4fc7834` | 1570 |
| `dev/research/windowB_results_2026-10-31/configs/final/windowB_ft1/decode_board.json` | `ac8b8e9f7e195c485d9d1227a988db97` | 2840 |
| `dev/research/windowB_results_2026-10-31/configs/final/windowB_ft1/decode_stack10.json` | `ee0c21bff9259d2565aa0cbad422cb37` | 2963 |
| `dev/research/windowB_results_2026-10-31/final/decode_stack10_numeric.csv` | `334a2ad097e20a683e3753bf4937df19` | 654910 |
| `dev/research/windowB_results_2026-10-31/final/decode_v2bw4_numeric.csv` | `be5f7ad6d486f3183a8bb8eacb03206b` | 592622 |
| `h200/replica_core.py` | `bd3aaa325945d730d6f1e399477ead6d` | 34760 |
| `h200/results/floors_b/tt_noop.json` | `541ce70be4dfdaa7c05f27accf20dc00` | 418 |
| `h200/results/ft1/decode/ft1_decode.csv` | `6c21bd610d8ecbcefe6117f74c35da5e` | 252037 |
| `h200/results/ft1/decode/p1/time_aa.json` | `653f233a3a9e049c1368941190147d0b` | 46699 |
| `h200/results/ft1/decode/p1/time_main.json` | `04ea748c412daec5baf54766f35ca4e9` | 75756 |
| `h200/results/ft1/decode/p2/nsys_board.log` | `bd8a0e401012b048b309a1373f386663` | 3142 |
| `h200/results/ft1/decode/p2/nsys_board.sqlite` | `0944a6a105051a65423f552129288d39` | 6578176 |
| `h200/results/ft1/decode/p2/nsys_cand.log` | `936f6e60505d8c74ba8601b0a0325d1b` | 3734 |
| `h200/results/ft1/decode/p2/nsys_cand.sqlite` | `400a8f21e1ba88254f498cd1c0dfa4ce` | 7409664 |
| `h200/results/ft1/decode/p2/plan_board.json` | `2f31d28d76c85aa27762cc0c4ea418c7` | 2061 |
| `h200/results/ft1/decode/p2/plan_cand.json` | `dc69ba48529ad82e600dc1d92065dec7` | 2067 |
| `h200/results/ft1/decode/report.md` | `d9dfc429d346c37e8461cbd0589e4a67` | 12034 |
| `h200/results/ft1/phase_split/decode/phases_stamps.json` | `3521e78d3b896f420fb587440cb1f8df` | 14403 |
| `h200/results/s10_skew/cases_run.log` | `c2bc829473aa1d3da016dcaea24d089e` | 16374 |
| `h200/results/s10_skew_k30/run.log` | `9f5316e5f884d0720d7630431333c910` | 15965 |
| `problems/decode_layer/TASK.md` | `3963fc44f76d1c066e966264b472f938` | 9853 |
| `problems/decode_layer/np2rr_v2b/cand_v2bw4.py` | `7e60888d543edc5393147394516746db` | 787900 |
| `problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json` | `0f725ac2b8b8650e4948abda59a8ae12` | 59197 |
| `problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.log` | `d44370cc5bf1c43264328cab77a35bfb` | 1256 |
| `problems/decode_layer/reference.py` | `be6f964884beda49f74101dc55670507` | 35035 |
| `problems/decode_layer/stack/stack10/cand_stack10.py` | `1c7a451ee56156b7d8ca58f37b3cdf97` | 830480 |
| `problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.json` | `9d943bda99d7704d83fdef506768b53e` | 58810 |
| `problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.log` | `bc014645e3bc84eba0d5a23cc1bde4dd` | 1752 |
| `dev/research/d32_sliding_why_and_prepare_hardening_2026-10-31.md` | `2b32e804c47a6900753b5c93e7076639` | 10842 |

## Outputs (md5)
| path | md5 | bytes |
|---|---|---|
| `build/build_inline.py` | `450e1cf8b9e0a180761e7621505827ca` | 34980 |
| `build/build_pages.py` | `37eebffb2ebeb59be71e2ac2e18f046e` | 54698 |
| `build/extract.py` | `cbd818796866dda7b66ab029f8a4edae` | 12992 |
| `build/model.py` | `31e45240ca63bdfa9578a232c813111f` | 25642 |
| `data/check_final_tables.json` | `5ae56bb2eae08df9833e2aa88b2fd261` | 1656 |
| `data/check_inline.json` | `860113fcfc745219e6fc99f20124b63f` | 1408 |
| `data/floors_board.json` | `32af5be44b4ebc5f7ba183056b5104f9` | 134899 |
| `data/floors_cand.json` | `439c9f57e37357f0818fcb30487cfb14` | 130353 |
| `data/model.json` | `b00de881ad10121d0624cc52e521505d` | 1117002 |
| `data/trace_board.json` | `173076a5e1568dd094284aad8bd48e5e` | 86503 |
| `data/trace_cand.json` | `fa82c2602c4c36918c910d2230482996` | 88189 |
| `index.html` | `60b4d4f767be95a3dbca71d258005d80` | 18278 |
| `inline.html` | `64808b7e0a9371d6ac1d363247a49ece` | 88983 |
| `kernels.html` | `128a4f175d9bde949f1d51e82de4b92b` | 860146 |
| `lifecycle.html` | `2a635f09bfcbfdd6e562c3e475cde3ac` | 866022 |
| `timeline.html` | `c67c5ab0022163592c5f1d0dfbef6a6f` | 868531 |

## inline.html (compact page for the chat frame)
`inline.html` (88,060 characters, limit 512,000 per page; target < 450,000): one page of 728 px width, theme CSS variables only (no fixed
colours, no background on html / body / the outer element), static SVG + a ~10-line hover script, no CDN. Order: (1) lane diagram of stack10 above v2bw4 on a
shared time axis for d1s, d32s, v16s (kernels by median start / duration, PDL pre-wait windows hatched, idle gaps in µs red, graph head yellow);
(2) per-kernel table for the same 3 shapes x 2 files (exec, wait before / after, floor + bound, exec / floor, "from trace" / "inference" tag);
(3) prepare() phase bars for the judge runs (stack10, v2bw4), the window-C cold run and a warm run, with the timed boundary marked.
Every number is read from `data/model.json` by `build/build_inline.py`; `--check` re-reads the model independently, compares every table cell, box, band and
bar with it, and opens the page headless (agent-browser, width 728, light + dark theme variables injected by a throw-away wrapper) -> `data/check_inline.json`.
```bash
python3 -B dev/research/visuals/build/build_inline.py --check      # CPU only; writes inline.html + data/check_inline.json
```
(`build_pages.py` rewrites this README without this section; re-add it from `build_inline.py` notes if you rebuild the big pages.)

| path | md5 | bytes |
|---|---|---|
| `inline.html` | `64808b7e0a9371d6ac1d363247a49ece` | 88983 |
| `build/build_inline.py` | `450e1cf8b9e0a180761e7621505827ca` | 34980 |
| `data/check_inline.json` | `860113fcfc745219e6fc99f20124b63f` | 1408 |
| input `data/model.json` | `b00de881ad10121d0624cc52e521505d` | 1117002 |
