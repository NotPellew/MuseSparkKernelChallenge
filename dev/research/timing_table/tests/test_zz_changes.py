"""Unit tests of the zz changes (KernelLab review of build_table.py, agreed by T3).  Run with the other tests:
  python3 -W error::ResourceWarning -m unittest discover -s dev/research/timing_table/tests
Needs the repo's raw files (judge profiles, TASK.md); no GPU, no torch, no numpy."""
import copy
import csv
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

import build_table                      # noqa: E402
from tt import floors as F              # noqa: E402
from tt import grouping, inputs, pdl, score, table   # noqa: E402
from tt.model import KernelObs, ShapeObs   # noqa: E402
from tt.readers import judge_profile, measured   # noqa: E402
from tt.roles import role_of, short_name   # noqa: E402

ROOT = build_table.ROOT
V2 = "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json"
V2TXT = os.path.join(ROOT, "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.txt")


def cfg_of(name, **over):
    cfg = json.loads(Path(os.path.join(PKG, "configs", f"sample_{name}.json")).read_text())
    cfg.update(over)
    return cfg


def build_cfg(cfg):
    return build_table.build(cfg, ROOT)


def write_json(d, obj, name):
    p = os.path.join(d, name)
    Path(p).write_text(json.dumps(obj))
    return p


def kernel(name, grid=1):
    return KernelObs(name=name, pos=0, dur_us=5.0, excl_a_us=5.0, excl_b_us=5.0, overlap_us=0.0, gap_before_us=0.0, grid=grid, source="t")


class F1KernelColumn(unittest.TestCase):
    def test_agent_table_has_kernel_column_and_glue_rows_are_distinguishable(self):
        cfg = cfg_of("stack8d")
        ctx, rows, totals, checks = build_cfg(cfg)
        agent, labels = grouping.agent_table(rows)
        self.assertIn("kernel", grouping.agent_columns(labels))
        for a in agent:
            self.assertTrue(a["kernel"], msg=(a["row_kind"], a["role"], a["phase"]))
        d16 = [a for a in agent if a["row_kind"] == "SHAPE" and a["role"] == "glue" and "batch=16" in a["shape"]]
        self.assertGreaterEqual(len(d16), 1)
        # the two glue kernels of decode-16 are told apart by name (they had identical labels before)
        names = {a["kernel"] for a in agent if a["row_kind"] == "SHAPE" and a["role"] == "glue" and a["op_type"] == "kernel"
                 and "load=decode 16" in a["shape"]}
        self.assertEqual(names, {"_boundary1", "_boundary2"})
        # the GROUP cell of a role with several kernels per shape is their SUM (was: the first one only)
        grp = next(a for a in agent if a["row_kind"] == "GROUP" and a["role"] == "glue" and a["op_type"] == "kernel")
        lab = "decode 16 sliding"
        want = sum(r["clean_us"] for r in rows if r["op_type"] == "kernel" and r["role"] == "glue" and r["_label"] == lab)
        self.assertAlmostEqual(grp[f"us@{lab}"], want)
        self.assertIn("_boundary1", grp["kernel"])
        self.assertIn("_boundary2", grp["kernel"])
        moved = grp["time_moved_shapes"].split(",")
        self.assertEqual(len(moved), len(set(moved)), "time-moved list must not repeat a shape label")

    def test_kernel_column_in_csv_and_md(self):
        with tempfile.TemporaryDirectory() as d:
            build_table.main(["--config", os.path.join(PKG, "configs", "sample_stack8d.json"), "--out", d])
            hdr = next(csv.reader(Path(d, "stack8d_decode_agent.csv").read_text().splitlines()))
            self.assertIn("kernel", hdr)
            self.assertIn("| kernel |", Path(d, "stack8d_decode_agent.md").read_text())


class SortKey(unittest.TestCase):
    def curve_file(self, d, tbps=3.0):
        return write_json(d, {"format": "tt-stream-v1", "source": "TEST stream arm", "points": [{"mb": 1, "tbps": tbps}, {"mb": 1000, "tbps": tbps}]}, "s.json")

    def test_default_sorts_by_nominal_with_placeholder_curve(self):
        ctx, rows, *_ = build_cfg(cfg_of("stack8d"))
        self.assertEqual(build_table.sort_basis(ctx), "nominal")
        self.assertIn("PLACEHOLDER", ctx.achievable_basis)
        g = [r["gain_nominal_us"] for r in rows if isinstance(r["gain_nominal_us"], float)]
        self.assertEqual(g, sorted(g, reverse=True))

    def test_measured_stream_arm_switches_sort_to_achievable_and_restores_curve(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = cfg_of("stack8d", achievable_source={"kind": "stream_arm", "path": self.curve_file(d, 3.0)})
            ctx, rows, totals, _ = build_cfg(cfg)
            self.assertEqual(build_table.sort_basis(ctx), "achievable")
            self.assertTrue(ctx.achievable_basis.startswith("MEASURED stream arm"))
            g = [r["gain_achievable_us"] for r in rows if isinstance(r["gain_achievable_us"], float)]
            self.assertEqual(g, sorted(g, reverse=True))
            gn = [r["gain_nominal_us"] for r in rows if isinstance(r["gain_nominal_us"], float)]
            self.assertNotEqual(gn, sorted(gn, reverse=True), "sorted by achievable, not by nominal")
            # the measured curve (flat 3.0 TB/s) is what the achievable floor used
            k = next(r for r in rows if r["op_type"] == "kernel" and r["bytes_floor_mb"] > 5 and r["floor_latency_us"] == "")
            self.assertAlmostEqual(k["byte_floor_achievable_us"], k["bytes_floor_mb"] * 1e6 / 3.0e12 * 1e6, places=3)
            self.assertEqual(k["achievable_basis"], ctx.achievable_basis)
            out = os.path.join(d, "o")
            build_table.write_all(cfg, rows, totals, {}, out, ctx)
            self.assertIn("ACHIEVABLE floor", Path(out, "stack8d_decode_numeric.md").read_text())
            self.assertEqual(json.loads(Path(out, "stack8d_decode_meta.json").read_text())["sort_basis"], "achievable")
        self.assertIn("PLACEHOLDER", F.active_curve()["basis"])       # the context manager put the placeholder curve back

    def test_bad_stream_files_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                measured.read_stream_arm(write_json(d, {"format": "other", "points": []}, "a.json"))
            with self.assertRaises(ValueError):
                measured.read_stream_arm(write_json(d, {"format": "tt-stream-v1", "points": [{"mb": 1, "tbps": 3}]}, "b.json"))
        with self.assertRaises(ValueError):
            inputs.load_config(cfg_of("stack8d", achievable_source="measured?"), ROOT)


class FloorKind(unittest.TestCase):
    def test_classify_floor_rules(self):
        fl = F.make_floor(10e6, 0)                    # 10 MB: ~2.08 us nominal
        _, kind, note = table.classify_floor(100.0, fl, None)
        self.assertEqual((kind, note), ("none", table.CEILING_NOTE))     # floor < 10 % of 100 us, no measured latency floor
        _, kind, note = table.classify_floor(15.0, fl, None)
        self.assertEqual((kind, note), ("bytes", ""))
        f2, kind, note = table.classify_floor(100.0, fl, 4.0)            # measured no-op 4 us > bytes floor
        self.assertEqual((kind, note), ("latency", ""))
        self.assertEqual(f2.floor_us_ach, 4.0)
        self.assertGreater(fl.floor_us_ach, 0)
        self.assertLess(fl.floor_us_ach, 4.0, "the input floor must not be mutated")
        _, kind, _ = table.classify_floor(100.0, fl, 0.5)               # measured no-op below the bytes floor: bytes bind
        self.assertEqual(kind, "bytes")
        _, kind, note = table.classify_floor(2.0, F.make_floor(0, 0), None)
        self.assertEqual((kind, note), ("none", table.CEILING_NOTE))
        _, kind, note = table.classify_floor(2.0, F.make_floor(0, 0), 1.0)
        self.assertEqual(kind, "latency")

    def test_samples_without_noop_file_never_invent_a_latency_floor(self):
        for name in ("stack8d", "v2bw4_judge", "moe_c1b"):
            ctx, rows, *_ = build_cfg(cfg_of(name))
            n_ceiling = 0
            for r in rows:
                if r["op_type"] not in ("kernel", "gap", "phase", "group") or r["floor_kind"].startswith("n/a"):
                    continue
                self.assertIn(r["floor_kind"], ("bytes", "flops", "none"), msg=r["row_id"])
                self.assertEqual(r["floor_latency_us"], "")
                if r["floor_kind"] == "none":
                    n_ceiling += 1
                    self.assertEqual(r["gain_note"], table.CEILING_NOTE, msg=r["row_id"])
                    self.assertIn(table.CEILING_NOTE, r["verdict_nominal"])
                    self.assertTrue(r["clean_us"] > 0 and r["floor_achievable_us"] < table.LATENCY_FRAC * r["clean_us"] or r["floor_achievable_us"] == 0)
                else:
                    self.assertEqual(r["gain_note"], "")
                    self.assertEqual(r["floor_kind"], r["binding_achievable"], msg=r["row_id"])
                    self.assertGreaterEqual(r["floor_achievable_us"], table.LATENCY_FRAC * r["clean_us"] - 1e-9, msg=r["row_id"])
            self.assertGreater(n_ceiling, 0, name)

    def test_measured_noop_file_gives_latency_floor_to_kernel_rows_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_json(d, {"format": "tt-noop-v1", "source": "TEST noop", "noop_us": 2.5}, "n.json")
            ctx0, rows0, *_ = build_cfg(cfg_of("stack8d"))
            ctx, rows, *_ = build_cfg(cfg_of("stack8d", latency_floor={"kind": "noop_launch", "path": p}))
            self.assertEqual(ctx.latency.noop_us, 2.5)
            by0 = {r["row_id"]: r for r in rows0}
            seen = 0
            for r in rows:
                o = by0[r["row_id"]]
                self.assertEqual(r["floor_nominal_us"], o["floor_nominal_us"], "the nominal floor (the SOL basis) never takes a latency floor")
                if r["op_type"] == "kernel" and r["floor_kind"] != "n/a (in group row)":
                    self.assertEqual(r["floor_latency_us"], 2.5)
                    if o["floor_achievable_us"] < 2.5:
                        seen += 1
                        self.assertEqual(r["floor_kind"], "latency")
                        self.assertEqual(r["floor_achievable_us"], 2.5)
                        self.assertAlmostEqual(r["gain_achievable_us"], max(0.0, r["clean_us"] - 2.5))
                        self.assertEqual(r["gain_note"], "")
                elif r["op_type"] == "gap":
                    self.assertEqual(r["floor_latency_us"], "")           # a launch gap is not a kernel: no latency floor
                    self.assertEqual(r["gain_note"], table.CEILING_NOTE)
            self.assertGreater(seen, 5)

    def test_noop_reader_rejects_invented_or_wrong_files(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                measured.read_noop(write_json(d, {"format": "tt-noop-v1", "noop_us": 0}, "a.json"))
            with self.assertRaises(ValueError):
                measured.read_noop(write_json(d, {"format": "tt-stream-v1", "noop_us": 2}, "b.json"))
            lf = measured.read_noop(write_json(d, {"format": "tt-noop-v1", "noop_us": 2.0,
                                                   "per_grid": [{"grid": 64, "us": 2.2}, {"grid": 128, "us": 2.6}]}, "c.json"))
            self.assertEqual((lf.us_for(None), lf.us_for(32), lf.us_for(64), lf.us_for(100), lf.us_for(500)), (2.0, 2.0, 2.2, 2.2, 2.6))
        with self.assertRaises(ValueError):
            inputs.load_config(cfg_of("stack8d", latency_floor={"kind": "guess", "path": "x"}), ROOT)


class ActualTouchedExperts(unittest.TestCase):
    def test_local_load_matches_reference_semantics(self):
        ids = [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 40, 41, 42, 43, 44], [1, 2, 3, 33, 34, 35, 36, 37]]
        routes, touched, start = measured.local_load(ids)
        self.assertEqual((start, routes, touched), (0, 8 + 3 + 3, 8))        # busiest 32-range is experts 0..31
        routes, touched, start = measured.local_load(ids, local_start=32)
        self.assertEqual((routes, touched), (5 + 5, 5 + 5))                  # 40-44 and 33-37, all distinct
        r, t, s = measured.local_load([[250, 251, 252, 253, 254, 255, 0, 1]], local_start=224)   # wraps like the reference's % 256
        self.assertEqual((r, t), (6, 6))
        with self.assertRaises(ValueError):
            measured.local_load([[256]])

    def routing_file(self, d, shape_case, **extra):
        shape = dict(case=shape_case, **extra)
        return write_json(d, {"format": "tt-routing-v1", "shapes": [shape]}, "r.json")

    def test_routing_reader_variants(self):
        with tempfile.TemporaryDirectory() as d:
            tpe = [0] * 32
            tpe[3], tpe[5], tpe[30] = 4, 1, 2
            p = self.routing_file(d, {"bs": 8, "sharding": "ep8"}, tokens_per_expert=tpe)
            r = measured.read_routing(p)[0]
            self.assertEqual((r["touched"], r["routes"]), (3, 7))
            tpe256 = [0] * 256
            tpe256[40], tpe256[41], tpe256[3] = 5, 5, 1
            r = measured.read_routing(self.routing_file(d, {"bs": 8, "sharding": "ep8"}, tokens_per_expert=tpe256))[0]
            self.assertEqual((r["touched"], r["routes"]), (2, 10))          # the busiest range is 32..63
            with self.assertRaises(ValueError):
                measured.read_routing(self.routing_file(d, {"bs": 1}, tokens_per_expert=[1, 2, 3]))
            with self.assertRaises(ValueError):
                measured.read_routing(self.routing_file(d, {"bs": 1}))

    def test_decode_actual_touched_experts_replace_implied_and_keep_it_as_second_column(self):
        case = dict(load="decode 1", batch=1, ctx=80000, layer="sliding", q_len=1, spread="fixed")
        ids = [[0, 1, 2, 3, 4, 5, 6, 7]]                                    # one token: 8 distinct local experts
        with tempfile.TemporaryDirectory() as d:
            rp = self.routing_file(d, case, expert_ids=ids)
            cfg = cfg_of("stack8d")
            cfg["inputs"] = cfg["inputs"] + [{"kind": "routing_json", "path": rp}]
            ctx, rows, totals, checks = build_cfg(cfg)
            _, rows0, _, checks0 = build_cfg(cfg_of("stack8d"))
        sid = next(s for s in checks if "load=decode 1" in s and "q_len" not in s)
        moe = next(r for r in rows if r["shape"] == sid and r["op_type"] == "kernel" and r["role"] == "moe")
        moe0 = next(r for r in rows0 if r["shape"] == sid and r["op_type"] == "kernel" and r["role"] == "moe")
        self.assertTrue(moe["moe_floor_basis"].startswith("ACTUAL routing"))
        self.assertTrue(moe0["moe_floor_basis"].startswith("IMPLIED"))
        self.assertEqual(moe["touched_experts_actual"], 8.0)
        self.assertEqual(moe["touched_experts_used"], 8.0)
        self.assertAlmostEqual(moe["touched_experts_implied"], moe0["touched_experts_implied"])
        self.assertNotAlmostEqual(moe["touched_experts_implied"], 8.0, places=2)
        # independent byte computation from the reference constants: bytes = touched * 3*D*D * (0.5 + 1/BLOCK)
        C = F.ref("decode_layer").const
        per_expert = 3 * C("D_EXPERT") * C("D_EXPERT")
        self.assertAlmostEqual(moe["bytes_floor_mb"], 8 * per_expert * (0.5 + 1 / C("BLOCK")) / 1e6, places=6)
        self.assertAlmostEqual(moe["bytes_floor_implied_mb"], moe0["bytes_floor_mb"], places=6)       # implied stays available
        self.assertEqual(moe0["touched_experts_actual"], "")
        self.assertIn("ACTUAL", moe["floor_note"])
        # other shapes of the same table (no routing for them) keep the implied basis
        other = next(r for r in rows if r["shape"] != sid and r["op_type"] == "kernel" and r["role"] == "moe")
        self.assertTrue(other["moe_floor_basis"].startswith("IMPLIED"))
        # the reference bound (judge SOL) of the shape total is unchanged
        self.assertEqual(checks[sid]["sol_ns"], checks0[sid]["sol_ns"])
        self.assertEqual(checks[sid]["touched_actual"], 8.0)

    def test_moe_problem_actual_touched(self):
        tpe = [0] * 32
        tpe[0], tpe[1] = 3, 2
        with tempfile.TemporaryDirectory() as d:
            rp = self.routing_file(d, {"bs": 8, "sharding": "ep8"}, tokens_per_expert=tpe)
            cfg = cfg_of("moe_c1b")
            cfg["inputs"] = cfg["inputs"] + [{"kind": "routing_json", "path": rp}]
            ctx, rows, totals, checks = build_cfg(cfg)
        k = next(r for r in rows if r["op_type"] == "kernel" and r["shape"].startswith("bs=8"))
        self.assertEqual(k["touched_experts_used"], 2.0)
        self.assertTrue(k["moe_floor_basis"].startswith("ACTUAL"))
        C = F.ref("moe_w4a16").const
        wb = 2 * 3 * C("D_EXPERT") * C("D_HIDDEN") * (0.5 + 1 / C("BLOCK"))
        self.assertAlmostEqual(k["bytes_floor_mb"] * 1e6, wb + 8 * C("D_HIDDEN") * 4, delta=1.0)
        k16 = next(r for r in rows if r["op_type"] == "kernel" and r["shape"].startswith("bs=16"))
        self.assertTrue(k16["moe_floor_basis"].startswith(("IMPLIED", "lower bound")))


class RouterFlag(unittest.TestCase):
    def sf(self):
        return F.layer_floors("decode_layer", dict(batch=1, ctx=80000, layer="sliding", q_len=1, spread="fixed"), None)

    def shape(self, names):
        return ShapeObs("c", "decode_layer", dict(batch=1, ctx=80000, layer="sliding", q_len=1, spread="fixed"), [kernel(n) for n in names])

    POOLER = "sk2_kernel<1, 8, 4, 1, 8, 1, 6, true, false>"
    ROUTER = "sk2_kernel<2, 32, 1, 1, 8, 1, 4, true, false>"

    def test_explicit_flag_required(self):
        with self.assertRaises(table.ConfigError):
            table.assign_floors(self.shape([self.POOLER]), self.sf(), None)
        with self.assertRaises(ValueError):
            inputs.load_config(cfg_of("stack8d", router_folded_into_pooler="yes"), ROOT)
        cfg = cfg_of("stack8d")
        del cfg["router_folded_into_pooler"]
        with self.assertRaises(table.ConfigError):
            build_cfg(cfg)

    def test_folded_true_adds_router_to_the_pooler_only(self):
        info, cov = table.assign_floors(self.shape([self.POOLER]), self.sf(), True)
        self.assertIn("router", info[0]["comps"])
        self.assertIn("config router_folded_into_pooler=true", info[0]["note"])
        self.assertNotIn("router", cov["missing"])

    def test_fails_when_config_says_folded_but_trace_has_router_kernel(self):
        with self.assertRaisesRegex(table.ConfigError, "separate router kernel"):
            table.assign_floors(self.shape([self.POOLER, self.ROUTER]), self.sf(), True)

    def test_fails_when_config_says_separate_but_trace_has_none(self):
        with self.assertRaisesRegex(table.ConfigError, "no router kernel"):
            table.assign_floors(self.shape([self.POOLER]), self.sf(), False)

    def test_separate_router_kernel_carries_the_router(self):
        info, cov = table.assign_floors(self.shape([self.POOLER, self.ROUTER]), self.sf(), False)
        self.assertEqual(next(i for i in info if i["role"] == "router")["comps"], ["router"])
        self.assertNotIn("router", next(i for i in info if i["role"] == "pooler")["comps"])

    def test_folded_without_pooler_fails(self):
        with self.assertRaisesRegex(table.ConfigError, "no pooler kernel"):
            table.assign_floors(self.shape(["_boundary1"]), self.sf(), True)

    def test_per_shape_override_in_the_samples(self):
        # v2bw4 has a separate router kernel at decode 32 only: removing the override must fail the build
        cfg = cfg_of("v2bw4_judge")
        self.assertTrue(cfg["router_folded_overrides"])
        build_cfg(cfg)
        bad = copy.deepcopy(cfg)
        del bad["router_folded_overrides"]
        with self.assertRaisesRegex(table.ConfigError, "separate router kernel"):
            build_cfg(bad)
        flipped = copy.deepcopy(cfg)
        flipped["router_folded_into_pooler"] = False
        flipped["router_folded_overrides"] = []
        with self.assertRaisesRegex(table.ConfigError, "no router kernel"):
            build_cfg(flipped)


class UnmappedStillFails(unittest.TestCase):
    def test_unmapped_kernel_is_flagged_and_has_no_floor(self):
        sf = F.layer_floors("decode_layer", dict(batch=1, ctx=80000, layer="sliding", q_len=1, spread="fixed"), None)
        so = ShapeObs("c", "decode_layer", dict(batch=1, ctx=80000, layer="sliding", q_len=1, spread="fixed"),
                      [kernel("sk2_kernel<9, 9, 9, 9, 9, 9, 9, true>"), kernel("totally_new_kernel"),
                       kernel("sk2_kernel<1, 8, 4, 1, 8, 1, 6, true, false>")], span_us=15.0)
        rows, tot, cov = table.build_shape("t", so, sf, opts=table.BuildOpts(router_folded=True))
        self.assertEqual(role_of(so.kernels[1].name, "decode_layer")[0], "unmapped")
        bad = table.unmapped_kernels(rows)
        self.assertEqual(len(bad), 2)
        for r in rows:
            if r["role"] == "unmapped":
                self.assertEqual(r["floor_nominal_us"], 0.0)
                self.assertIn("UNMAPPED", r["floor_note"])

    def test_helper_is_empty_on_the_samples(self):
        for name in ("stack8d", "stack10_judge", "v2bw4_judge", "prefill_judge"):
            _, rows, *_ = build_cfg(cfg_of(name))
            self.assertEqual(table.unmapped_kernels(rows), [], msg=name)


class MovedToFrom(unittest.TestCase):
    def test_synthetic_neighbour_attribution(self):
        # k0 [0,10]; k1 [8,20] starts 2 us inside k0 (PDL); k2 [18,30] starts 2 us before k1 ends
        a = pdl.attribute([(0, 10_000), (8_000, 20_000), (18_000, 30_000)])
        ks = [KernelObs(name=n, pos=i, dur_us=a["dur"][i], excl_a_us=a["a"][i], excl_b_us=a["b"][i], overlap_us=a["overlap"][i],
                        gap_before_us=a["gap"][i]) for i, n in enumerate(["_boundary1", "attn_kernel<1, false, 1>", "_boundary2"])]
        info = [dict(obs=k, role=role_of(k.name)[0]) for k in ks]
        t = table.moved_text(info, 1)
        self.assertIn("+2.00 us from _boundary1 [glue]", t)
        self.assertIn("-2.00 us to _boundary2 [glue]", t)
        self.assertIn("net rule B - rule A +0.00 us", t)
        # first kernel has no predecessor, last none to give to
        self.assertNotIn(" us from ", table.moved_text(info, 0))
        self.assertNotIn(" us to ", table.moved_text(info, 2))

    def test_flagged_rows_carry_text_and_unflagged_none(self):
        ctx, rows, *_ = build_cfg(cfg_of("stack8d"))
        flagged = 0
        for r in rows:
            if r["op_type"] != "kernel":
                continue
            if r["time_moved"] == "YES":
                flagged += 1
                self.assertTrue(r["moved_to_from"], msg=r["row_id"])
                self.assertIn(f"net rule B - rule A {r['excl_rule_b_us'] - r['excl_rule_a_us']:+.2f} us", r["moved_to_from"])
                n = int(r["row_id"].split("|")[-1][1:])
                shape_kernels = [x for x in rows if x["op_type"] == "kernel" and x["shape"] == r["shape"]]
                sk = sorted(shape_kernels, key=lambda x: int(x["row_id"].split("|")[-1][1:]))
                if r["overlap_us"] >= table.MOVED_MIN_US and n > 0:
                    self.assertIn(f"+{r['overlap_us']:.2f} us from {sk[n - 1]['kernel']} [{sk[n - 1]['role']}]", r["moved_to_from"])
                give = r["dur_us"] - r["excl_rule_b_us"]
                if give >= table.MOVED_MIN_US and n + 1 < len(sk):
                    self.assertIn(f"-{give:.2f} us to {sk[n + 1]['kernel']} [{sk[n + 1]['role']}]", r["moved_to_from"])
                # the two transfers explain B - A (medians over replays: within 0.1 us)
                self.assertAlmostEqual((r["overlap_us"] if n > 0 else 0.0) - (give if n + 1 < len(sk) else 0.0),
                                       r["excl_rule_b_us"] - r["excl_rule_a_us"], delta=0.1, msg=r["row_id"])
            else:
                self.assertEqual(r["moved_to_from"], "", msg=r["row_id"])
        self.assertGreater(flagged, 8)

    def test_profile_sources_have_no_attribution(self):
        _, rows, *_ = build_cfg(cfg_of("v2bw4_judge"))
        self.assertTrue(all(r["moved_to_from"] == "" for r in rows))

    def test_moved_column_in_agent_table(self):
        ctx, rows, *_ = build_cfg(cfg_of("stack8d"))
        agent, labels = grouping.agent_table(rows)
        self.assertIn("moved_to_from", grouping.agent_columns(labels))
        own = [a for a in agent if a["row_kind"] == "SHAPE" and "time-moved" in a["own_row_reason"] and a["op_type"] == "kernel"]
        self.assertTrue(own)
        self.assertTrue(all(a["moved_to_from"] for a in own))


class ScoreWeighted(unittest.TestCase):
    def raw(self):
        return json.loads(Path(ROOT, V2).read_text())

    def test_weights_equal_the_task_md_table(self):
        """the profile's case.weight (judge-written) must equal the 'load | shape | weight' table of problems/decode_layer/TASK.md"""
        txt = Path(ROOT, "problems/decode_layer/TASK.md").read_text()
        table_rows = re.findall(r"^\| (decode \d+|verify \d+) \| batch (\d+), ctx 80000, layer (sliding|full)[^|]*\| (\d+) \| ([\d.]+) µs \|$", txt, re.M)
        self.assertEqual(len(table_rows), 12)
        by = {(b["case"]["load"], b["case"]["layer"]): b for b in self.raw()["benchmarks"]}
        for load, batch, layer, w, floor in table_rows:
            b = by[(load, layer)]
            self.assertEqual(int(w), b["case"]["weight"], msg=(load, layer))
            self.assertEqual(int(batch), b["case"]["batch"])
            self.assertAlmostEqual(float(floor), b["speed_of_light_ns"] / 1e3, delta=0.06, msg=(load, layer))
        self.assertIn("geometric mean, over loads", txt)       # the scoring paragraph the formula is cited from

    def test_decode_1_factors_from_the_board_run(self):
        m = score.read(os.path.join(ROOT, V2), "decode_layer")
        self.assertEqual(m.n_loads, 6)
        # board run 72eeacf8: decode 1 = 73.147 us sliding (w 46) and 81.21 us full (w 16)  (profiles/cand_v2bw4.72eeacf87bc548ee.txt)
        txt = Path(V2TXT).read_text()
        self.assertIn("batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1     171.73      73.15", txt)
        L = 46 * 73.14686641564986 + 16 * 81.2105
        self.assertAlmostEqual(m.L_us["decode 1"], L, delta=0.5)
        sl = m.factor(("layer", 1, 80000, "sliding", 1))
        fu = m.factor(("layer", 1, 80000, "full", 1))
        self.assertAlmostEqual(sl["pct_per_us"], 100 * 46 / (6 * L), places=4)
        self.assertAlmostEqual(sl["pct_per_us"], 0.1644, places=3)
        self.assertAlmostEqual(fu["pct_per_us"], 0.0572, places=3)
        # one us off BOTH shapes of the decode-1 load = the load factor, d1 ~ 0.222 %/us
        self.assertAlmostEqual(sl["load_pct_per_us"], 0.222, places=3)
        self.assertEqual(sl["load_pct_per_us"], fu["load_pct_per_us"])
        self.assertAlmostEqual(sl["pct_per_us"] + fu["pct_per_us"], sl["load_pct_per_us"], places=9)
        self.assertEqual(sl["load"], "decode 1")

    def test_first_order_formula_vs_numerical_geomean(self):
        """independent check of the derivative: perturb one shape by -1 us in the score definition itself"""
        m = score.read(os.path.join(ROOT, V2), "decode_layer")
        ref = {ld: 2.0 * L for ld, L in m.L_us.items()}           # arbitrary reference load times

        def speedup(delta):
            prod = 1.0
            for ld, vs in m.loads.items():
                L = sum(v["weight"] * (v["time_us"] - (delta if v is m.shapes[("layer", 1, 80000, "sliding", 1)] else 0.0)) for v in vs)
                prod *= ref[ld] / L
            return prod ** (1 / m.n_loads)
        got = 100 * (speedup(1.0) / speedup(0.0) - 1)
        self.assertAlmostEqual(got, m.factor(("layer", 1, 80000, "sliding", 1))["pct_per_us"], delta=0.002)

    def test_table_columns(self):
        ctx, rows, totals, _ = build_cfg(cfg_of("v2bw4_judge"))
        n = 0
        for r in rows:
            self.assertIn("v2bw4", r["score_note"] + "v2bw4")
            self.assertIn("decode_layer/TASK.md:37-52", r["score_note"])
            if r["op_type"] in ("kernel", "gap", "group"):
                self.assertNotEqual(r["score_pct_per_us"], "")
                for tag in ("nominal", "achievable"):
                    g = r[f"gain_{tag}_us"]
                    if isinstance(g, float):
                        n += 1
                        self.assertAlmostEqual(r[f"gain_{tag}_score_pct"], g * r["score_pct_per_us"], places=9)
        self.assertGreater(n, 50)
        k = next(r for r in rows if r["op_type"] == "kernel" and "load=decode 1 " in r["shape"] + " " and "layer=sliding" in r["shape"])
        self.assertAlmostEqual(k["score_pct_per_us"], 0.1644, places=3)
        self.assertAlmostEqual(k["score_load_pct_per_us"], 0.222, places=3)
        self.assertEqual(k["score_weight"], 46.0)
        # the sort key is unchanged by the extra columns
        g = [r["gain_nominal_us"] for r in rows if isinstance(r["gain_nominal_us"], float)]
        self.assertEqual(g, sorted(g, reverse=True))

    def test_other_problems_use_the_same_reader(self):
        m = score.read(os.path.join(ROOT, "problems/prefill_layer/rebase/profiles/cand_vj_hard1.8ea3e7d8aeb143fb.json"), "prefill_layer")
        self.assertEqual(m.n_loads, 3)
        self.assertEqual(sorted(m.W.values()), [62.0, 62.0, 186.0])     # turn 1, turn 4: 46+16; first turn: 16+138+16+16
        moe = score.read(os.path.join(ROOT, "problems/moe_w4a16/rebase/profiles/cand_vj_hard3.56a1e76b67d94cb3.json"), "moe_w4a16")
        f = next(iter(moe.shapes))
        self.assertAlmostEqual(moe.factor(f)["pct_per_us"], 100 / (moe.n_loads * moe.shapes[f]["time_us"]), places=9)   # single-shape load

    def test_missing_weights_and_missing_config_are_explicit(self):
        _, rows, *_ = build_cfg(cfg_of("stack8d", score_weights=None))
        self.assertTrue(all(r["score_pct_per_us"] == "" and r["score_note"].startswith("n/a") for r in rows))
        with tempfile.TemporaryDirectory() as d:
            p = write_json(d, {"benchmarks": [{"case": {"batch": 1}, "median_ns": 1.0}]}, "p.json")
            with self.assertRaises(ValueError):
                score.read(p, "decode_layer")

    def test_agent_table_sums_weighted_gain(self):
        _, rows, *_ = build_cfg(cfg_of("v2bw4_judge"))
        agent, labels = grouping.agent_table(rows)
        for a in agent:
            if a["row_kind"] == "GROUP" and a["op_type"] == "kernel":
                want = sum(r["gain_nominal_score_pct"] for r in rows if (r["problem"], r["candidate"], r["op_type"], r["role"], r["phase"])
                           == (a["problem"], a["candidate"], a["op_type"], a["role"], a["phase"]) and isinstance(r["gain_nominal_score_pct"], float))
                self.assertAlmostEqual(a["gain_nom_score_pct_sum"], want, places=9)
                break
        else:
            self.fail("no kernel group row")


class OutputsAndMeta(unittest.TestCase):
    def test_cli_writes_meta_and_new_columns(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(build_table.main(["--config", os.path.join(PKG, "configs", "sample_stack8d.json"), "--out", d]), 0)
            meta = json.loads(Path(d, "stack8d_decode_meta.json").read_text())
            self.assertEqual(meta["sort_basis"], "nominal")
            self.assertTrue(meta["router_folded_into_pooler"])
            hdr = next(csv.reader(Path(d, "stack8d_decode_numeric.csv").read_text().splitlines()))
            for col in ("floor_kind", "floor_latency_us", "gain_note", "moved_to_from", "moe_floor_basis", "touched_experts_used",
                        "touched_experts_implied", "touched_experts_actual", "bytes_floor_implied_mb", "score_pct_per_us",
                        "score_load_pct_per_us", "gain_nominal_score_pct", "gain_achievable_score_pct", "achievable_basis", "score_note"):
                self.assertIn(col, hdr)
            self.assertIn("NOMINAL floor", Path(d, "stack8d_decode_numeric.md").read_text())

    def test_all_samples_still_pass_the_floor_sum_check_with_the_new_options(self):
        for n in ("stack8d", "stack10_judge", "v2bw4_judge", "prefill_judge", "moe_c1b", "moe_v3p"):
            ctx, rows, totals, checks = build_cfg(cfg_of(n))
            for sid, chk in checks.items():
                s = max(chk["sum_bytes"] / F.BW_NOM, chk["sum_flops"] / F.FL_NOM) * 1e9
                self.assertAlmostEqual(s / chk["sol_ns"], 1.0, delta=0.01, msg=f"{n} {sid}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
