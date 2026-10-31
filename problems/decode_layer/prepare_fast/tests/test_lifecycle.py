"""CPU lifecycle tests: the candidate's REAL prepare() source (rnx2 / rnx2w snapshots, base and patched with items 1 / 3 /
1+3), with fake builders. Deterministic interleavings come from per-build gates and events. Nothing here is a speed
claim: the fake builders take zero time.

The snapshots are the reviewed NEEDS_FIX files; these tests prove properties of the DELTA, not that the snapshot is a
valid candidate. KNOWN_BASE_DEFECTS at the end documents what only the corrected base can fix."""
import json
import os
import sys
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf_fixture as F  # noqa: E402

pf_patch = F.pf_patch
SAFETY = 30.0
_CACHE = {}


def variants(path):
    if path in _CACHE:
        return _CACHE[path]
    src0 = F.Src.from_path(path)
    out = {"base": F.Variant("base", src0.text)}
    reps = {}
    for items in ([1], [3], [1, 3]):
        _, ed, rep = pf_patch.build(path, items)
        k = "p" + "".join(map(str, items))
        out[k] = F.Variant(k, ed.text)
        reps[k] = rep
    _CACHE[path] = (out, reps, src0)
    return _CACHE[path]


def live_pf_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("pf-build-")]


def steps(run):
    """Recorder steps called on prepare's own thread (the v18 job pool's helper threads interleave freely)."""
    return [i["step"] for _, k, i in run.hub.events if k == "step" and i["thread"] == "pf-test-prepare"]


def ident(run, with_env=False):
    rows = []
    for l in run.hub.loads:
        r = (l["name"], json.dumps(l["cpp_md5"]), json.dumps(l["cuda_md5"]), repr(l["functions"]), repr(l["extra_cflags"]),
             repr(l["extra_cuda_cflags"]), repr(l["extra_ldflags"]), repr(sorted(l["other"].items())))
        rows.append(r + ((l["env_arch"],) if with_env else ()))
    return sorted(rows)


def tags(run):
    return sorted(l["tag"] for l in run.hub.loads)


def run_now(variant, **kw):
    r = F.run_prepare(variant, **kw)
    r.join(SAFETY)
    return r


def prepare_n(variant, n, per_call=None, **kw):
    """n sequential prepare() calls in one namespace (serialized layers), on this thread."""
    r = F.run_prepare(variant, start=False, **kw)
    outs = []
    with F.FakeModules(r.ns):
        for i in range(n):
            if per_call:
                per_call(i, r)
            outs.append(r.ns["prepare"](r.weights))
    return r, outs


SFX = ("-DOKC_PRMTSC=1",)


class _Base(unittest.TestCase):
    PATH = F.RNX2
    SFX = ()
    EXPECT_TAGS = sorted(F.ALL_TAGS)

    @classmethod
    def setUpClass(cls):
        cls.V, cls.REPORTS, cls.SRC0 = variants(cls.PATH)

    def setUp(self):
        self.env_prev = os.environ.pop("TORCH_CUDA_ARCH_LIST", None)

    def tearDown(self):
        if self.env_prev is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = self.env_prev
        self.assertEqual(live_pf_threads(), [])

    def go(self, key, **kw):
        kw.setdefault("dev_index", 0)
        kw.setdefault("sfx", self.SFX)
        return run_now(self.V[key], **kw)


class GeneratorPostConditions(_Base):
    def test_only_expected_top_level_nodes_changed_and_device_code_identical(self):
        for k, rep in self.REPORTS.items():
            self.assertEqual(rep["problems"], [], k)
            self.assertTrue(all(rep["must_equal"].values()), (k, rep["must_equal"]))
            self.assertTrue(rep["must_equal"]["kernel_fn"], k)
        r1, r3, r13 = (self.REPORTS[k] for k in ("p1", "p3", "p13"))
        self.assertEqual(r3["changed"], ["prepare#1"])
        self.assertEqual(r3["removed"], ["SGL_CRASH_FLAG#1", "SGL_JIT_PROBES#1", "_sgl_jit_probe#1"])
        self.assertEqual(r1["removed"], [])
        self.assertEqual(r13["removed"], r3["removed"])
        self.assertEqual(sorted(set(r13["changed"]) - set(r1["changed"])), [])

    def test_item3_leaves_no_crash_flag_or_env_override_in_the_file(self):
        for k in ("p3", "p13"):
            t = self.V[k].src.text
            self.assertNotIn("SGLANG_CRASH_ON_JIT_COMPILE", t.replace("prepare_fast item 3", ""), k)
            self.assertNotIn("_sgl_jit_probe", t, k)
            self.assertNotIn(".override(", t, k)
        self.assertIn("_sgl_jit_probe", self.V["base"].src.text)

    def test_item1_leaves_no_per_worker_env_write(self):
        t = self.V["p1"].src.text
        self.assertNotIn('os.environ["TORCH_CUDA_ARCH_LIST"] =', t)
        self.assertNotIn("threading.Thread(target=_build", t)

    def test_both_cublaslt_loader_asts_untouched(self):
        for k in ("p1", "p3", "p13"):
            self.assertTrue(self.REPORTS[k]["must_equal"]["tt_lt__lt_build"])
            self.assertTrue(self.REPORTS[k]["must_equal"]["tt_lt__LT_CPP"])


class BuildIdentityAndCoverage(_Base):
    def test_every_load_inline_identity_equal_to_base(self):
        base = self.go("base")
        self.assertEqual(tags(base), self.EXPECT_TAGS)
        for k in ("p1", "p3", "p13"):
            r = self.go(k)
            self.assertIsNone(r.exc, k)
            self.assertEqual(tags(r), self.EXPECT_TAGS, k)
            self.assertEqual(ident(r), ident(base), f"{k}: a load_inline identity (name/source/flags) differs from base")

    def test_each_build_exactly_once_from_a_scheduler_thread(self):
        for k in ("p1", "p13"):
            r = self.go(k)
            self.assertEqual(len({l["name"] for l in r.hub.loads}), len(r.hub.loads), "duplicate load_inline call")
            self.assertTrue(all(l["thread"].startswith("pf-build-") for l in r.hub.loads),
                            [(l["tag"], l["thread"]) for l in r.hub.loads])
            rc = r.result["prep_receipt"]["prepare_fast"]
            self.assertEqual(rc["built_by_consumer"], [])
            self.assertTrue(all(t["state"] == "done" for t in rc["tasks"].values()), rc["tasks"])
            self.assertEqual(rc["not_scheduled"], {})
            self.assertEqual(rc["live_at_close"], [])
            self.assertTrue(rc["closed"])

    def test_arch_env_identical_for_every_build_and_restored(self):
        for k in ("p1", "p13"):
            r = self.go(k)
            self.assertTrue(all(l["env_arch"] == "9.0a" and l["env_arch_end"] == "9.0a" for l in r.hub.loads),
                            [(l["tag"], l["env_arch"], l["env_arch_end"]) for l in r.hub.loads])
            self.assertNotIn("TORCH_CUDA_ARCH_LIST", os.environ)   # restored after every worker was done
        os.environ["TORCH_CUDA_ARCH_LIST"] = "KEEP"
        self.go("p1")
        self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "KEEP")

    def test_workers_bound_to_the_weights_device_not_thread_default(self):
        r = self.go("p13", dev_index=3)
        self.assertTrue(all(l["cur_dev"] == 3 and l["name"].endswith("90a") or l["tag"] in ("lt", "gld", "qbig", "olayer", "rl")
                            for l in r.hub.loads))
        self.assertTrue(all(l["cur_dev"] == 3 for l in r.hub.loads), [(l["tag"], l["cur_dev"]) for l in r.hub.loads])
        self.assertEqual(tags(r), self.EXPECT_TAGS)   # the sm_90 builds were selected through device 3's capability
        base = self.go("base", dev_index=3)
        self.assertNotEqual(tags(base), self.EXPECT_TAGS)   # negative control: the old unbound threads saw device 0


class SingleBatchInterleavings(_Base):
    def gate_all(self, hub, which=F.ALL_TAGS):
        for t in which:
            hub.event(t, hub.gates)

    def test_later_builds_start_while_the_slow_first_batch_build_is_still_running(self):
        hub = F.Hub()
        hub.event("moe_main", hub.gates)   # only the main moe build is held
        run = F.run_prepare(self.V["p13"], hub=hub, dev_index=0, sfx=self.SFX)
        for t in ("bfp", "lt", "gld", "qbig", "olayer", "rl"):
            self.assertTrue(hub.event(t, hub.started).wait(SAFETY), t)
        self.assertFalse(run.done.is_set())
        self.assertNotIn("_ma_prepare", steps(run))   # prepare is still waiting for the first batch only
        self.assertTrue(hub.event("moe_main", hub.started).is_set())
        hub.event("moe_main", hub.gates).set()
        run.join(SAFETY)
        self.assertIsNone(run.exc)
        self.assertEqual(tags(run), self.EXPECT_TAGS)

    def test_v18_consumer_waits_for_the_running_scheduled_cublaslt_build_instead_of_compiling_again(self):
        hub = F.Hub()
        hub.event("lt", hub.gates)
        run = F.run_prepare(self.V["p13"], hub=hub, dev_index=0, sfx=self.SFX, start=False)
        real = run.ns["_pf_wait"]

        def traced(name):
            hub.event("wait_" + name, hub.started).set()   # the consumer has arrived (before it blocks)
            return real(name)
        run.ns["_pf_wait"] = traced
        run.start()
        self.assertTrue(hub.event("wait_lt", hub.started).wait(SAFETY))
        self.assertTrue(hub.event("lt", hub.started).is_set())
        self.assertFalse(run.done.is_set())
        hub.event("lt", hub.gates).set()
        run.join(SAFETY)
        self.assertIsNone(run.exc)
        self.assertEqual(tags(run).count("lt"), 1)   # one muse_cublaslt_v1 load_inline: the consumer joined, did not recompile
        self.assertIsNotNone(run.result["v18"])

    def test_bounded_concurrency_never_exceeds_workers(self):
        hub = F.Hub()
        self.gate_all(hub)
        run = F.run_prepare(self.V["p13"], hub=hub, dev_index=0, sfx=self.SFX, overrides={"PF_WORKERS": 3})
        first3 = ("att7", "moe_main", "moe_tiny") if len(self.EXPECT_TAGS) > 8 else ("att7", "moe_main", "bfp")
        for t in first3:
            self.assertTrue(hub.event(t, hub.started).wait(SAFETY), t)
        started_now = {t for t, e in hub.started.items() if e.is_set()}
        self.assertEqual(started_now, set(first3))   # three workers, three builds, the rest still queued
        for t in F.ALL_TAGS:   # release one by one; a freed worker takes exactly the next queued build
            hub.event(t, hub.gates).set()
        run.join(SAFETY)
        self.assertIsNone(run.exc)
        self.assertEqual(hub.peak, 3)
        self.assertEqual(run.result["prep_receipt"]["prepare_fast"]["peak_running"], 3)
        self.assertEqual(tags(run), self.EXPECT_TAGS)

    def test_no_load_attempt_or_completion_after_prepare_returns(self):
        for k in ("p1", "p13"):
            r = self.go(k)
            ret = r.end_seq
            self.assertTrue(all(l["start_seq"] < ret and l["end_seq"] < ret for l in r.hub.loads), k)
            self.assertEqual(live_pf_threads(), [])
            self.assertEqual(tags(r), self.EXPECT_TAGS)

    def test_late_first_batch_build_is_disabled_then_joined_before_return(self):
        hub = F.Hub()
        hub.event("moe_tiny", hub.gates)
        info = {}

        def open_at_bank(*a, **k):   # the mandatory-bank step runs on the main thread, with the tiny build still compiling
            info["live_then"] = live_pf_threads()
            info["tiny_running"] = hub.event("moe_tiny", hub.started).is_set()
            hub.event("moe_tiny", hub.gates).set()
        hub.hooks["_marlin_bank"] = open_at_bank
        run = F.run_prepare(self.V["p13"], hub=hub, dev_index=0, sfx=self.SFX, overrides={"NP_BUILD_S": 0.0})
        run.join(SAFETY)
        self.assertIsNone(run.exc)
        st = run.result
        rc = st["prep_receipt"]
        self.assertIn("_moe_tiny", rc["builds_late"])
        self.assertFalse(st["ma_ok"])                     # a late moe build disables the agent backend (the base's policy)
        self.assertIn("_marlin_bank", steps(run))         # ... and the base's mandatory fallback runs
        self.assertEqual(rc["mandatory"], ["bank"])
        if info["tiny_running"]:
            self.assertTrue(info["live_then"])             # prepare ran on while a compile was alive ...
        self.assertEqual(live_pf_threads(), [])            # ... but none is alive when it returns
        self.assertTrue(all(l["end_seq"] < run.end_seq for l in hub.loads))
        self.assertEqual(rc["prepare_fast"]["live_at_close"], [])

    def test_exception_in_prepare_still_joins_every_worker(self):
        hub = F.Hub()
        hub.event("olayer", hub.gates)

        def boom(*a, **k):
            hub.event("olayer", hub.started).wait(SAFETY)   # olayer is mid-compile when prepare fails
            hub.event("olayer", hub.gates).set()
            raise RuntimeError("boom in _ma_prepare")
        hub.hooks["_ma_prepare"] = boom
        run = F.run_prepare(self.V["p13"], hub=hub, dev_index=0, sfx=self.SFX)
        run.join(SAFETY)
        self.assertIsInstance(run.exc, RuntimeError)
        self.assertEqual(live_pf_threads(), [])
        self.assertTrue(all(l["end_seq"] < run.end_seq for l in hub.loads))
        self.assertNotIn("TORCH_CUDA_ARCH_LIST", os.environ)
        self.assertIsNone(run.ns["_PF_ACTIVE"])

    def test_second_prepare_in_one_process_reuses_builds_and_retries_failures(self):
        r, outs = prepare_n(self.V["p13"], 2, dev_index=0, sfx=self.SFX)
        self.assertEqual(tags(r), self.EXPECT_TAGS)   # layer 2 loaded nothing again
        rb, _ = prepare_n(self.V["base"], 2, dev_index=0, sfx=self.SFX)
        self.assertEqual(len(rb.hub.loads) - len(r.hub.loads), 4)   # base re-calls load_inline for gld/qbig/olayer/rl per layer
        hub = F.Hub()
        hub.fail["olayer"] = OSError("first attempt dies")

        def heal(i, run):
            if i == 1:
                hub.fail.pop("olayer", None)
        r2, outs2 = prepare_n(self.V["p13"], 2, per_call=heal, hub=hub, dev_index=0, sfx=self.SFX)
        self.assertEqual(tags(r2).count("olayer"), 2)   # the failure was final within layer 1 only
        self.assertIsNone(outs2[0]["v18"])
        self.assertIsNotNone(outs2[1]["v18"])

    def test_not_admitted_v18_cancels_unstarted_builds_and_consumer_first_path_builds_once(self):
        hub = F.Hub()
        hub.event("bfp", hub.gates)   # keep the single worker busy so lt/qbig/olayer/rl/gld stay queued
        run = F.run_prepare(self.V["p13"], hub=hub, dev_index=0, sfx=self.SFX, overrides={"PF_WORKERS": 1}, start=False)
        run.ns["PREP_EST_S"]["bfp"] = 1e6    # bfp not admitted: cancel() cannot stop it (running), nothing waits on it
        run.ns["PREP_EST_S"]["v18"] = 1e6    # v18 not admitted: the queued lt / qbig / olayer / rl are cancelled
        hub.on_load["gld"] = lambda: hub.event("bfp", hub.gates).set()   # gld is built by the consumer, inline
        run.start().join(SAFETY)
        self.assertIsNone(run.exc)
        t = tags(run)
        for gone in ("lt", "qbig", "olayer", "rl"):
            self.assertNotIn(gone, t)
        self.assertEqual(t.count("gld"), 1)
        gld = [l for l in run.hub.loads if l["tag"] == "gld"][0]
        self.assertEqual(gld["thread"], "pf-test-prepare")   # the consumer arrived before the worker: it built it, once
        rc = run.result["prep_receipt"]["prepare_fast"]["tasks"]
        self.assertEqual({k: rc[k]["state"] for k in ("lt", "qbig", "olayer", "rl")}, {k: "cancelled" for k in ("lt", "qbig", "olayer", "rl")})
        self.assertIsNone(run.result["v18"])


class FailureMatrix(_Base):
    """Item 1 alone must leave every outcome exactly as the base's (same fields, same fallbacks)."""

    FAILS = ("att7", "moe_tiny", "bfp", "lt", "olayer", "qbig", "rl", "gld")
    MOE_FAIL = "moe_tiny"

    @staticmethod
    def outcome(r):
        st = r.result
        return {"att_ok": st["att_ok"], "ma_ok": st["ma_ok"], "bank": st["bank"] is not None, "bfp": st["bfp"] is not None,
                "v18": st["v18"] is not None, "v18_ok": sorted(st["v18_ok"]), "gld_lt": sorted(st["gld_lt"]),
                "late": st["prep_receipt"]["builds_late"], "err": st["prep_receipt"]["builds_err"],
                "mandatory": st["prep_receipt"]["mandatory"], "steps": [s for s in steps(r)]}

    def test_item1_alone_matches_base_under_every_single_build_failure(self):
        for tag in self.FAILS:
            outs = {}
            for k in ("base", "p1"):
                hub = F.Hub()
                hub.fail[tag] = OSError(f"{tag} nvcc died")
                r = self.go(k, hub=hub)
                self.assertIsNone(r.exc, (k, tag))
                outs[k] = self.outcome(r)
            if tag == "bfp":   # the base enters bfp_prepare and fails on its first statement (the build); item 1 skips it
                for k in outs:
                    outs[k]["steps"] = [x for x in outs[k]["steps"] if x != "bfp_prepare"]
            self.assertEqual(outs["base"], outs["p1"], tag)

    def test_expected_fallbacks_are_the_bases(self):
        o = {}
        for tag in self.FAILS:
            hub = F.Hub()
            hub.fail[tag] = OSError("x")
            o[tag] = self.outcome(self.go("p13", hub=hub))
        self.assertFalse(o["att7"]["att_ok"])
        self.assertFalse(o[self.MOE_FAIL]["ma_ok"])
        self.assertTrue(o[self.MOE_FAIL]["bank"])   # genuine fallback: the bank is built
        self.assertEqual(o[self.MOE_FAIL]["mandatory"], ["bank"])
        self.assertFalse(o["bfp"]["bfp"])
        for t in ("lt", "olayer", "qbig", "rl"):
            self.assertFalse(o[t]["v18"], t)     # a v18 component failing disables v18, as before
        self.assertEqual(o["gld"]["gld_lt"], [])
        self.assertTrue(o["gld"]["v18"] and o["bfp"]["att_ok"])   # unrelated parts stay on


class Item3(_Base):
    def test_healthy_path_loads_no_sglang_jit_and_keeps_one_layout(self):
        base = self.go("base")
        self.assertIn("_sgl_jit_probe", steps(base))
        self.assertEqual(steps(base).count("_marlin_bank"), 1)   # the eager warm bank
        for k in ("p3", "p13"):
            r = self.go(k)
            self.assertNotIn("_sgl_jit_probe", steps(r))
            self.assertNotIn("_marlin_bank", steps(r))
            st = r.result
            self.assertIsNone(st["bank"])
            self.assertTrue(st["ma_ok"])
            self.assertEqual(st["sgl_jit"]["state"], "not_probed")
            self.assertEqual(st["prep_receipt"]["sgl_jit"], "not_probed")
            self.assertEqual(st["prep_receipt"]["mandatory"], [])
            self.assertEqual(steps(r), [s for s in steps(base) if s not in ("_sgl_jit_probe", "_marlin_bank")], k)

    def test_genuine_fallbacks_still_build_exactly_one_bank_like_the_base(self):
        for label, kw in (("moe builds off", {"hub_fail": "moe_tiny"}), ("moe check disagrees", {"bad": True})):
            seqs = {}
            for k in ("base", "p3", "p13"):
                hub = F.Hub()
                sb = {}
                if "hub_fail" in kw:
                    hub.fail[kw["hub_fail"]] = OSError("x")
                if kw.get("bad"):
                    sb["_np_moe_check"] = lambda st, t_end=None, weights=None: st.__setitem__("np_moe_bad", {"main"})
                r = self.go(k, hub=hub, step_behaviour=sb)
                self.assertIsNone(r.exc)
                self.assertEqual(steps(r).count("_marlin_bank"), 1, (label, k))
                self.assertIsNotNone(r.result["bank"], (label, k))
                seqs[k] = [s for s in steps(r) if s != "_sgl_jit_probe"]
            self.assertEqual(seqs["p3"], seqs["p13"], label)
            if kw.get("bad"):   # the base built its bank eagerly, early; item 3 builds it at the fallback, after the check
                moved = [s for s in seqs["base"] if s != "_marlin_bank"]
                moved.insert(moved.index("_np_moe_check") + 1, "_marlin_bank")
                self.assertEqual(seqs["p3"], moved, label)
            else:   # the mandatory bank was already at the same place in the base
                self.assertEqual(seqs["base"], seqs["p3"], label)

    def test_cold_probe_state_of_the_base_equals_the_item3_healthy_state(self):
        cold = {"_sgl_jit_probe": {"state": "cold", "detail": {}, "s": 0.0}}
        base = self.go("base", step_behaviour=cold)
        p3 = self.go("p3")
        self.assertIsNone(base.result["bank"])
        self.assertEqual(steps(p3), [s for s in steps(base) if s != "_sgl_jit_probe"])


class GateMatrix(_Base):
    """The scheduler pre-builds exactly what the consumers would build, for every gate their own code checks."""

    def scen(self):
        def o_shape(w):
            w["o"] = F.FakeTensor((8192, 512), "bfloat16", w["o"].device)

        def qkv_shape(w):
            w["qkv_gate"] = F.FakeTensor((2304, 4096), "bfloat16", w["qkv_gate"].device)

        def o_dtype(w):
            w["o"] = F.FakeTensor((8192, 1024), "float16", w["o"].device)

        def o_cpu(w):
            w["o"] = F.FakeTensor((8192, 1024), "bfloat16", w["o"].device, is_cuda=False)
        return [("h200", {0: (9, 0)}, None, None), ("sm120", {0: (12, 0)}, None, None),
                ("o wrong shape", {0: (9, 0)}, o_shape, None), ("qkv wrong shape", {0: (9, 0)}, qkv_shape, None),
                ("o fp16", {0: (9, 0)}, o_dtype, None), ("o not cuda", {0: (9, 0)}, o_cpu, None),
                ("sm90 not H200", {0: (9, 0)}, None, {0: "NVIDIA H100 80GB"})]

    def test_scheduled_set_equals_the_consumers_set(self):
        for label, caps, wm, names in self.scen():
            base = self.go("base", caps=caps, weights_mod=wm, names=names)
            p1 = self.go("p1", caps=caps, weights_mod=wm, names=names)
            self.assertIsNone(p1.exc, label)
            self.assertEqual(tags(p1), tags(base), label)
            self.assertEqual(ident(p1), ident(base), label)
            rc = p1.result["prep_receipt"]["prepare_fast"]
            for t in ("lt", "gld", "qbig", "olayer", "rl"):
                self.assertEqual(t in tags(p1), t not in rc["not_scheduled"], (label, t))
            self.assertEqual(rc["built_by_consumer"], [], label)   # no consumer had to build what the plan missed


class KnownBaseDefects(_Base):
    """Facts about the NEEDS_FIX snapshots that this delta neither causes nor repairs (KernelLab owns F1-F6)."""

    @unittest.expectedFailure
    def test_F2_no_backend_must_fail_explicitly(self):
        hub = F.Hub()
        hub.fail["moe_tiny"] = OSError("moe build died")
        r = self.go("p13", hub=hub, step_behaviour={"_marlin_bank": lambda w: (_ for _ in ()).throw(RuntimeError("bank died"))})
        if r.exc is None:   # the snapshot returns a state with neither backend: it must raise here
            st = r.result
            self.assertTrue(st["ma_ok"] or st["bank"] is not None, "prepare returned with no valid expert backend")
        else:
            self.assertIn("backend", str(r.exc))

    @unittest.expectedFailure
    def test_F3_unchecked_builds_must_not_stay_enabled(self):
        r = self.go("p13", step_behaviour={"_np_moe_check": lambda st, t_end=None, weights=None: st.__setitem__("np_moe_bad", set())},
                    overrides={"NP_CHECK_S": -1.0})
        st = r.result
        self.assertIn("moe_check", [d for d in st["prep_receipt"]["not_admitted"]])
        self.assertFalse(st["ma_ok"], "the moe check was not admitted but the agent backend stays enabled (fail-open)")


class Rnx2wLayout(_Base):
    PATH = F.RNX2W
    SFX = SFX
    EXPECT_TAGS = sorted(("att7", "moe_main", "bfp", "lt", "gld", "qbig", "olayer", "rl"))

    def test_wgs_only_healthy_state_holds_no_marlin_bank_after_item3(self):
        base = self.go("base")
        self.assertEqual(base.result["moe_layout"], "wgs_only")
        self.assertIsNotNone(base.result["bank"])   # F1 case 1 of the review: WGS copy + warm Marlin bank
        p13 = self.go("p13")
        self.assertEqual(p13.result["moe_layout"], "wgs_only")
        self.assertIsNone(p13.result["bank"])

    def test_two_moe_builds_means_eight_loads_with_identical_identities(self):
        base = self.go("base")
        self.assertEqual(tags(base), self.EXPECT_TAGS)
        for k in ("p1", "p3", "p13"):
            r = self.go(k)
            self.assertEqual(tags(r), self.EXPECT_TAGS, k)
            self.assertEqual(ident(r), ident(base), k)


class Rnx2wFailureMatrix(FailureMatrix):
    PATH = F.RNX2W
    SFX = SFX
    FAILS = ("att7", "moe_main", "bfp", "lt", "olayer", "qbig", "rl", "gld")
    MOE_FAIL = "moe_main"


class Rnx2wGateMatrix(GateMatrix):
    PATH = F.RNX2W
    SFX = SFX


if __name__ == "__main__":
    unittest.main(verbosity=2)
