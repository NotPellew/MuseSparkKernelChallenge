"""TEST-ONLY fake environment for the KPERM3 v2 runner (K3_TEST=1).  Tiny CUDA-graph-capturable 'decode layer' with a device-side call
counter so failure scenarios can appear mid-queue (exactly what the inherited soaks mishandled).  Scenario = env K3_FAKE."""
import os
import sys
import threading
import time
import types

import torch

SC = os.environ.get("K3_FAKE", "")
CTR = {}


class FakeEnv:
    def __init__(self, contract):
        self.torch = torch
        P = contract["params"]
        self.scored = list(P["scored"])
        self.scored_expected = list(P["scored"])
        self.tests, self.nearby = list(P["tests"]), list(P["nearby"])
        self.change_shapes = list(P["change_shapes"])
        self.change_keys = tuple(P["change_keys"])

    # ---- module
    def load_module(self, path):
        kp = "kp3" in os.path.basename(path)
        m = types.SimpleNamespace()
        ok_mod = types.ModuleType("k3fake_ext_moe_w4a16_kp3_x" if kp else "k3fake_ext_moe_w4a16_x")
        ok_mod.okc_run = lambda *a, **k: None
        if os.environ.get("K3_FAKE_SO"):
            ok_mod.__file__ = os.environ["K3_FAKE_SO"]
        sys.modules[ok_mod.__name__] = ok_mod
        state = {}

        def prepare(weights):
            if SC == "warm_fail":
                raise RuntimeError("warm-up prepare failed")
            t = time.time()
            print("[np1b] t=   1.0s builds", flush=True)
            if SC == "slow_prepare":
                time.sleep(22)
            bad = bool((weights["w13_sf"].view(torch.uint8)[:, 0, 0] == 0x07).any()) and SC != "badscale_ignored"
            layout = "rnx" if (bad or SC == "fallback") else "wgs_only"
            if SC != "missing_phase":
                print("[np1b] t=   3.0s moe vs Marlin check", flush=True)
            if SC == "bad_phrase":
                print("[np1b] builds late ['_moe']", flush=True)
            st = {"ma_ok": True, "moe_layout": layout, "np_rr_ok": True, "ctr": torch.zeros(1, device="cuda"), "n": 0}
            if kp:
                st["kperm3"] = int(layout == "wgs_only")
            state["st"] = st
            if SC == "late_thread":
                threading.Thread(target=time.sleep, args=(3600,), daemon=True, name="late-compile").start()
            return st

        def kernel_fn(data, st):
            if SC == "timeout" and st["n"] >= 0:
                time.sleep(100000)
            x, s = data["attn_input"], data["stream"]
            if SC != "no_launch":
                ok_mod.okc_run()
            st["ctr"].add_(1.0)
            ctr = st["ctr"]
            hidden = x * 2 + s
            if SC == "eager_fail" and not torch.cuda.is_current_stream_capturing():
                st["n"] += 1
                if st["n"] == 2:
                    hidden = hidden + 5.0
            stream = s + x
            ids = x.abs().argmax(-1, keepdim=True).to(torch.int32)
            if SC in ("late_nan", "late_wrong", "drift_ok", "idflip_small", "many_dev"):
                late = ctr > 100.0
                if SC == "late_nan":
                    hidden = torch.where(late, torch.full_like(hidden, float("nan")), hidden)
                elif SC == "late_wrong":
                    hidden = hidden + late.float() * 1.0
                elif SC == "drift_ok":
                    hidden = hidden * (1 + late.float() * 2e-3)              # beyond the 1e-3 sealed tolerance, inside the reference's 5 %
                elif SC == "idflip_small":
                    ids = torch.where(late, (ids + 1) % x.shape[-1], ids)
                elif SC == "many_dev":
                    hidden = hidden * (1 + (ctr > 3.0).float() * 2e-3)
            data["k_cache"][data["slots"]] = x[:, :4].unsqueeze(1).expand(-1, 2, -1).contiguous()
            data["v_cache"][data["slots"]] = s[:, :4].unsqueeze(1).expand(-1, 2, -1).contiguous()
            return hidden, stream, ids

        m.prepare = prepare
        m.kernel_fn = kernel_fn
        m._np_moe_build_of = lambda T, sfx=(): "wgs" if state["st"]["moe_layout"] == "wgs_only" else "main"
        m._check_guards = lambda: None
        m._state = state
        self._m = m
        return m

    def weights(self):
        w13 = torch.zeros(4, 8, 4, dtype=torch.uint8, device="cuda") + 0x30
        return {"w13_sf": w13.view(torch.float8_e4m3fn)}

    def set_bad_scales(self, weights):
        weights["w13_sf"].view(torch.uint8)[:, 0, 0] = 0x07
        return {"experts": 4}

    # ---- data / checks
    def parse_case(self, text, seed):
        return {"text": text, "seed": seed}

    def make_data(self, case, weights):
        g = torch.Generator(device="cuda").manual_seed(abs(hash(case["text"])) % 100003 + case["seed"])
        shape = (8, 16) if not (SC == "shape_skip" and case["seed"] % 13 == 2) else (8, 17)
        return {"attn_input": torch.randn(shape, generator=g, device="cuda"), "stream": torch.randn(shape, generator=g, device="cuda"),
                "k_cache": torch.zeros(64, 2, 4, device="cuda"), "v_cache": torch.zeros(64, 2, 4, device="cuda"),
                "slots": torch.arange(8, device="cuda")}

    def _expected(self, data):
        x, s = data["attn_input"], data["stream"]
        return x * 2 + s, s + x, x.abs().argmax(-1, keepdim=True).to(torch.int32)

    def ref_check(self, data, out, weights):
        h, st, ids = self._expected(data)
        if not all(torch.isfinite(t.float()).all() for t in out[:2]):
            return False, "non-finite"
        if not torch.equal(out[2], ids):
            return False, "ids differ from the reference"
        r = max(float((out[0] - h).norm() / h.norm()), float((out[1] - st).norm() / st.norm()))
        return (r < 5e-2), f"rel {r:.2e}"

    def check(self, mod, st, case, weights):
        if SC == "late_load":
            import torch.utils.cpp_extension as ce
            try:
                ce.load_inline(name="k3_late", cpp_sources="", functions=[])
            except Exception:
                pass
        if SC == "tamper" and os.environ.get("K3_SENTINEL"):
            open(os.environ["K3_SENTINEL"], "a").write("x")
        data = self.make_data(case, weights)
        out = mod.kernel_fn(data, st)
        torch.cuda.synchronize()
        if SC == "eager_fail" and case["seed"] % 100 == 1:
            out = (out[0] + 5.0, out[1], out[2])
        return self.ref_check(data, tuple(out), weights)

    def graph_check(self, mod, st, case, weights):
        data = self.make_data(case, weights)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(data, st)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mod.kernel_fn(data, st)
        g.replay(); torch.cuda.synchronize()
        if SC == "state_flip" and case["text"].startswith("t1"):
            st["moe_layout"] = "rnx"
        return self.ref_check(data, tuple(out), weights)

    def kv_of(self, data):
        return data["k_cache"][data["slots"]].clone(), data["v_cache"][data["slots"]].clone()
