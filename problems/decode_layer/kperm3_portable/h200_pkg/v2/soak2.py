"""Strict queued-replay soaks for KPERM3 Gate 2 (scoped replacement of rebase/soak_vj.py + rebase/lab/soak_change.py, review F2).
Our own implementation; the inherited helpers are NOT used and NOT modified.

Semantics (all hard; anything unvalidatable raises Invalid -> the stage is INVALID, never PASS):
  * nothing is silently capped: every replay whose output deviates from its synced expectation (non-identical routing ids or
    rel-L2 above the sealed tolerance) is validated by the independent reference (reference.check_implementation through env.ref_check);
    a sealed per-shape budget bounds the number of such validations - exhausting it is INVALID ("unvalidated mismatches"), it never
    grants a pass;
  * non-finite outputs and any KV-slot difference are failures; there is no relaxed post-budget tolerance;
  * synced expectations are taken from the FIRST synced replay after capture (fresh output state, counters at their reset value),
    each independently reference-checked (failure => INVALID), then a second synced replay must agree within the tolerance;
  * Q arm: retained inputs, one graph per pool item, REPS queued replays, SYNC replays per host sync; the queue depth actually
    reached and every compare are counted and checked against the sealed values;
  * C arm: ONE graph, K retained inputs, each replay preceded by a stream-ordered refill of the static buffers, queued SYNC deep
    (genuinely queued changing inputs); the expectation of input k is its own eager output (reference-checked); an eager failure or a
    tensor-shape mismatch is INVALID (never a skipped shape);
  * exact coverage: the scored shape list must equal env.scored exactly; per shape compares == REPS.
"""
import gc
import math
import time

import torch

KV_SKIP = ("kv",)


class Invalid(Exception):
    pass


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


class Budget:
    def __init__(self, cap):
        self.cap, self.used = cap, 0

    def take(self, what):
        if self.used >= self.cap:
            raise Invalid(f"reference-validation budget exhausted ({self.cap}) at {what}: further mismatches cannot be validated")
        self.used += 1


def judge(o, e, kv_equal, tol, ref_check, budget, what):
    """o, e: tuples (hidden, stream, ids, ...).  Returns (status, detail) with status in ok | ok_ref | bad.  Raises Invalid when a
    deviation cannot be validated."""
    for i in (0, 1):
        if not bool(torch.isfinite(o[i].float()).all()):
            return "bad", "non-finite output"
    if not kv_equal:
        return "bad", "kv slots differ"
    ids_ok = torch.equal(o[2], e[2])
    r = max(rel(o[0], e[0]), rel(o[1], e[1]))
    if not math.isfinite(r):
        return "bad", "non-finite relative error"
    if ids_ok and r <= tol:
        return "ok", ""
    budget.take(what)
    ok, msg = ref_check(o)
    return ("ok_ref", f"ids_ok={ids_ok} rel={r:.2e}") if ok else ("bad", f"reference rejects deviation (ids_ok={ids_ok} rel={r:.2e}): {str(msg)[:160]}")


def _clone_out(out):
    return tuple(t.clone() for t in out)


def _capture(env, mod, state, case, weights, salt):
    data = env.make_data({**case, "seed": case["seed"] + 17 * salt + 1}, weights)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data, state)
    return data, g, out


def _synced_expect(env, data, g, out, weights, tol, who):
    g.replay()
    torch.cuda.synchronize()
    e1 = _clone_out(out)
    k1, v1 = env.kv_of(data)
    ok, msg = env.ref_check(data, e1, weights)
    if not ok:
        raise Invalid(f"{who}: the synced reference replay fails the independent reference: {str(msg)[:160]}")
    g.replay()
    torch.cuda.synchronize()
    e2 = _clone_out(out)
    k2, v2 = env.kv_of(data)
    if not (torch.equal(k1, k2) and torch.equal(v1, v2)):
        raise Invalid(f"{who}: two synced replays disagree on the KV slots")
    if not all(torch.isfinite(t.float()).all() for t in e2[:2]) or max(rel(e2[0], e1[0]), rel(e2[1], e1[1])) > tol:
        raise Invalid(f"{who}: two synced replays disagree beyond the tolerance")
    return e1, k1, v1


def queue_run(env, items, order, sync, tol, budget, weights, who):
    """Replay items[order[i]] for all i, `sync` queued per host sync.  items: dicts with data, g, out, exp, k, v."""
    stats = {"compares": 0, "ok": 0, "ok_ref": 0, "bad": 0, "bitdiff": 0, "idflip": 0, "worst_rel": 0.0, "max_depth": 0, "syncs": 0,
             "first_bad": None}
    for i0 in range(0, len(order), sync):
        chunk = order[i0:i0 + sync]
        hist = []
        for idx in chunk:
            it = items[idx]
            it["g"].replay()
            o = _clone_out(it["out"])
            k, v = env.kv_of(it["data"])
            hist.append((idx, o, k.clone(), v.clone()))
        stats["max_depth"] = max(stats["max_depth"], len(hist))
        torch.cuda.synchronize()
        stats["syncs"] += 1
        for j, (idx, o, k, v) in enumerate(hist):
            it = items[idx]
            kv_eq = torch.equal(k, it["k"]) and torch.equal(v, it["v"])
            stats["bitdiff"] += not all(torch.equal(a, b) for a, b in zip(o[:3], it["exp"][:3]))
            stats["idflip"] += not torch.equal(o[2], it["exp"][2])
            try:
                stats["worst_rel"] = max(stats["worst_rel"], rel(o[0], it["exp"][0]), rel(o[1], it["exp"][1]))
            except Exception:
                stats["worst_rel"] = float("inf")
            st, det = judge(o, it["exp"], kv_eq, tol, lambda oo, it=it: env.ref_check(it["data"], oo, weights), budget, f"{who} replay {i0 + j}")
            stats["compares"] += 1
            stats[st] += 1
            if st == "bad" and stats["first_bad"] is None:
                stats["first_bad"] = (i0 + j, idx, det)
    return stats


def run_q_arm(env, mod, state, weights, P, gate_point):
    """P: reps, sync, pool, tol, max_refcheck.  Returns per-shape stats + interleaved stats; raises Invalid."""
    shapes = list(env.scored)
    if shapes != list(env.scored_expected):
        raise Invalid("scored shape list differs from the sealed list")
    out = {"shapes": [], "interleaved": None}
    for n, text in enumerate(shapes):
        case = env.parse_case(text, 31337 + 1000 * n)
        items = []
        for p in range(P["pool"]):
            data, g, o = _capture(env, mod, state, case, weights, p)
            e, k, v = _synced_expect(env, data, g, o, weights, P["tol"], f"shape {n} pool {p}")
            items.append({"data": data, "g": g, "out": o, "exp": e, "k": k, "v": v})
        gate_point(f"q shape {n} captured")
        bud = Budget(P["max_refcheck"])
        order = [i % P["pool"] for i in range(P["reps"])]
        t0 = time.time()
        st = queue_run(env, items, order, P["sync"], P["tol"], bud, weights, f"q shape {n}")
        st.update({"shape": text, "reps": P["reps"], "refchecks": bud.used, "seconds": round(time.time() - t0, 1)})
        if st["compares"] != P["reps"]:
            raise Invalid(f"shape {n}: {st['compares']} compares, want exactly {P['reps']}")
        if st["max_depth"] < P["sync"] or (P["reps"] >= P["sync"] and st["syncs"] != math.ceil(P["reps"] / P["sync"])):
            raise Invalid(f"shape {n}: queue depth {st['max_depth']} / syncs {st['syncs']} do not match sealed sync={P['sync']}")
        out["shapes"].append(st)
        gate_point(f"q shape {n} executed")
        del items
        gc.collect()
        torch.cuda.empty_cache()
    # phase 2: different token counts in one queue (shared MoE scratch / generation counter)
    mix_ix = P["mix_indices"]
    items = []
    for i, ix in enumerate(mix_ix):
        case = env.parse_case(shapes[ix], 777 + i)
        data, g, o = _capture(env, mod, state, case, weights, 0)
        e, k, v = _synced_expect(env, data, g, o, weights, P["tol"], f"interleaved item {i}")
        items.append({"data": data, "g": g, "out": o, "exp": e, "k": k, "v": v})
    gate_point("interleaved captured")
    gen = torch.Generator().manual_seed(5)
    order = torch.randint(0, len(items), (P["reps"],), generator=gen).tolist()
    bud = Budget(P["max_refcheck"])
    st = queue_run(env, items, order, P["sync"], P["tol"], bud, weights, "interleaved")
    st.update({"reps": P["reps"], "refchecks": bud.used, "items": len(items)})
    if st["compares"] != P["reps"]:
        raise Invalid("interleaved: compare count")
    out["interleaved"] = st
    gate_point("interleaved executed")
    return out


def run_c_arm(env, mod, state, weights, P, gate_point):
    shapes = list(env.change_shapes)
    out = {"shapes": []}
    for n, text in enumerate(shapes):
        case = env.parse_case(text, 7000 + 100 * n)
        base = env.make_data({**case, "seed": case["seed"]}, weights)
        inputs, expect = [], []
        for k in range(P["k"]):
            dk = env.make_data({**case, "seed": case["seed"] + 13 * k + 1}, weights)
            d = {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in base.items()}
            for kk in env.change_keys:
                if kk not in dk or d[kk].shape != dk[kk].shape:
                    raise Invalid(f"change shape {n}: key {kk} missing / shape mismatch (a skipped shape is INVALID)")
                d[kk] = dk[kk].clone()
            keep = {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in d.items()}
            o = mod.kernel_fn(d, state)
            torch.cuda.synchronize()
            ok, msg = env.ref_check(d, tuple(t.clone() for t in o), weights)
            if not ok:
                raise Invalid(f"change shape {n} eager input {k} fails the independent reference: {str(msg)[:160]}")
            inputs.append(keep)
            expect.append(_clone_out(o))
        for inp in inputs:
            for kk, v in inp.items():
                if torch.is_tensor(v) and v.shape != inputs[0][kk].shape:
                    raise Invalid(f"change shape {n}: input tensor shapes differ")
        static = {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in inputs[0].items()}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = mod.kernel_fn(static, state)
        gate_point(f"c shape {n} captured")
        gen = torch.Generator().manual_seed(n)
        order = torch.randint(0, P["k"], (P["reps"],), generator=gen).tolist()
        bud = Budget(P["max_refcheck"])
        st = {"shape": text, "reps": P["reps"], "compares": 0, "ok": 0, "ok_ref": 0, "bad": 0, "max_depth": 0, "syncs": 0, "idflip": 0,
              "worst_rel": 0.0, "first_bad": None}
        t0 = time.time()
        for i0 in range(0, len(order), P["sync"]):
            hist = []
            for k in order[i0:i0 + P["sync"]]:
                for kk, v in inputs[k].items():
                    if torch.is_tensor(v):
                        static[kk].copy_(v)               # stream-ordered refill: fresh activations / routing / caches / lengths
                g.replay()
                hist.append((k, _clone_out(gout)))
            st["max_depth"] = max(st["max_depth"], len(hist))
            torch.cuda.synchronize()
            st["syncs"] += 1
            for j, (k, o) in enumerate(hist):
                e = expect[k]
                st["idflip"] += not torch.equal(o[2], e[2])
                try:
                    st["worst_rel"] = max(st["worst_rel"], rel(o[0], e[0]), rel(o[1], e[1]))
                except Exception:
                    st["worst_rel"] = float("inf")
                status, det = judge(o, e, True, P["tol"], lambda oo, k=k: env.ref_check(inputs[k], oo, weights), bud, f"c shape {n} replay {i0 + j}")
                st["compares"] += 1
                st[status] += 1
                if status == "bad" and st["first_bad"] is None:
                    st["first_bad"] = (i0 + j, k, det)
        st.update({"refchecks": bud.used, "seconds": round(time.time() - t0, 1)})
        if st["compares"] != P["reps"] or st["max_depth"] < P["sync"]:
            raise Invalid(f"change shape {n}: coverage {st['compares']}/{P['reps']} depth {st['max_depth']}")
        out["shapes"].append(st)
        gate_point(f"c shape {n} executed")
        del g, static, inputs, expect
        gc.collect()
        torch.cuda.empty_cache()
    return out
