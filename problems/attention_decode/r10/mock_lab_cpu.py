"""CPU mock run of the r10 lab loop (CUDA hidden): graphs/events/streams faked, every route replaced by a torch
reference implementation that also stores the new K/V rows (so the lab's checks must pass), small contexts.
usage: CUDA_VISIBLE_DEVICES= python r10/mock_lab_cpu.py <lab.py>"""
import contextlib
import importlib.util
import sys
import types

import torch

s = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
FP8 = torch.float8_e4m3fn


class _G:
    def __init__(self):
        self.fn = None

    def replay(self):
        self.fn()


_cur = {"g": None}


@contextlib.contextmanager
def _graph(g):
    _cur["g"] = g
    yield


class _Ev:
    t = 0.0

    def __init__(self, enable_timing=True):
        pass

    def record(self):
        _Ev.t += 1.0
        self.v = _Ev.t

    def elapsed_time(self, o):
        return (o.v - self.v) * 1e-3


class _S:
    def wait_stream(self, o):
        pass


fake = types.SimpleNamespace(Stream=lambda: _S(), stream=lambda s: contextlib.nullcontext(),
                             current_stream=lambda: _S(), synchronize=lambda: None, CUDAGraph=_G, graph=_graph,
                             Event=_Ev, empty_cache=lambda: None, current_device=lambda: 0)
m.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
m.torch.cuda = fake
m.torch.device = lambda *a: torch.device("cpu")
m.torch.empty = lambda *a, **k: torch.empty(*a, **{kk: vv for kk, vv in k.items() if kk != "device"}) if (a and a[0] == 512 * 2**20 // 4) is False else torch.empty(16)


def ref_run(c, data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    x = data["qkv"]
    ksc, vsc = float(data["k_scale"]), float(data["v_scale"])
    k = m._rms_t(x[..., 1024:1152].reshape(B, L, 2, 64))
    v = x[..., 1152:1280].reshape(B, L, 2, 64).float()
    pos = data["positions"].view(B, L)
    if cfg["rope_theta"]:
        k = m._rope_t(k, pos, cfg["rope_theta"])
    data["k_cache"].view(-1, 2, 64)[data["cache_loc"]] = (k / ksc).to(FP8).reshape(-1, 2, 64)
    data["v_cache"].view(-1, 2, 64)[data["cache_loc"]] = (v / vsc).to(FP8).reshape(-1, 2, 64)
    out = torch.zeros((B, L, 1024), dtype=torch.bfloat16)
    if c[0] == "wv9nm":
        return out
    # reference output via the lab's own check math (E4M3 queries): build it per request
    hq, hkv = 16, 2
    for b in range(B):
        xb = x[b]
        q = m._rms_t(xb[:, :1024].reshape(L, hq, 64))
        seq = int(data["seq_lens"][b])
        p_ = seq + torch.arange(L)
        if cfg["rope_theta"]:
            q = m._rope_t(q, p_, cfg["rope_theta"])
        q = q.to(FP8).float() * cfg["qk_scale_factor"]
        t = torch.arange(seq + L)
        page = cfg["page_size"]
        rows = data["page_table"][b].long()[t // page] * page + t % page
        keys = data["k_cache"].view(-1, 2, 64)[rows].float() * ksc
        vals = data["v_cache"].view(-1, 2, 64)[rows].float() * vsc
        o = torch.empty((L, hq, 64))
        for j in range(L):
            p = seq + j
            lo = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            att = torch.einsum("kgd,tkd->kgt", q[j].view(hkv, 8, 64), keys[lo:p + 1]) * cfg["sm_scale"]
            o[j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, 64)
        out[b] = (m._rms_t(o) * torch.sigmoid(xb[:, 1280:].float()).view(L, hq, 64)).reshape(L, 1024).to(torch.bfloat16)
    return out


_orig_capture = m._lab10_capture


def cap(fn):
    g = _G()
    g.fn = fn
    o = fn()
    # outputs: replay writes into the same tensor
    holder = {"o": o}

    def rep():
        holder["o"].copy_(fn())
    g.fn = rep
    return g, holder["o"]


m._lab10_capture = cap
m._lab10_run = ref_run
m._choice = lambda cfg, pts: ("sl", (6, 0, 16)) if cfg["window"] else ("hyb", (0, None))
m._wv9_ok = lambda cfg, wc: True
m._table_choice = lambda cfg, pts, tab=None: None
m._h128_ok = lambda cfg: True
small = []
for t in m._LAB10_SHAPES:
    t = list(t)
    t[1] = min(t[1], 4)
    t[2] = 3000 if t[2] > 3000 else t[2]
    t[7] = 3
    small.append(tuple(t))
m._LAB10_SHAPES = small
m._lab10(1e9)
