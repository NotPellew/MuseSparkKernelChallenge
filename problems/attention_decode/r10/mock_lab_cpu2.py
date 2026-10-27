"""Deeper CPU mock of an r10 lab file: the lab loop AND the file's own route code (_choice, _run_wv9 incl. merge_t /
merge_tu plumbing, _wv9_ok) run for real; only the CUDA modules are fakes (they check their argument lists and write
the torch reference output where the real kernels would), FA3 routes return the reference, graphs/events are faked.
usage: CUDA_VISIBLE_DEVICES= python r10/mock_lab_cpu2.py <lab.py>"""
import contextlib
import importlib.util
import sys
import types

import torch

s = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
FP8 = torch.float8_e4m3fn
CUR = {}


def ref_out(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    x = data["qkv"]
    ksc, vsc = float(data["k_scale"]), float(data["v_scale"])
    out = torch.zeros((B, L, 1024), dtype=torch.bfloat16)
    for b in range(B):
        xb = x[b]
        q = m._rms_t(xb[:, :1024].reshape(L, 16, 64))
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
        o = torch.empty((L, 16, 64))
        for j in range(L):
            p = seq + j
            lo = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            att = torch.einsum("kgd,tkd->kgt", q[j].view(2, 8, 64), keys[lo:p + 1]) * cfg["sm_scale"]
            o[j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(16, 64)
        out[b] = (m._rms_t(o) * torch.sigmoid(xb[:, 1280:].float()).view(L, 16, 64)).reshape(L, 1024).to(torch.bfloat16)
    return out


def fake_pre(data, q128=False):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    x = data["qkv"]
    ksc, vsc = float(data["k_scale"]), float(data["v_scale"])
    k = m._rms_t(x[..., 1024:1152].reshape(B, L, 2, 64))
    v = x[..., 1152:1280].reshape(B, L, 2, 64).float()
    if cfg["rope_theta"]:
        k = m._rope_t(k, data["positions"].view(B, L), cfg["rope_theta"])
    data["k_cache"].view(-1, 2, 64)[data["cache_loc"]] = (k / ksc).to(FP8).reshape(-1, 2, 64)
    data["v_cache"].view(-1, 2, 64)[data["cache_loc"]] = (v / vsc).to(FP8).reshape(-1, 2, 64)
    CUR["data"] = data
    return torch.empty((B * L, 16, 128 if q128 else 64), dtype=FP8)


class FakeM2:
    def wv9_cfgs(self):
        return [64 | (6 << 8) | (2 << 12) | (1 << 16), 128 | (4 << 8) | (2 << 12),
                128 | (4 << 8) | (2 << 12) | (32 << 20), 128 | (4 << 8) | (2 << 12) | (1 << 16) | (32 << 20)]

    def wv9_launch(self, q8, kc, vc, pt, seq, loc, qkv, ksc, vsc, out, ws, wsl, B, L, stride_pt, page, ns, stride_tok,
                   sm_log2, eps, cfgid, window, invf, rope, prof, nomerge):
        assert int(cfgid) in self.wv9_cfgs(), cfgid
        tu = (cfgid >> 20) & 32
        assert ws.numel() >= ((ns + B) if tu else B * ns) * 128 * 64
        assert 1 <= ns <= 192 and (not tu or B <= 32)
        if not nomerge:
            out.copy_(ref_out(CUR["data"]))
        CUR["pending"] = bool(nomerge)

    def wv9m_launch(self, ws, wsl, qkv, vsc, out, B, L, ns, stride_tok, eps, seq, window, tu_bn):
        assert CUR.pop("pending"), "merge without a nomerge main kernel"
        assert (tu_bn > 0 and B <= 32) or (tu_bn == 0 and 1 <= ns <= 16), (B, ns, tu_bn)
        assert seq.dtype == torch.int32 and isinstance(window, int)
        out.copy_(ref_out(CUR["data"]))

    def wv_launch(self, *a):
        raise RuntimeError("wv8 not mocked")


fm = FakeM2()
m._M2["mod"] = m._WV9["mod"] = m._WV8["mod"] = fm
m._WV9["cfgs"] = set(fm.wv9_cfgs())
m._pre = fake_pre
if hasattr(m, "_pre_r"):
    m._pre_r = lambda data: fake_pre(data)
m._run_sl = lambda data, sc: (fake_pre(data), ref_out(data))[1]
m._dev_state = lambda dev: {}
m._inv_freq = lambda st, theta, dev: torch.zeros(32)
m._run_h128 = lambda data, hc: (fake_pre(data), ref_out(data))[1]
m._run_hybrid = lambda data, hc: (fake_pre(data), ref_out(data))[1]
_real_choice = m._choice


def choice(cfg, pts):
    c = _real_choice(cfg, pts)
    if c[0] in ("k1", "c1", "sl", "wv", "wv8"):
        c = ("h128", (0, None)) if cfg["batch"] >= 8 else ("hyb", (0, None))
    return c


m._choice = choice
m._HAS_FA3 = True


class _G:
    def replay(self):
        self.fn()


@contextlib.contextmanager
def _graph(g):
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


fake = types.SimpleNamespace(Stream=lambda: _S(), stream=lambda s: contextlib.nullcontext(), current_stream=lambda: _S(),
                             synchronize=lambda: None, CUDAGraph=_G, graph=_graph, Event=_Ev, empty_cache=lambda: None,
                             current_device=lambda: 0, is_available=lambda: True,
                             get_device_capability=lambda *a: (9, 0),
                             get_device_properties=lambda *a: types.SimpleNamespace(shared_memory_per_block_optin=232448, multi_processor_count=132))
_torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
_torch.cuda = fake
_torch.device = lambda *a: torch.device("cpu")
_torch.empty = lambda *a, **k: torch.empty(16) if (a and a[0] == 512 * 2**20 // 4) else torch.empty(*a, **{kk: vv for kk, vv in k.items() if kk != "device"})
m.torch = _torch


def cap(fn):
    g = _G()
    o = fn()
    g.fn = lambda: o.copy_(fn())
    return g, o


m._lab10_capture = cap
small = []
for t in m._LAB10_SHAPES:
    t = list(t)
    t[1] = min(t[1], 6) if t[1] != 32 else 32
    t[2] = min(t[2], 2500)
    t[7] = 2
    small.append(tuple(t))
m._LAB10_SHAPES = small
m._lab10(1e9)
