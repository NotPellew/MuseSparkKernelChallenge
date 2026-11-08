"""Opus v3 review probe (CPU only), fast form.

1. Builds the v2 and v3 decode-ka constructions twice: by an independent hand replication and by executing the
   producer's own source (AST); asserts the tensors are identical.
2. Runs the pinned m0_box.ref_reference (FP64, stock_first=True) once per (version, family, T): the authority.
3. A scalar replica of the one-product chain, using only the pinned module's own helpers (ref_e4m3, ref_stock_first,
   ref_bf16), must equal the pinned reference bit for bit on every element of every case (non-hot = +0 exactly).
4. Decode-error mutants (emulating a kernel that misreads one magnitude) are run through the validated replica;
   per token: does the BF16 answer change? A mutant no token sees is invisible to decode-ka's bit comparison.
Exactness of the replica: each output element has exactly one nonzero product (checked), FP64 sums of one product and
signed zeros are exact, and the norm's mean over 4096 entries with one nonzero is z^2/4096 exactly.
"""
import argparse, ast, copy, hashlib, importlib.util, json, pathlib, types
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--repo', type=pathlib.Path, required=True)
ap.add_argument('--out', type=pathlib.Path, required=True)
a = ap.parse_args()
torch.set_grad_enabled(False); torch.set_num_threads(6)
R = a.repo.resolve()
Bp = R / 'serving/m0_20261103/box/m0_box.py'
spec = importlib.util.spec_from_file_location('m0_box_pinned', Bp); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
GS_GATE, GS_UP = 2.0 ** -9, 2.0 ** -8
FAM = {'lut': (0x01, 0x3F), 'prmt': (0x08, 0x3F), 'prmt_sc6': (0x40, 0x7E)}
E2M1 = torch.tensor(B.REF_E2M1, dtype=torch.float64)


def synth(scale_lo, scale_hi, seed=3, lo=64):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    u8 = lambda *s: torch.randint(0, 256, s, generator=gen, dtype=torch.uint8)
    sc = lambda *s: torch.randint(scale_lo, scale_hi + 1, s, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    eff = (1.0 + (torch.randn(4096, generator=gen) * 0.05).to(torch.bfloat16).float()).to(torch.bfloat16)
    g = u8(32, 8192, 2048); gs = sc(32, 8192, 256); d = u8(32, 4096, 2048); ds = sc(32, 4096, 256)
    return types.SimpleNamespace(gate_up_proj=g, gate_up_proj_weight_scale=gs, down_proj=d, down_proj_weight_scale=ds,
                                 gate_up_proj_weight_scale_2=torch.tensor([[GS_GATE, GS_UP]] * 32),
                                 down_proj_weight_scale_2=torch.full((32,), 2.0 ** -9), local_expert_offset=lo, eff=eff)


def code14(r, m=1):
    c = 1 + (r * m) % 14
    return c + (c >= 8).to(c.dtype)


def put_codes(L, gate_up_code):
    L.gate_up_proj.zero_(); L.down_proj.zero_()
    rows = torch.arange(8192); k = rows % 4096
    L.gate_up_proj[:, rows, k // 2] = (gate_up_code(rows) << (4 * (k % 2))).to(torch.uint8)
    j = torch.arange(4096)
    L.down_proj[:, j, j // 2] = (code14(j, 5) << (4 * (j % 2))).to(torch.uint8)


def build_v2(fam):
    s_lo, s_hi = FAM[fam]; L = synth(s_lo, s_hi)
    for sf in (L.gate_up_proj_weight_scale, L.down_proj_weight_scale):
        sf.view(torch.uint8).view(-1)[0] = s_lo; sf.view(torch.uint8).view(-1)[1] = s_hi
    put_codes(L, code14)
    return L


def build_v3(fam):
    s_lo, s_hi = FAM[fam]; L = synth(s_lo, s_hi)
    put_codes(L, lambda r: torch.where(r < 4096, 1 + r % 7, code14(r)))
    cols = torch.arange(64) * 61 % 4096; mid = (s_lo + s_hi + 1) // 2
    for sf, rr in ((L.gate_up_proj_weight_scale, torch.cat((cols, 4096 + cols))), (L.down_proj_weight_scale, cols)):
        b = sf.view(torch.uint8); blk = (rr % 4096) // 16
        hot = b[:, rr, blk].clone()
        b[:, rr, blk] = torch.where(hot < mid, hot + (mid - s_lo), hot)
        b[0, 0, 255] = s_lo; b[0, 1, 255] = s_hi
    return L


def producer_layer(qpath, fam):
    src = qpath.read_text(); tree = ast.parse(src)
    names = {'synthetic_layer', 'ka_code', 'ka_gate_up_code', 'configure_decode_ka'}
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = dict(types=types, torch=torch, GS_GATE=GS_GATE, GS_UP=GS_UP,
               make_norm=lambda dev, eff: types.SimpleNamespace(_get_effective_weight=lambda: eff))
    exec(compile(ast.Module(body=copy.deepcopy(fns), type_ignores=[]), str(qpath), 'exec'), env)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'check_decode_ka')
    loop = next(n for n in fn.body if isinstance(n, ast.For))
    setup = []
    for n in loop.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and getattr(n.value.func, 'id', '') == 'build_fast':
            break
        setup.append(n)

    class CPU(ast.NodeTransformer):
        def visit_Constant(self, node):
            return ast.copy_location(ast.Constant('cpu'), node) if node.value == 'cuda' else node
    mod = ast.fix_missing_locations(CPU().visit(ast.Module(body=copy.deepcopy(setup), type_ignores=[])))
    s_lo, s_hi = FAM[fam]; env.update(fam=fam, s_lo=s_lo, s_hi=s_hi)
    exec(compile(mod, 'setup', 'exec'), env)
    return env['layer']


def inputs(T, lo):
    x = torch.zeros((T, 4096), dtype=torch.bfloat16)
    x[torch.arange(T), torch.arange(T) * 61 % 4096] = 256.0
    ids = torch.full((T, 8), (lo + 136) % 256, dtype=torch.int32); ids[:, 0] = lo + torch.arange(T) % 32
    tw = torch.full((T, 8), 0.125)
    return x, ids, tw


def nib(codes_u8, row, col):
    byte = codes_u8[row, col // 2].long()
    return (byte >> (4 * (col % 2))) & 15


def fp4(n):
    v = E2M1[n & 7]
    return torch.where(n >= 8, -v, v)


def e4m3(byte_u8):
    return B.ref_e4m3(byte_u8.to(torch.uint8).view(torch.float8_e4m3fn))


class Chain:
    """Per-token hot values read by the one product, with hooks for mutants."""
    def __init__(self, L, T):
        self.L = L; self.T = T; lo = L.local_expert_offset
        self.le = torch.arange(T) % 32; self.c = torch.arange(T) * 61 % 4096; self.blk = self.c // 16
        g13 = L.gate_up_proj_weight_scale.view(torch.uint8); g2 = L.down_proj_weight_scale.view(torch.uint8)
        self.sg = g13[self.le, self.c, self.blk].long(); self.su = g13[self.le, 4096 + self.c, self.blk].long()
        self.sd = g2[self.le, self.c, self.blk].long()
        self.cg = torch.stack([nib(L.gate_up_proj[e], int(r), int(r)) for e, r in zip(self.le, self.c)])
        self.cu = torch.stack([nib(L.gate_up_proj[e], 4096 + int(r), int(r)) for e, r in zip(self.le, self.c)])
        self.cd = torch.stack([nib(L.down_proj[e], int(r), int(r)) for e, r in zip(self.le, self.c)])
        self.gs13 = B.ref_bf16(L.gate_up_proj_weight_scale_2.double()); self.gs2 = B.ref_bf16(L.down_proj_weight_scale_2.double())
        self.eff = L.eff.double()[self.c]

    def answer(self, sg=None, su=None, sd=None, cg=None, cu=None, cd=None, up_col=0, gate_col=0, y_mult=1.0, le_scale=None, eff=None):
        sg = self.sg if sg is None else sg; su = self.su if su is None else su; sd = self.sd if sd is None else sd
        cg = self.cg if cg is None else cg; cu = self.cu if cu is None else cu; cd = self.cd if cd is None else cd
        le = self.le if le_scale is None else le_scale
        x = torch.full((self.T,), 256.0, dtype=torch.float64)
        accg = x * (fp4(cg) * e4m3(sg)); accu = x * (fp4(cu) * e4m3(su))
        gate = B.ref_bf16(B.ref_stock_first(accg) * self.gs13[le, gate_col])
        up = B.ref_bf16(B.ref_stock_first(accu) * self.gs13[le, up_col])
        act = B.ref_bf16(gate / (1.0 + torch.exp(-gate)) * up)
        acc2 = act * (fp4(cd) * e4m3(sd))
        y = B.ref_bf16(B.ref_stock_first(acc2) * self.gs2[le]) * y_mult
        z = y * (self.eff if eff is None else eff)
        zn = z * torch.rsqrt(z.pow(2) / 4096.0 + 1e-8)
        # the pinned reference index_adds onto a +0 buffer, so a -0 contribution becomes +0
        out = B.ref_bf16(torch.zeros_like(zn) + zn * 0.125).to(torch.bfloat16)
        return out, dict(accg=accg, accu=accu, gate=gate, up=up, act=act, acc2=acc2, y=y, z=z)


def changed(a0, a1):
    return a0.view(torch.int16) != a1.view(torch.int16)


def neighbour(b):  # a different, valid E4M3 byte one mantissa step away
    return torch.where(b - 1 >= 1, b - 1, b + 1)


rows = []; xcheck = {}
for ver, builder, q in (('v2', build_v2, R / 'serving/m0e_offline_20261108_v2/qualify_offline.py'),
                        ('v3', build_v3, R / 'serving/m0e_offline_20261108_v3/qualify_offline.py')):
    for fam in FAM:
        s_lo, s_hi = FAM[fam]
        L = builder(fam); P = producer_layer(q, fam)
        same = all(torch.equal(getattr(L, n).view(torch.uint8) if getattr(L, n).dtype == torch.float8_e4m3fn else getattr(L, n),
                               getattr(P, n).view(torch.uint8) if getattr(P, n).dtype == torch.float8_e4m3fn else getattr(P, n))
                   for n in ('gate_up_proj', 'gate_up_proj_weight_scale', 'down_proj', 'down_proj_weight_scale',
                             'gate_up_proj_weight_scale_2', 'down_proj_weight_scale_2'))
        same = same and torch.equal(L.eff, P._modules['post_expert_norm']._get_effective_weight())
        xcheck[f'{ver}/{fam}'] = bool(same); assert same, (ver, fam)
        del P
        b13 = L.gate_up_proj_weight_scale.view(torch.uint8); b2 = L.down_proj_weight_scale.view(torch.uint8)
        for T in (32, 64):
            x, ids, tw = inputs(T, L.local_expert_offset)
            ref = B.ref_reference(L, L.eff, x, ids, tw, L.local_expert_offset, torch.float64, stock_first=True)
            ch = Chain(L, T); ans, mid = ch.answer()
            full = torch.zeros((T, 4096), dtype=torch.bfloat16); full[torch.arange(T), ch.c] = ans
            replica_exact = bool(torch.equal(full.view(torch.int16), ref.view(torch.int16)))
            if not replica_exact:
                bad = (full.view(torch.int16) != ref.view(torch.int16)).nonzero().tolist()[:5]
                print('MISMATCH', ver, fam, T, bad, [(float(full[i, j]), float(ref[i, j])) for i, j in bad], flush=True)
            assert replica_exact, ('replica != pinned reference', ver, fam, T)
            nzt = ans != 0
            sat = ans.float().abs() == 8.0
            m = {}
            m['any_x2_before_norm'] = changed(ans, ch.answer(y_mult=2.0)[0])
            m['up_uses_up_global_column'] = changed(ans, ch.answer(up_col=1)[0])
            m['gate_uses_up_global_column'] = changed(ans, ch.answer(gate_col=1)[0])
            m['gate_scale_byte_neighbour'] = changed(ans, ch.answer(sg=neighbour(ch.sg))[0])
            m['up_scale_byte_neighbour'] = changed(ans, ch.answer(su=neighbour(ch.su))[0])
            m['down_scale_byte_neighbour'] = changed(ans, ch.answer(sd=neighbour(ch.sd))[0])
            nb = lambda t, rowoff: t.view(torch.uint8)[ch.le, rowoff + ch.c, (ch.blk + 1) % 256].long()
            m['gate_scale_next_block'] = changed(ans, ch.answer(sg=nb(L.gate_up_proj_weight_scale, 0))[0])
            m['up_scale_next_block'] = changed(ans, ch.answer(su=nb(L.gate_up_proj_weight_scale, 4096))[0])
            m['down_scale_next_block'] = changed(ans, ch.answer(sd=nb(L.down_proj_weight_scale, 0))[0])
            step = lambda cc: (cc & 8) | torch.where((cc & 7) < 7, (cc & 7) + 1, (cc & 7) - 1)
            m['gate_fp4_magnitude_step'] = changed(ans, ch.answer(cg=step(ch.cg))[0])
            m['up_fp4_magnitude_step'] = changed(ans, ch.answer(cu=step(ch.cu))[0])
            m['down_fp4_magnitude_step'] = changed(ans, ch.answer(cd=step(ch.cd))[0])
            m['up_sign_flip'] = changed(ans, ch.answer(cu=ch.cu ^ 8)[0])
            m['gate_sign_flip'] = changed(ans, ch.answer(cg=ch.cg ^ 8)[0])
            m['norm_gain_plus_one_bf16_step'] = changed(ans, ch.answer(eff=ch.eff * (1 + 2.0 ** -7))[0])
            # wrong expert's scales (codes are identical across experts in this construction)
            le2 = (ch.le + 1) % 32
            m['scales_of_wrong_expert'] = changed(ans, ch.answer(sg=b13[le2, ch.c, ch.blk].long(), su=b13[le2, 4096 + ch.c, ch.blk].long(),
                                                                sd=b2[le2, ch.c, ch.blk].long(), le_scale=le2)[0])
            if fam == 'prmt_sc6':
                drop5 = lambda s: torch.where(((s - 0x40) & 32) != 0, s - 32, (s + 32).clamp(max=0x7E))
                m['sc6_gate_top_bit_misread'] = changed(ans, ch.answer(sg=drop5(ch.sg))[0])
                m['sc6_down_top_bit_misread'] = changed(ans, ch.answer(sd=drop5(ch.sd))[0])
            mag = [k for k in m if 'sign' not in k]
            blind_all_mag = torch.ones(T, dtype=torch.bool)
            for k in mag:
                blind_all_mag &= ~m[k]
            hot = dict(gate=ch.sg, up=ch.su, down=ch.sd)
            rec = dict(version=ver, family=fam, T=T, replica_equals_pinned_reference=replica_exact,
                       zero_tokens=int((~nzt).sum()), saturated_tokens_answer_pm8=int(sat.sum()),
                       magnitude_sensitive_tokens=int((~blind_all_mag & nzt).sum()),
                       tokens_blind_to_every_magnitude_mutant=int(blind_all_mag.sum()),
                       mutant_tokens_detected={k: int(v.sum()) for k, v in m.items()},
                       min_abs_acc2_over_flush_threshold=float((mid['acc2'].abs() / 2.0 ** -15).min()),
                       z_abs_min=float(mid['z'].abs().min()), z_abs_median=float(mid['z'].abs().median()), z_abs_max=float(mid['z'].abs().max()),
                       hot_scale_bytes={k: sorted(set(v.tolist())) for k, v in hot.items()},
                       hot_gate_codes=sorted(set(ch.cg.tolist())), hot_up_codes=sorted(set(ch.cu.tolist())), hot_down_codes=sorted(set(ch.cd.tolist())),
                       tensor_byte_range=dict(gate_up=[int(b13.min()), int(b13.max())], down=[int(b2.min()), int(b2.max())]),
                       answer_values=sorted(set(ans.float().tolist())))
            rows.append(rec)
            print(json.dumps({k: rec[k] for k in ('version', 'family', 'T', 'zero_tokens', 'saturated_tokens_answer_pm8',
                                                   'magnitude_sensitive_tokens', 'tokens_blind_to_every_magnitude_mutant')}), flush=True)
        del L
out = dict(scope='CPU only; pinned independent reference + validated exact replica; mutants emulate kernel decode errors',
           m0_box_md5=hashlib.md5(Bp.read_bytes()).hexdigest(), replication_equals_producer=xcheck, rows=rows)
a.out.write_text(json.dumps(out, indent=1) + '\n')
