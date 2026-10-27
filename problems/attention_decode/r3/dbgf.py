import sys, importlib.util, torch
sys.path.insert(0, '.')
import reference
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
def run(batch, ctx, layer, q_len=1, page=64, seed=0, **kw):
    data = reference.generate_input(batch=batch, ctx=ctx, heads="tp8", layer=layer, seed=seed, q_len=q_len, page=page, **kw)
    d2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
    c = mod._choice(data["config"], data["page_table"].shape)
    out = mod.kernel_fn(data); torch.cuda.synchronize()
    ref, kn, vn = reference.ref_kernel(d2)
    slots = reference.new_slots(data)
    k = data["k_cache"].view(-1, 2, 64)[slots]; v = data["v_cache"].view(-1, 2, 64)[slots]
    kerr = ((k.float() - kn.float()).norm() / kn.float().norm()).item()
    verr = ((v.float() - vn.float()).norm() / vn.float().norm()).item()
    ref2 = reference.ref_kernel(d2, new_kv=(k, v))[0]
    e = ((out.float() - ref2.float()).norm() / ref2.float().norm()).item()
    per = ((out.float() - ref2.float()).view(batch, q_len, 16, 64).norm(dim=-1) / ref2.float().view(batch, q_len, 16, 64).norm(dim=-1))
    print(mod._fmt(c), batch, ctx, layer, q_len, page, f"err={e:.4f} kerr={kerr:.4f} verr={verr:.4f} worst/head={per.max().item():.4f}", per.flatten()[:16].cpu().numpy().round(3))
mod.FORCE = eval(sys.argv[2])
for a in sys.argv[3:]:
    run(**eval(f"dict({a})"))
