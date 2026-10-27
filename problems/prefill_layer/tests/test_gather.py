import importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch, triton
import reference
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, "cand_sweep1.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
for case in (dict(batch=3, ctx=5000, layer="full", q_len=200, page=64, spread="agentic"),
             dict(batch=2, ctx=3000, layer="full", q_len=511, page=1, spread="mixed")):
    d = reference.generate_input(seed=3, **case)
    cfg = d["config"]; B = cfg["batch"]; page = cfg["page_size"]; table = d["page_table"]
    s_max = table.shape[1] * page
    kc = torch.zeros((B, s_max, 2, 64), dtype=torch.float8_e4m3fn, device="cuda"); vc = torch.zeros_like(kc)
    M._kv_gather_kernel[(B, triton.cdiv(s_max, 128))](d["k_cache"].view(torch.uint8), d["v_cache"].view(torch.uint8), table,
        d["cache_seqlens"], kc.view(torch.uint8), vc.view(torch.uint8), s_max, table.shape[1], PAGE=page, BLK=128, W=128, num_warps=4)
    ok = True
    for b in range(B):
        n = int(d["cache_seqlens"][b])
        j = torch.arange(n, device="cuda")
        rows = table[b].long()[j // page] * page + j % page
        ok &= torch.equal(kc[b, :n].view(torch.uint8), d["k_cache"].view(-1, 2, 64)[rows].view(torch.uint8))
        ok &= torch.equal(vc[b, :n].view(torch.uint8), d["v_cache"].view(-1, 2, 64)[rows].view(torch.uint8))
    print(case, "OK" if ok else "MISMATCH")
