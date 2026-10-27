import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import dense_dev as D
torch.manual_seed(0)
for (m, n, k) in ((753, 2304, 8192), (753, 4096, 8192), (3012, 8192, 1024), (300, 8192, 4096)):
    x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k ** 0.5).to(torch.bfloat16)
    ref = (x.float() @ w.float().T)
    for cfg in ((128, 128, 64, 8, 4, 3, 0, 1), (64, 128, 64, 8, 4, 3, 0, 2), (128, 64, 64, 8, 4, 2, 0, 1)):
        out = D.dense_mm(x, w, cfg, num_sms=70)
        err = float((out.float() - ref).norm() / ref.norm())
        print(m, n, k, cfg, f"{err:.2e}", "OK" if err < 1e-2 else "BAD")
