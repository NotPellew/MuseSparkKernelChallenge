import torch


def fake_grouped_mm(a, b, offs=None, bias=None, out_dtype=None):
    """Capturable stand-in: every group's product over all rows, kept where the row is in the group."""
    starts = torch.cat((torch.zeros(1, dtype=offs.dtype, device=offs.device), offs[:-1]))
    r = torch.arange(a.shape[0], device=a.device)
    out = torch.zeros((a.shape[0], b.shape[2]), dtype=torch.float32, device=a.device)
    for g in range(b.shape[0]):
        m = ((r >= starts[g]) & (r < offs[g])).float()[:, None]
        out += m * (a @ b[g]).float()
    return out.to(torch.bfloat16)


