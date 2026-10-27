import importlib.util
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import reference
spec = importlib.util.spec_from_file_location("cand", os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
w = reference.generate_weights(reference.WEIGHTS_SEED, device="cpu")["qkv_gate"]
lc, why = mod._lskc_pack(w)
print("pack", why, lc["q"], lc["nexc"])
bn, split = 16, 3
ent, off, cap = mod._lskc_exc(lc, bn, split)
print("shapes", ent.shape, off.shape, cap)
rows, cols = lc["rows"], lc["cols"]
source_positions = rows * w.shape[1] + cols
record_rows = []
record_cols = []
record_bits = []
for group in range(ent.shape[0]):
    for local_row in range(bn):
        for e in range(int(off[group, local_row]), int(off[group, local_row + 1])):
            record_rows.append((group // split) * bn + local_row)
            record_cols.append(int(ent[group, e]) >> 16)
            record_bits.append(int(ent[group, e]) & 0xFFFF)
record_rows = torch.tensor(record_rows)
record_cols = torch.tensor(record_cols)
record_bits = torch.tensor(record_bits)
record_positions = record_rows * w.shape[1] + record_cols
print("counts", len(record_positions), len(source_positions))
print("sets equal", torch.equal(torch.sort(record_positions).values, torch.sort(source_positions).values))
for r, c in ((1, 6843), (1, 8016), (3, 6520)):
    source_index = ((rows == r) & (cols == c)).nonzero().flatten()
    record_index = ((record_rows == r) & (record_cols == c)).nonzero().flatten()
    print("target", r, c, "source index", source_index.tolist(), "record index", record_index.tolist())
    if len(source_index):
        i = int(source_index[0])
        print("source bits", hex(int(w[r, c].view(torch.int16)) & 0xFFFF), "val bits", hex(int(lc["vals"][i].view(torch.int16)) & 0xFFFF))
        rank = torch.searchsorted(torch.tensor([(rr * (w.shape[1] // 64)) // split for rr in range(split)]), c // 64, right=True) - 1
        group = (r // bn) * split + rank
        print("source group", int(group), "local", r % bn, "offsets", off[group, r % bn:r % bn + 2].tolist())
        print("group entries", [(int(ent[group, e]) >> 16, hex(int(ent[group, e]) & 0xFFFF)) for e in range(int(off[group, r % bn]), int(off[group, r % bn + 1]))])
    if len(record_index):
        i = int(record_index[0])
        print("record bits", hex(int(record_bits[i])))
wrong = (record_rows != rows) | (record_cols != cols) | (record_bits != (w[rows, cols].view(torch.int16).to(torch.int32) & 0xFFFF))
print("ordered wrong", int(wrong.sum()))
for i in wrong.nonzero().flatten()[:10].tolist():
    print("wrong", i, "source", int(rows[i]), int(cols[i]), "record", int(record_rows[i]), int(record_cols[i]))

counts = off[:, 1:] - off[:, :-1]
groups = ent.shape[0]
entry_index = torch.arange(cap).view(1, 1, cap)
valid = entry_index < counts.unsqueeze(-1)
group = torch.arange(groups).view(groups, 1, 1)
local_row = torch.arange(bn).view(1, bn, 1)
vector_rows = ((group // split) * bn + local_row).expand(groups, bn, cap)[valid]
ent64 = ent.to(torch.int64)
vector_cols = ((ent64 >> 16) & 0xFFFF).view(groups, 1, cap).expand(groups, bn, cap)[valid]
vector_bits = (ent64 & 0xFFFF).view(groups, 1, cap).expand(groups, bn, cap)[valid].to(torch.int32)
print("vector counts", len(vector_rows), len(record_rows))
print("vector rows equal", torch.equal(vector_rows, record_rows), "cols", torch.equal(vector_cols, record_cols), "bits", torch.equal(vector_bits, record_bits))
print("vector first", list(zip(vector_rows[:20].tolist(), vector_cols[:20].tolist())))
print("scalar first", list(zip(record_rows[:20].tolist(), record_cols[:20].tolist())))
