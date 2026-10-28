"""LAB: attention prologue under PDL (orchestrator 2026-10-28 ~11:20 UTC, from dev/research/GROKBOT_answer_2026-10-28b.md
§4; CLAIMED: decode-1 sliding loses >= 1 us because ATTN7 issues its page indices and first K/V tiles only after
griddepcontrol.wait).

np2c builds ATTN7 with OKC_PDLKV = 0 (its default). vjeux's OKC_PDLKV = 1 ("PDL launches: K/V issued before
griddepcontrol.wait, q / new k,v as direct loads after it; decode_layer: build with 1") moves the page indices, the
small constants, cache_loc and the first STAGES-1 tiles' K/V (past keys, written by earlier calls) before the wait;
q and the new k / v (the qkv kernel's output) are read after it. The path is taken only when the launch has PDL
(p.pdlf), i.e. at T <= 32 in decode (_pdl(T)); other launches are unchanged.

  lab/v_pdlkv.py   np2c + ATTN7 built with -DOKC_PDLKV=1 (extension np2kv_muse_att...)
  lab/v_pdlkvq.py  v_pdlkv + the qkv projection's sk2 kernel triggers griddepcontrol.launch_dependents at entry
                   (np2c: after its main loop, so attention's pre-wait work only overlaps the qkv epilogue). Only the
                   qkv launch: bit 16 of sk2's dg argument (diagnostics, compiled out of production: SK2_DIAG 0) asks
                   for the entry trigger; the dependent always waits for qkv's completion. bf16_proj extension
                   renamed np2kvq_.
usage: python3 problems/decode_layer/rebase/lab/make_pdlkv.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2C_MD5 = "ef265935566ed8d2a51754311754e448"
base = (HERE.parent / "cand_vj_np2c.py").read_text()
if hashlib.md5(base.encode()).hexdigest() != NP2C_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")


def sub(s, old, new, count=1):
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    return s.replace(old, new)


s = sub(base, '''        _ATT7 = load_inline(name=f"np2c_muse_att_v298w1_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-O3",''',
        '''        _ATT7 = load_inline(name=f"np2kv_muse_att_v298w1_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-DOKC_PDLKV=1", "-O3",''')
(HERE / "v_pdlkv.py").write_text(s)
print(f"wrote v_pdlkv.py md5 {hashlib.md5(s.encode()).hexdigest()}")

q = sub(s, '''  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
''', '''  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  // NotPellew lab (v_pdlkvq): dg bit 16 = trigger the dependent launch at entry (the qkv projection only)
  if (pdl && ((dg >> 16) & 1)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
''')
q = sub(q, '''def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    name = bfp__sk2_name(layer, m)''', '''def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    if layer == "qkv_gate":   # NotPellew lab (v_pdlkvq): the qkv kernel triggers its dependent (attention) at entry
        dg |= 1 << 16
    name = bfp__sk2_name(layer, m)''')
q = sub(q, '''            name=f"np2c_dl_okc_bf16proj_v86y4_{arch}"''', '''            name=f"np2kvq_dl_okc_bf16proj_v86y4_{arch}"''')
(HERE / "v_pdlkvq.py").write_text(q)
print(f"wrote v_pdlkvq.py md5 {hashlib.md5(q.encode()).hexdigest()}")
