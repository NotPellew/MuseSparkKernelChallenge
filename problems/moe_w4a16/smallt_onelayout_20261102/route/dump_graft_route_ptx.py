"""Compile the decode file's Triton _graft_route (cut verbatim from cand_keell_p3_sow2.py) on this GPU and dump its PTX.
Local sm_120 analysis only."""
import ast, os, sys, textwrap
import torch, triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait as _gdc_wait, gdc_launch_dependents as _gdc_launch
SRC = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'decode_layer', 'pubbase_20261102', 'keell', 'cand_keell_p3_sow2.py')
src = open(SRC).read()
tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_graft_route')
code = ast.get_source_segment(src, fn)
deco = '@triton.jit\n'
ns = {'triton': triton, 'tl': tl, '_gdc_wait': _gdc_wait, '_gdc_launch': _gdc_launch}
tmp = os.path.join(os.path.dirname(__file__), '_graft_route_cut.py')
open(tmp, 'w').write('import triton\nimport triton.language as tl\nfrom triton.language.extra.cuda import gdc_wait as _gdc_wait, gdc_launch_dependents as _gdc_launch\n\n' + deco + code + '\n')
sys.path.insert(0, os.path.dirname(__file__))
import _graft_route_cut as G
dev = 'cuda'
T = 3
pooled = torch.randn(T, 4096, device=dev).to(torch.bfloat16)
logits = torch.randn(T, 256, device=dev)
bias = torch.randn(256, device=dev) * 0.01
gpre = (0.1 * torch.randn(4096, device=dev)).to(torch.bfloat16)
ids = torch.empty(T, 8, dtype=torch.int32, device=dev); wts = torch.empty(T, 8, device=dev)
xm = torch.empty(T, 4096, dtype=torch.bfloat16, device=dev); lids = torch.empty(T, 8, dtype=torch.int32, device=dev)
ls = torch.zeros(1, dtype=torch.int32, device=dev)
k = G._graft_route[(T, 2)](pooled, logits, logits, bias, gpre, ids, wts, xm, ls, lids, SPLIT=True, EARLY=False, PACKED=0,
                          num_warps=1, launch_pdl=True)
torch.cuda.synchronize()
open(os.path.join(os.path.dirname(__file__), 'graft_route_sm120.ptx'), 'w').write(k.asm['ptx'])
open(os.path.join(os.path.dirname(__file__), 'graft_route_sm120.ttgir'), 'w').write(k.asm['ttgir'])
open(os.path.join(os.path.dirname(__file__), 'graft_route_sm120.cubin'), 'wb').write(k.asm['cubin'])
import subprocess
nvd = os.path.join(os.path.dirname(triton.__file__), 'backends', 'nvidia', 'bin', 'nvdisasm')
open(os.path.join(os.path.dirname(__file__), 'graft_route_sm120.sass'), 'w').write(
    subprocess.run([nvd, '-c', '-g', os.path.join(os.path.dirname(__file__), 'graft_route_sm120.cubin')], capture_output=True, text=True).stdout)
print('ptx lines', k.asm['ptx'].count('\n'), 'triton', triton.__version__)
