import importlib.util,os,json,pathlib,tempfile,subprocess,sys
import torch
p=pathlib.Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261103/box/m0_box.py')
s=importlib.util.spec_from_file_location('B',p); B=importlib.util.module_from_spec(s); s.loader.exec_module(B)
a=torch.tensor([0.0],dtype=torch.bfloat16); b=torch.tensor([-0.0],dtype=torch.bfloat16)
print('CPU_BITS',json.dumps(dict(signed_zero_differing=B.bits_differing(a,b),signed_zero_identical=B.bits_identical(a,b),nan_differing=B.bits_differing(torch.tensor([float('nan')],dtype=torch.bfloat16),a),dtype_mismatch=B.bits_identical(a,a.float()))))
import torch.utils.cpp_extension as ce
print('DEFAULT_ENV',json.dumps(dict(uid=os.getuid(),home=os.environ.get('HOME'),root=ce.get_default_build_root(),overrides={k:os.environ.get(k) for k in ('MAX_JOBS','TORCH_EXTENSIONS_DIR','TRITON_CACHE_DIR')})))
d=pathlib.Path(tempfile.mkdtemp()); d.chmod(0o555)
try: (d/'root_write').write_text('x'); root_writable=True
except PermissionError: root_writable=False
pid=os.fork()
if pid==0:
 os.setgroups([]); os.setgid(65534); os.setuid(65534)
 try: (d/'user_write').write_text('x'); os._exit(0)
 except PermissionError: os._exit(13)
_,st=os.waitpid(pid,0)
print('PERMISSION_CONTROL',json.dumps(dict(mode='0555',root_writable=root_writable,unprivileged_exit=os.waitstatus_to_exitcode(st))))
assert B.bits_differing(a,b)==1 and not B.bits_identical(a,b) and not B.bits_identical(a,a.float())
assert root_writable and os.waitstatus_to_exitcode(st)==13
print('IMAGE_CPU_TARGETED PASS; GPU unused')
