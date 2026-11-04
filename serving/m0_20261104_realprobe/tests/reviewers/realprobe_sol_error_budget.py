import importlib.util,sys
from pathlib import Path
p=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261104_realprobe/box/hfrange.py')
s=importlib.util.spec_from_file_location('hf',p); H=importlib.util.module_from_spec(s); sys.modules[s.name]=H; s.loader.exec_module(H)
class Response:
 status=503
 def getheaders(self): return [('Content-Length','65536')]
 def read(self,n): return b'x'*min(n,65536)
class Connection:
 def request(self,*a,**k): pass
 def getresponse(self): return Response()
 def close(self): pass
b=H.Budget(8); pin=H.Pin('p',100,'1'*64,'2'*64)
c=H.Client('r','a'*40,{'p':pin},b); c.resolve=lambda p:('https','cdn.hf.co',443,'/x'); c._conn=lambda *a:Connection()
try: c.read_range('p',0,7,lambda *a:None)
except H.BudgetExceeded: print('ERROR_BODY_CAP: BudgetExceeded raised AFTER used='+str(b.used)+' cap='+str(b.cap)+' reserved='+str(b.reserved))
assert b.used==65536 and b.used>b.cap
