"""One named container removal at the absolute work end; independent of launcher lifetime."""
import re, subprocess, sys, time
end=int(sys.argv[1]); name=sys.argv[2]; docker=sys.argv[3:]
assert re.fullmatch(r'm0e_offline_[0-9]+_[0-9]+',name)
while time.time()<end: time.sleep(min(30,end-time.time()))
subprocess.run(docker+['rm','-f',name],timeout=20,check=False)
