"""Exercise parent capture and layer attribution for a pre-existing child graph."""
import subprocess
import sys
import time
import torch
from torch.cuda.nvtx import range as nvtx

if sys.argv[1:] == ["worker"]:
    x = torch.ones(128, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with nvtx("E/src/attention-test"):
            y = x.sin()
        for i in range(62):
            with nvtx(f"E/layer/{i}"):
                with nvtx("E/src/qkv"):
                    y = y.sin()
                with nvtx(f"E/src/attention/{i}"):
                    y = y.cos()
                with nvtx("E/src/out_proj"):
                    y = y.sin()
    print("ready", flush=True)
    input()
    with nvtx("E/rank/0"):
        for prefix in range(0,74160,16384):
            with nvtx(f"E/chunk/{prefix}/{min(16384,74160-prefix)}"):
                graph.replay()
    torch.cuda.synchronize()
    print("done", flush=True)
    assert y.shape == x.shape
else:
    child = subprocess.Popen([sys.executable, __file__, "worker"], text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert child.stdout.readline().strip() == "ready"
    with nvtx("E_CAPTURE"):
        time.sleep(3)
        with nvtx("E/first-token"):
            child.stdin.write("go\n")
            child.stdin.flush()
            assert child.stdout.readline().strip() == "done"
        time.sleep(2)
    assert child.wait() == 0
