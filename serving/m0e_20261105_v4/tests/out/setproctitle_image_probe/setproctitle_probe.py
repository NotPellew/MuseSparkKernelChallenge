"""CPU only, inside the judge image: does setproctitle (the image's own) hide PYTHONPATH from /proc/<pid>/environ?
A child started with PYTHONPATH set renames itself as SGLang's scheduler does; the parent reads the child's
/proc/<pid>/environ and cmdline before and after the rename, exactly as box/stage2b_arm.py's proc_record does."""
import multiprocessing as mp, os, sys, time
import setproctitle

def pp_of(pid):
    env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
    return [e.decode() for e in env if e.startswith(b"PYTHONPATH=")]

def child(q_go, q_done):
    q_go.get()
    setproctitle.setproctitle("sglang::scheduler")
    q_done.put(os.environ.get("PYTHONPATH"))
    time.sleep(30)

if __name__ == "__main__":
    print("python", sys.executable, sys.version.split()[0])
    print("setproctitle", getattr(setproctitle, "__version__", "?"), setproctitle.__file__)
    print("start method", mp.get_start_method())
    ctx = mp.get_context("spawn")  # as SGLang starts its scheduler
    go, done = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=child, args=(go, done)); p.start(); time.sleep(2)
    print("before rename: child cmdline", open(f"/proc/{p.pid}/cmdline", "rb").read()[:60], "| /proc environ PYTHONPATH", pp_of(p.pid))
    go.put(1); child_env = done.get(timeout=20); time.sleep(0.5)
    print("after  rename: child cmdline", open(f"/proc/{p.pid}/cmdline", "rb").read()[:40], "| /proc environ PYTHONPATH", pp_of(p.pid))
    print("after  rename: the child's own os.environ PYTHONPATH", child_env)
    p.terminate(); p.join()
