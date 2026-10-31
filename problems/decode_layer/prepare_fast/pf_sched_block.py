# >>> prepare_fast pf1 BEGIN (item 1: one scheduling batch for every load_inline build; source of truth is
# problems/decode_layer/prepare_fast/pf_sched_block.py, inserted verbatim by pf_patch.py)
import os as _pf_os
import threading as _pf_th
import time as _pf_time

PF_WORKERS = @@PF_WORKERS@@   # concurrent build workers (nvcc/g++ children); the old batch ran 5 at once
PF_ARCH_ENV = "TORCH_CUDA_ARCH_LIST"

_PF_CELLS = {}
_PF_CELLS_LOCK = _pf_th.Lock()
_PF_ENV_LOCK = _pf_th.Lock()
_PF_TLS = _pf_th.local()
_PF_ACTIVE = None


class _PfCell:
    """One build identity (builder name + bound arguments): run once, later callers join it."""
    __slots__ = ("done", "value", "error", "by_sched")

    def __init__(self, by_sched):
        self.done = _pf_th.Event()
        self.value = None
        self.error = None
        self.by_sched = by_sched


def _pf_once(fn):
    """Build-once wrapper for a load_inline builder that is not already memoised in a module global. The
    scheduler's thunk and the consumer's later call hit the same cell, so there is exactly one load_inline call
    per build identity per process, and a consumer that arrives early waits for it instead of compiling again."""
    import inspect
    sig = inspect.signature(fn)

    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        key = (fn.__name__, repr(sorted(bound.arguments.items())))
        with _PF_CELLS_LOCK:
            cell = _PF_CELLS.get(key)
            owner = cell is None
            if owner:
                cell = _PF_CELLS[key] = _PfCell(getattr(_PF_TLS, "sched_task", None) is not None)
        if owner:
            try:
                cell.value = fn(*args, **kwargs)
            except BaseException as ex:  # noqa: BLE001
                cell.error = ex
                raise
            finally:
                cell.done.set()
            return cell.value
        cell.done.wait()
        if cell.error is not None:
            raise cell.error
        return cell.value
    wrapper.__name__ = fn.__name__
    wrapper.__qualname__ = fn.__qualname__
    wrapper.__doc__ = fn.__doc__
    wrapper.__wrapped__ = fn
    return wrapper


def _pf_once_reset_errors():
    """A failed build is final within one prepare (no second attempt after the scheduled one); the next prepare
    (next layer) may try again."""
    with _PF_CELLS_LOCK:
        for k in [k for k, c in _PF_CELLS.items() if c.done.is_set() and c.error is not None]:
            del _PF_CELLS[k]


def _pf_arch_list(major, minor):
    """The value att7's build needs in TORCH_CUDA_ARCH_LIST (its extra_cuda_cflags carry no -gencode)."""
    return f"{major}.{minor}" + ("a" if major == 9 else "")


def _pf_set_arch_env(major, minor):
    """Legacy path for a standalone _att7() call outside the scheduler: set the arch list once. Inside the
    scheduler the value is already in place (set before any worker started), so this only reads."""
    want = _pf_arch_list(major, minor)
    if _pf_os.environ.get(PF_ARCH_ENV) != want:
        with _PF_ENV_LOCK:
            _pf_os.environ[PF_ARCH_ENV] = want


class _PfTask:
    __slots__ = ("name", "fn", "deps", "state", "err", "t0", "t1", "worker", "prio", "idx")

    def __init__(self, name, fn, deps, idx):
        self.name, self.fn, self.deps, self.idx = name, fn, tuple(deps), idx
        self.state, self.err, self.t0, self.t1, self.worker, self.prio = "pending", None, None, None, None, 0


class _PfSched:
    """Bounded, dependency-aware batch of build tasks. Workers are real threads bound to `dev` (a worker's own
    CUDA current device, not the thread default). TORCH_CUDA_ARCH_LIST is set in start() before any worker exists
    and restored in close() after every worker has exited. close() joins every worker: prepare never returns with a
    live compiler thread. A started compile cannot be preempted; only tasks that have not started can be cancelled."""

    def __init__(self, workers, dev, arch=None, clock=None):
        self.workers = max(1, int(workers))
        self.dev = dev
        self.arch = arch
        self.clock = clock or _pf_time.time
        self.t_origin = self.clock()
        self.cond = _pf_th.Condition()
        self.tasks = {}
        self.threads = []
        self.started = False
        self.closing = False
        self.closed = False
        self.running = 0
        self.peak = 0
        self.waited = {}
        self.not_scheduled = {}
        self._env_prev = None
        self._env_set = False
        self.close_wait_s = 0.0
        self.live_at_close = []

    # -- building the graph ---------------------------------------------------------------------------------
    def add(self, name, fn, deps=()):
        if self.started:
            raise RuntimeError("prepare_fast: add() after start()")
        if name in self.tasks:
            raise ValueError(f"prepare_fast: duplicate task {name!r}")
        for d in deps:
            if d not in self.tasks:
                raise ValueError(f"prepare_fast: task {name!r} depends on unknown/later task {d!r}")
        self.tasks[name] = _PfTask(name, fn, deps, len(self.tasks))

    def skip(self, name, why):
        self.not_scheduled[name] = why

    # -- lifecycle ------------------------------------------------------------------------------------------
    def start(self):
        global _PF_ACTIVE
        if self.started:
            raise RuntimeError("prepare_fast: start() twice")
        self.started = True
        _pf_once_reset_errors()
        if self.arch is not None:
            env = _pf_os.environ
            self._env_prev = env.get(PF_ARCH_ENV)
            env[PF_ARCH_ENV] = _pf_arch_list(*self.arch)
            self._env_set = True
        _PF_ACTIVE = self
        for i in range(min(self.workers, len(self.tasks))):
            th = _pf_th.Thread(target=self._worker, args=(i,), name=f"pf-build-{i}")
            self.threads.append(th)
        for th in self.threads:
            th.start()

    def _next_locked(self):
        while True:
            if self.closing:
                return None
            pending = sorted((t for t in self.tasks.values() if t.state == "pending"), key=lambda t: (t.prio, t.idx))
            if not pending:
                return None
            changed = False
            for t in pending:
                ds = [self.tasks[d].state for d in t.deps]
                if any(s in ("error", "cancelled", "skipped") for s in ds):
                    t.state = "skipped"
                    t.err = RuntimeError(f"prepare_fast: {t.name} skipped, a dependency did not finish")
                    changed = True
                    continue
                if all(s == "done" for s in ds):
                    return t
            if changed:
                self.cond.notify_all()
                continue
            self.cond.wait()

    def _worker(self, idx):
        try:
            while True:
                with self.cond:
                    task = self._next_locked()
                    if task is None:
                        return
                    task.state, task.worker, task.t0 = "running", idx, self.clock() - self.t_origin
                    self.running += 1
                    self.peak = max(self.peak, self.running)
                err = None
                _PF_TLS.sched_task = task.name
                try:
                    with torch.cuda.device(self.dev):
                        task.fn()
                except BaseException as ex:  # noqa: BLE001
                    err = ex
                finally:
                    _PF_TLS.sched_task = None
                with self.cond:
                    task.t1 = self.clock() - self.t_origin
                    task.err = err
                    task.state = "error" if err is not None else "done"
                    self.running -= 1
                    self.cond.notify_all()
        finally:
            with self.cond:
                self.cond.notify_all()

    # -- consumers ------------------------------------------------------------------------------------------
    def wait(self, name, deadline=None):
        """Block until the task is finished (or the absolute deadline passes). A task nobody scheduled returns
        None at once (the caller builds inline, as before)."""
        t_in = self.clock()
        with self.cond:
            task = self.tasks.get(name)
            if task is None:
                return None
            if task.state == "pending":
                task.prio = -1   # a consumer is waiting: start it before the others
                self.cond.notify_all()
            while task.state in ("pending", "running"):
                if deadline is None:
                    self.cond.wait()
                else:
                    rem = deadline - self.clock()
                    if rem <= 0:
                        break
                    self.cond.wait(rem)
            self.waited[name] = self.waited.get(name, 0.0) + (self.clock() - t_in)
            return task.state

    def result(self, name):
        """wait() + raise the build's own exception when it failed (or was skipped / cancelled)."""
        state = self.wait(name)
        if state in ("error", "skipped"):
            raise self.tasks[name].err
        if state == "cancelled":
            raise RuntimeError(f"prepare_fast: build {name} was cancelled")
        return state

    def join_group(self, names, deadline=None):
        """Wait for a group (old batch semantics). Returns (late, failed): `late` = names not finished by the
        absolute deadline (a task that has not started is cancelled and never starts; a started one keeps running
        and is joined by close()), `failed` = {name: exception}."""
        t_in = self.clock()
        with self.cond:
            for n in names:
                t = self.tasks[n]
                if t.state == "pending":
                    t.prio = -1
            self.cond.notify_all()
            while any(self.tasks[n].state in ("pending", "running") for n in names):
                if deadline is None:
                    self.cond.wait()
                else:
                    rem = deadline - self.clock()
                    if rem <= 0:
                        break
                    self.cond.wait(rem)
            late, failed = set(), {}
            for n in names:
                t = self.tasks[n]
                if t.state == "pending":
                    t.state, t.err = "cancelled", RuntimeError("prepare_fast: not started before its deadline")
                    late.add(n)
                elif t.state == "running":
                    late.add(n)
                elif t.state in ("error", "skipped"):
                    failed[n] = t.err
            self.cond.notify_all()
            self.waited["group:" + ",".join(names)] = self.clock() - t_in
            return late, failed

    def cancel(self, names):
        """Cancel tasks that have not started. Returns the names actually cancelled (running ones are not)."""
        out = []
        with self.cond:
            for n in names:
                t = self.tasks.get(n)
                if t is not None and t.state == "pending":
                    t.state, t.err = "cancelled", RuntimeError(f"prepare_fast: {n} cancelled")
                    out.append(n)
            self.cond.notify_all()
        return out

    def close(self, timeout=None):
        """Cancel what has not started, join every worker, then restore the arch env. Idempotent. With a timeout a
        worker that is still alive raises (no qualifying return); the env is then left as it is."""
        global _PF_ACTIVE
        if self.closed:
            return
        t_in = self.clock()
        with self.cond:
            self.closing = True
            for t in self.tasks.values():
                if t.state == "pending":
                    t.state, t.err = "cancelled", RuntimeError(f"prepare_fast: {t.name} cancelled at close")
            self.cond.notify_all()
        for th in self.threads:
            th.join(None if timeout is None else max(0.0, timeout - (self.clock() - t_in)))
        self.close_wait_s = self.clock() - t_in
        alive = [th.name for th in self.threads if th.is_alive()]
        if alive:
            self.live_at_close = alive
            raise RuntimeError(f"prepare_fast: build workers still running at close: {alive}")
        if self._env_set:
            env = _pf_os.environ
            if self._env_prev is None:
                env.pop(PF_ARCH_ENV, None)
            else:
                env[PF_ARCH_ENV] = self._env_prev
            self._env_set = False
        self.closed = True
        if _PF_ACTIVE is self:
            _PF_ACTIVE = None

    def receipt(self):
        rows = {}
        for n, t in self.tasks.items():
            rows[n] = {"state": t.state, "worker": t.worker, "t0": None if t.t0 is None else round(t.t0, 2),
                       "t1": None if t.t1 is None else round(t.t1, 2),
                       "dur_s": None if t.t1 is None else round(t.t1 - t.t0, 2),
                       "err": None if t.err is None or t.state not in ("error",) else repr(t.err)[:160]}
        return {"version": "pf1", "workers": self.workers, "peak_running": self.peak, "tasks": rows,
                "not_scheduled": dict(self.not_scheduled),
                "waited_s": {k: round(v, 2) for k, v in self.waited.items()},
                "close_wait_s": round(self.close_wait_s, 2), "live_at_close": list(self.live_at_close),
                "closed": self.closed, "arch_env": None if self.arch is None else _pf_arch_list(*self.arch),
                "built_by_consumer": sorted(k[0] for k, c in _PF_CELLS.items() if c.done.is_set() and not c.by_sched)}


def _pf_make_sched(weights, dev, first_fns, workers=None, clock=None):
    """Every independent load_inline build of one prepare(), in one batch. The first batch (what the old prepare
    joined at NP_BUILD_S) comes first, then the builds the old prepare ran one after another. Each later build is
    scheduled only where its consumer would run it (the same gates as the consumer's own checks)."""
    major, minor = torch.cuda.get_device_capability(dev)
    s = _PfSched(PF_WORKERS if workers is None else workers, dev, arch=(major, minor), clock=clock)
    for f in first_fns:
        s.add(f.__name__, f)
    s.add("bfp", bfp__get_ext)
    props = torch.cuda.get_device_properties(dev)
    if (props.major, props.minor) == (9, 0) and tt_lt__LT_H200_FIXED:   # tt_lt_prepare_cublaslt's gate
        s.add("lt", tt_lt__lt_build)
    else:
        s.skip("lt", "not sm_90 or no pinned plans")
    if torch.cuda.get_device_capability(dev) == (9, 0):   # _gld_lt_prepare's gate
        s.add("gld", _gld_lt_build)
    else:
        s.skip("gld", "not sm_90")
    wq = weights.get("qkv_gate")   # tt_v14_qkv_prepare_qkvbig's gate
    if (wq is not None and tuple(wq.shape) == (2304, 8192) and wq.dtype == torch.bfloat16 and wq.is_cuda
            and torch.cuda.get_device_capability(wq.device) == (9, 0) and "H200" in torch.cuda.get_device_name(wq.device)
            and tt_v14_qkv_ENABLED_ROUTES):
        s.add("qbig", lambda: tt_v14_qkv_build_qkv(tt_v14_qkv_EXPERIMENT_CONFIGS, False))
    else:
        s.skip("qbig", "qkv_gate gate (shape / dtype / H200 / routes)")
    wo = weights.get("o")   # prepare_olayer's gate
    if (wo is not None and tuple(wo.shape) == (8192, 1024) and wo.dtype == torch.bfloat16 and wo.is_cuda
            and torch.cuda.get_device_capability(wo.device) == (9, 0)):
        s.add("olayer", lambda: build_olayer(OLAYER_CONFIGS))
    else:
        s.skip("olayer", "o gate (shape / dtype / sm_90)")
    if (wo is not None and wo.is_cuda and wo.dtype == torch.bfloat16 and tuple(wo.shape) == (8192, 1024)
            and torch.cuda.get_device_capability(wo.device) == (9, 0)):   # prepare_v10_tune's gate
        s.add("rl", lambda: tt_v10_tune_build_rl(@@RL_CONFIGS@@))
    else:
        s.skip("rl", "o gate (shape / dtype / sm_90)")
    return s


def _pf_bfp_gate(sched, weights, st):
    """bf16_proj prepare behind its scheduled build: a failed build disables the backend exactly as a failure inside
    _bfp_prepare did."""
    try:
        sched.result("bfp")
    except Exception as ex:  # noqa: BLE001
        st["bfp"] = None
        print("bfp disabled:", repr(ex)[:160], flush=True)
        return
    _bfp_prepare(weights, st)


def _pf_wait(name):
    """Consumer join for a scheduled build that is memoised in a module global (so its builder would otherwise
    compile a second time if called while the scheduled call is still running). Raises the build's own error."""
    s = _PF_ACTIVE
    if s is not None:
        s.result(name)


def _pf_emit_receipt(st, sched):
    """The scheduler's own receipt (task states and times, peak concurrency, consumer waits, live threads at close)
    next to the prepare receipt: stored in st and printed as one JSON line."""
    import json
    rc = sched.receipt()
    rc["items"] = @@PF_ITEMS@@
    st["prep_receipt"]["prepare_fast"] = rc
    print("[prep2] pf_receipt " + json.dumps(rc, default=str), flush=True)


def _pf_abort_active():
    """prepare()'s finally: no worker may outlive prepare, on error paths too."""
    s = _PF_ACTIVE
    if s is not None:
        s.close()
# <<< prepare_fast pf1 END
