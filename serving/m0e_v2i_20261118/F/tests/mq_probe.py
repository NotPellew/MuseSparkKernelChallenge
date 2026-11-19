"""Exercise the production receiver with its real Gloo and MessageQueue paths.

No model, CUDA context, communicator constructor, server or GPU is created.
GroupCoordinator.__new__ supplies only the CPU communication fields consumed by
its unmodified production broadcast_object method. All production modules are
imported normally from --tree, which overlays its four changed files on the
pristine --base. The complete pristine receiver module supplies the A arm,
using the exact pristine broadcast_pyobj function compiled with real common
module globals. The upstream CPU CI helper stubs only sgl_kernel imports;
no queue, collective or receiver behavior is replaced.

--tree must contain the real size-exchange protocol and receiver. --candidate optionally
accepts a full request_receiver.py or a source file defining
_broadcast_reqs_across_ranks(self, recv_reqs, local_reqs=None). A function-only
candidate runs against the production receiver instance and module globals;
its receipt is marked fixture override and cannot promote the --tree bytes.

Timing calls have no route or operation instrumentation. Separate trace calls
record nested operation spans; their durations must not be used as clean A/B
timing. Every timed poll is followed by a synchronous CPU Gloo MIN heartbeat.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import pickle
import random
import statistics
import sys
import time
import traceback
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS


RECEIVER = "python/sglang/srt/managers/scheduler_components/request_receiver.py"
COMMON = "python/sglang/srt/utils/common.py"
PARALLEL = "python/sglang/srt/distributed/parallel_state.py"
MQ = "python/sglang/srt/distributed/device_communicators/shm_broadcast.py"
RUNTIME = None


def digest(data):
    return {"md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest()}


def load_runtime(args):
    global RUNTIME
    sys.path.insert(0, str(args.tree / "python"))
    import torch
    import torch.distributed as dist

    # Match upstream CPU CI for unavailable accelerator-only extension imports.
    from sglang.test.test_utils import maybe_stub_sgl_kernel
    maybe_stub_sgl_kernel()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    candidate = importlib.import_module("sglang.srt.managers.scheduler_components.request_receiver")
    common = importlib.import_module("sglang.srt.utils.common")
    parallel = importlib.import_module("sglang.srt.distributed.parallel_state")
    mq_module = importlib.import_module("sglang.srt.distributed.device_communicators.shm_broadcast")
    for module, relative in ((candidate, RECEIVER), (common, COMMON), (parallel, PARALLEL), (mq_module, MQ)):
        if Path(module.__file__).resolve() != (args.tree / relative).resolve():
            raise RuntimeError(f"Unexpected source for {relative}")
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized during CPU-only imports")
    original = types.ModuleType("mq_probe_pristine_receiver")
    original.__file__ = str(args.base / RECEIVER)
    sys.modules[original.__name__] = original
    exec(compile((args.base / RECEIVER).read_text(), original.__file__, "exec"), original.__dict__)
    # Keep the A arm on the pristine header protocol. Executing all of common
    # twice would re-register decorators/custom ops, so compile exactly its
    # unmodified function node with the normally imported module dependencies.
    pristine_common = ast.parse((args.base / COMMON).read_text())
    legacy_node = next(node for node in pristine_common.body if isinstance(node, ast.FunctionDef) and node.name == "broadcast_pyobj")
    legacy_globals = dict(common.__dict__)
    exec(compile(ast.Module(body=[legacy_node], type_ignores=[]), str(args.base / COMMON), "exec"), legacy_globals)
    original.broadcast_pyobj = legacy_globals["broadcast_pyobj"]
    candidate_source = (args.tree / RECEIVER).read_text()
    if args.candidate:
        candidate_source = args.candidate.read_text()
        override = types.ModuleType("mq_probe_candidate_override")
        override.__dict__.update(candidate.__dict__)
        override.__name__ = "mq_probe_candidate_override"
        override.__file__ = "<supplied-candidate>"
        sys.modules[override.__name__] = override
        exec(compile(candidate_source, override.__file__, "exec"), override.__dict__)
        candidate = override
    # A fragment defines the unbound function directly; a full module owns a new class.
    if "_broadcast_reqs_across_ranks" in candidate.__dict__:
        candidate_fn = candidate._broadcast_reqs_across_ranks
        candidate_cls = original.SchedulerRequestReceiver
    else:
        candidate_cls = candidate.SchedulerRequestReceiver
        candidate_fn = candidate_cls._broadcast_reqs_across_ranks
    RUNTIME = NS(torch=torch, dist=dist, original=original, common=common, parallel=parallel,
                 mq_module=mq_module, candidate=candidate, candidate_fn=candidate_fn,
                 candidate_cls=candidate_cls)
    return {"pristine_sources": {name: digest((args.base / name).read_bytes()) for name in (RECEIVER, COMMON, PARALLEL, MQ)},
            "production_tree_sources": {name: digest((args.tree / name).read_bytes()) for name in (RECEIVER, COMMON, PARALLEL, MQ)},
            "candidate": digest(candidate_source.encode()),
            "candidate_kind": "fixture-override" if args.candidate else "production-four-file-tree",
            "baseline_pyobj": "exact pristine function AST with real common globals; original receiver globals bind this function",
            "torch": torch.__version__}


def make_receiver(cls):
    return cls(recv_from_tokenizer=None, recv_from_rpc=None, recv_skipper=None,
               input_blocker=None, mm_receiver=None, server_args=NS(nnodes=1),
               model_config=None, max_recv_per_poll=-1, stream_output=lambda *a: None,
               get_last_batch=lambda: None)


def payload(kind, seq, chunk_bytes):
    abort = RUNTIME.original.AbortReq
    if kind == "empty":
        return []
    if kind == "one":
        return [abort(rid=f"mq-{seq}-0", abort_message="q" * 512)]
    if kind == "batch":
        return [abort(rid=f"mq-{seq}-{i}", abort_message="r" * 1024) for i in range(8)]
    if kind == "overflow":
        return [{"seq": seq, "blob": b"\xa7" * (chunk_bytes + 257), "tail": (seq, "end")}]
    if kind == "mixed":
        return [abort(rid=f"mq-{seq}"), {"seq": seq, "bytes": bytes(range(256)), "nested": [seq, None, []]}]
    if kind == "tensor":
        torch = RUNTIME.torch
        # NaN payloads, signed zero, infinities and subnormals require bit
        # comparison; numeric equality would either miss sign or reject NaN.
        f32 = torch.tensor([0x00000000, 0x80000000, 0x00000001, 0x3F800000,
                            0x7F800000, 0xFF800000, 0x7FC12345], dtype=torch.int64).to(torch.int32).view(torch.float32)
        bf16 = torch.tensor([0x0000, 0x8000, 0x0001, 0x3F80, 0x7FC1], dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        return [{"seq": seq, "opaque": bytes(range(256)) * 16 + b"\x00\xff",
                 "f32": f32, "bf16": bf16, "ids": torch.arange(257, dtype=torch.int64).reshape(1, 257)}]
    raise ValueError(kind)


def payload_equal(actual, expected):
    """Validate a deserialized object against all original CPU tensor bits."""
    torch = RUNTIME.torch
    if isinstance(expected, torch.Tensor):
        return (isinstance(actual, torch.Tensor) and actual.dtype == expected.dtype
                and actual.shape == expected.shape and actual.device == expected.device
                and torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(payload_equal(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, (list, tuple)):
        return (type(actual) is type(expected) and len(actual) == len(expected)
                and all(payload_equal(a, b) for a, b in zip(actual, expected)))
    return actual == expected


def install_context(group, size, elastic=False):
    context = NS(attn_dp_enabled=False, tp_size=size, tp_group=group, nnodes=1,
                 attn_tp_rank=group.rank_in_group, attn_cp_rank=0, pp_rank=0,
                 attn_cp_size=1, attn_tp_size=size, attn_dp_rank=0)
    RUNTIME.original.get_parallel = lambda: context
    RUNTIME.candidate.get_parallel = lambda: context
    execution = NS(moe=NS(elastic_ep_backend="fixture" if elastic else None))
    RUNTIME.original.get_exec = lambda: execution
    RUNTIME.candidate.get_exec = lambda: execution
    return context


def call_receiver(arm, receivers, data, local=None):
    if arm == "D":
        return RUNTIME.candidate_fn(receivers["D"], data, local)
    return RUNTIME.original.SchedulerRequestReceiver._broadcast_reqs_across_ranks(receivers["A"], data, local)


@contextlib.contextmanager
def route_counts(group):
    counts = {"pyobj": 0, "size_exchange": 0, "callback_selected": 0,
              "gloo_broadcast": 0, "gloo_header": 0, "gloo_payload": 0,
              "payload_bytes": 0, "size_sent": None, "size_received": None}
    dist = RUNTIME.dist
    broadcast = dist.broadcast

    def counted_broadcast(tensor, *args, **kwargs):
        counts["gloo_broadcast"] += 1
        if tensor.dtype == RUNTIME.torch.long and tensor.numel() == 1:
            counts["gloo_header"] += 1
        else:
            counts["gloo_payload"] += 1
            counts["payload_bytes"] += tensor.numel()
        return broadcast(tensor, *args, **kwargs)

    def counted_pyobj(function):
        def call(*args, **kwargs):
            counts["pyobj"] += 1
            counts["callback_selected"] += int(kwargs.get("size_exchange") is not None)
            return function(*args, **kwargs)
        return call

    queue = group.mq_broadcaster
    def counted_size(size, timeout):
        counts["size_exchange"] += 1
        counts["size_sent"] = size
        result = RUNTIME.mq_module.MessageQueue.broadcast_size(queue, size, timeout)
        counts["size_received"] = result
        return result

    saved = [(mod, mod.broadcast_pyobj) for mod in (RUNTIME.original, RUNTIME.candidate)]
    for module, previous in saved:
        module.broadcast_pyobj = counted_pyobj(previous)
    if queue is not None:
        queue.broadcast_size = counted_size
    dist.broadcast = counted_broadcast
    try:
        yield counts
    finally:
        if queue is not None:
            del queue.broadcast_size
        dist.broadcast = broadcast
        for module, previous in saved:
            module.broadcast_pyobj = previous


def correctness(rank, size, group, receivers, args):
    dist = RUNTIME.dist
    mq = group.mq_broadcaster
    failures = []
    cases = []
    local_abort = RUNTIME.original.AbortReq
    sequence = 0
    ordered_stores = mq._ordered_stores
    # The remote/elastic/alternative-backend controls change configuration
    # fields on every rank. They exercise production guards, not real remote
    # sockets, elastic EP, or a different process-group implementation.
    interleaved_objects = 0
    for policy in ("local_mq", "mq_disabled", "remote_handle_fixture", "elastic_fixture", "alternative_backend_fixture", "ordered_stores_fixture"):
        group.mq_broadcaster = None if policy == "mq_disabled" else mq
        mq.handle.remote_subscribe_port = 1 if policy == "remote_handle_fixture" else None
        mq._ordered_stores = False if policy == "ordered_stores_fixture" else ordered_stores
        group.gloo_timeout = None if policy == "alternative_backend_fixture" else args.timeout
        install_context(group, size, policy == "elastic_fixture")
        for arm in ("A", "D"):
            for kind in ("empty", "one", "mixed", "batch", "overflow", "tensor"):
                for with_local in (False, True):
                    sequence += 1
                    # Stock object traffic occupies the SAME ring as sizes.
                    # Oversized objects take production MQ's socket fallback.
                    previous_queue = group.mq_broadcaster
                    group.mq_broadcaster = mq
                    object_kind = kind if kind in ("overflow", "tensor") else "mixed"
                    stock = payload(object_kind, sequence + 300000, args.chunk_bytes)
                    stock_result = group.broadcast_object(stock if rank == 0 else None)
                    if not payload_equal(stock_result, stock) or (rank == 0 and stock_result is not stock):
                        failures.append(dict(stock_object_sequence=sequence))
                    interleaved_objects += 1
                    group.mq_broadcaster = previous_queue
                    expected = payload(kind, sequence, args.chunk_bytes)
                    source = expected if rank == 0 else None
                    source_before = pickle.dumps(source, protocol=pickle.HIGHEST_PROTOCOL)
                    # Deliberately different local aborts on the other ranks:
                    # only source-rank aborts may enter the work channel.
                    local = [local_abort(rid=f"local-{sequence}-{rank}")] if with_local else []
                    reference = [*expected, local_abort(rid=f"local-{sequence}-0")] if with_local else expected
                    with route_counts(group) as counts:
                        result = call_receiver(arm, receivers, source, local)
                    size_expected = arm == "D" and policy == "local_mq"
                    nonempty = bool(reference)
                    expected_routes = dict(pyobj=1, size_exchange=int(size_expected), callback_selected=int(size_expected),
                                           gloo_broadcast=int(not size_expected) + int(nonempty),
                                           gloo_header=int(not size_expected), gloo_payload=int(nonempty))
                    route_ok = all(counts[key] == value for key, value in expected_routes.items())
                    if size_expected:
                        route_ok = route_ok and counts["size_received"] == counts["payload_bytes"]
                        route_ok = route_ok and counts["size_sent"] == (counts["payload_bytes"] if rank == 0 else 0)
                    bits_equal = payload_equal(result, reference)
                    ok = bits_equal and route_ok
                    root_identity = rank != 0 or all(a is b for a, b in zip(result, [*source, *local]))
                    root_input_unchanged = rank != 0 or pickle.dumps(source, protocol=pickle.HIGHEST_PROTOCOL) == source_before
                    overflow = len(pickle.dumps(reference, protocol=pickle.HIGHEST_PROTOCOL)) >= args.chunk_bytes
                    ok = ok and root_identity and root_input_unchanged
                    record = dict(policy=policy, branch="production-local" if policy == "local_mq" else "production-fallback-with-fixture-config",
                                  arm=arm, payload=kind, local=with_local,
                                  sequence=sequence, passed=ok, route=counts,
                                  supports_size_exchange=group.mq_broadcaster is not None and mq.supports_size_exchange,
                                  serialized_bytes=len(pickle.dumps(reference, protocol=pickle.HIGHEST_PROTOCOL)),
                                  receiver_payload_exceeds_ring=overflow,
                                  expected_route=expected_routes,
                                  receiver_nonempty_transport="reliable-gloo-payload" if nonempty else "none",
                                  tensor_and_bytes_bit_equal=bits_equal if kind == "tensor" else None,
                                  root_object_identity=root_identity if rank == 0 else None,
                                  root_input_unchanged=root_input_unchanged if rank == 0 else None)
                    cases.append(record)
                    if not ok:
                        failures.append(record)
                    dist.barrier()
    group.mq_broadcaster = mq
    mq.handle.remote_subscribe_port = None
    mq._ordered_stores = ordered_stores
    group.gloo_timeout = args.timeout
    install_context(group, size)

    # More than three complete wraps, without a heartbeat in between. A slow
    # final reader exposes writer run-ahead; the separate timeout controls
    # force complete ring exhaustion. Check stock-message sequence order too.
    burst_count = 3 * args.chunks + 5
    delayed = []
    for arm in ("A", "D"):
        dist.barrier()
        start = time.perf_counter_ns()
        if rank == size - 1:
            time.sleep(args.delay_reader_ms / 1000)
        outputs = []
        poll_times = []
        with route_counts(group) as counts:
            for index in range(burst_count):
                # Empty polls can run ahead and wrap without a Gloo collective.
                # Interleave them with the stock object channel every 3 calls.
                expected = []
                before = time.perf_counter_ns()
                outputs.append(call_receiver(arm, receivers, expected if rank == 0 else None))
                poll_times.append(time.perf_counter_ns() - before)
                if index % 3 == 0:
                    stock = payload("mixed", 100000 + index, args.chunk_bytes)
                    if not payload_equal(group.broadcast_object(stock if rank == 0 else None), stock):
                        failures.append(dict(delayed_stock_object=index))
        stop = time.perf_counter_ns()
        ok = all(output == [] for output in outputs)
        ok = ok and counts["pyobj"] == burst_count
        ok = ok and counts["size_exchange"] == (burst_count if arm == "D" else 0)
        ok = ok and counts["gloo_broadcast"] == (0 if arm == "D" else burst_count)
        delayed.append(dict(arm=arm, passed=ok, messages=burst_count, delayed_rank=size - 1,
                            requested_delay_ms=args.delay_reader_ms, elapsed_ns=stop - start,
                            poll_ns=poll_times, route=counts, final_ring_index=mq.current_idx))
        if not ok:
            failures.append(dict(delayed_burst=arm))
        dist.barrier()
    gathered = [None] * size
    dist.all_gather_object(gathered, failures)
    if any(gathered):
        raise AssertionError(f"Receiver correctness or route control failed: {gathered}")
    return {"cases": cases, "interleaved_stock_objects": interleaved_objects, "delayed_ring_wrap": delayed}


def size_wire_controls(rank, group, args):
    """The production 8-byte ring method must preserve the entire uint64."""
    records = []
    for value in (0, 1, (1 << 32) + 17, (1 << 64) - 1):
        actual = group.mq_broadcaster.broadcast_size(value if rank == 0 else 0, args.timeout)
        passed = actual == value
        records.append(dict(branch="production-mq-size-method-direct", sent_by_root=value,
                            received=actual, passed=passed))
        if not passed:
            raise AssertionError("Production size exchange truncated its 8-byte value")
        stock = payload("mixed", value % 100000, args.chunk_bytes)
        if not payload_equal(group.broadcast_object(stock if rank == 0 else None), stock):
            raise AssertionError("Direct size probe disturbed stock object traffic")
    RUNTIME.dist.barrier()
    return records


def timeout_controls(rank, size, group, receivers, args):
    """Exercise the production receiver and size queue with a peer withheld."""
    dist = RUNTIME.dist
    timeout = .02
    group.gloo_timeout = timeout
    records = []
    dist.barrier()
    # Root publishes nothing; readers must fail rather than spin forever.
    start = time.perf_counter_ns()
    raised = False
    if rank != 0:
        try:
            call_receiver("D", receivers, None)
        except TimeoutError:
            raised = True
    records.append(dict(control="stalled-writer", branch="production-receiver-and-mq-with-withheld-peer",
                        rank=rank, subject=rank != 0, timeout_seconds=timeout,
                        raised_timeout=raised, elapsed_ns=time.perf_counter_ns() - start))
    dist.barrier()
    if call_receiver("D", receivers, [] if rank == 0 else None) != []:
        raise AssertionError("Reader timeout changed its ring position")
    dist.barrier()
    # Readers withhold acknowledgments. Root fills the real finite ring and
    # the next publication must time out, then all readers drain those slots.
    raised = False
    start = time.perf_counter_ns()
    if rank == 0:
        for _ in range(args.chunks):
            if call_receiver("D", receivers, []) != []:
                raise AssertionError("Size-slot fill changed the empty request result")
        try:
            call_receiver("D", receivers, [])
        except TimeoutError:
            raised = True
    records.append(dict(control="stalled-reader", branch="production-receiver-and-mq-with-withheld-peer",
                        rank=rank, subject=rank == 0, timeout_seconds=timeout,
                        raised_timeout=raised, elapsed_ns=time.perf_counter_ns() - start))
    dist.barrier()
    if rank != 0:
        for _ in range(args.chunks):
            if call_receiver("D", receivers, None) != []:
                raise AssertionError("Draining timed-out writer changed size-slot order")
    dist.barrier()
    group.gloo_timeout = args.timeout
    if call_receiver("D", receivers, [] if rank == 0 else None) != []:
        raise AssertionError("Writer timeout changed its ring position")
    statuses = [None] * size
    dist.all_gather_object(statuses, all(r["raised_timeout"] for r in records if r["subject"]))
    if not all(statuses):
        raise AssertionError("Planted stalled-peer timeout was not caught")
    return records


def delay_ns(profile, rank, size):
    if profile == "aligned":
        return 0
    if profile == "late_reader":
        return 250000 if rank == size - 1 else 0
    if profile == "staggered":
        return rank * 50000
    raise ValueError(profile)


def run_arm(rank, size, group, receivers, arm, kind, skew, args, iterations):
    dist, torch = RUNTIME.dist, RUNTIME.torch
    heartbeat = torch.empty(4, dtype=torch.int64)
    local_counts = torch.tensor([rank + 1, size - rank, 113, -113], dtype=torch.int64)
    requested_delay = delay_ns(skew, rank, size)
    data = payload(kind, 200000, args.chunk_bytes) if rank == 0 else None
    samples = []
    dist.barrier()
    cpu_start = time.process_time_ns()
    for iteration in range(iterations):
        start = time.perf_counter_ns()
        if requested_delay:
            time.sleep(requested_delay / 1e9)
        arrival = time.perf_counter_ns()
        result = call_receiver(arm, receivers, data)
        poll_end = time.perf_counter_ns()
        heartbeat.copy_(local_counts)
        heartbeat_start = time.perf_counter_ns()
        dist.all_reduce(heartbeat, op=dist.ReduceOp.MIN, group=group.cpu_group)
        heartbeat_end = time.perf_counter_ns()
        samples.append([start, arrival, poll_end, heartbeat_start, heartbeat_end])
    cpu_end = time.process_time_ns()
    # Equality and reads are deliberately outside the clean timing interval.
    if not payload_equal(result, payload(kind, 200000, args.chunk_bytes)) or heartbeat.tolist() != [1, 1, 113, -113]:
        raise AssertionError("Timed receiver or subsequent MIN changed the result")
    return dict(samples_ns=samples, process_time_ns=cpu_end - cpu_start)


@contextlib.contextmanager
def trace_operations(group, events):
    """Trace actual calls separately from performance samples; nested spans overlap."""
    dist = RUNTIME.dist
    mq = group.mq_broadcaster
    original_broadcast = dist.broadcast

    def broadcast(tensor, *args, **kwargs):
        start = time.perf_counter_ns()
        try:
            return original_broadcast(tensor, *args, **kwargs)
        finally:
            events.append(dict(op="gloo_size_broadcast" if tensor.dtype == RUNTIME.torch.long and tensor.numel() == 1 else "gloo_payload_broadcast",
                               start_ns=start, end_ns=time.perf_counter_ns(),
                               reason="synchronous collective; peer-arrival and transport time are inseparable"))

    saved = {name: getattr(mq, name) for name in ("enqueue", "dequeue", "broadcast_size", "acquire_read", "acquire_write")}

    def envelope(name):
        def traced(*a, **kw):
            start = time.perf_counter_ns()
            try:
                return saved[name](*a, **kw)
            finally:
                events.append(dict(op=f"mq_{name}", start_ns=start, end_ns=time.perf_counter_ns(),
                                   reason="eight-byte size in shared-memory ring; nested spans identify waits" if name == "broadcast_size"
                                   else "pickle and ring/socket transport; nested ring spans identify waits"))
        return traced

    def ring(name):
        @contextlib.contextmanager
        def traced(*args, **kwargs):
            start = time.perf_counter_ns()
            with saved[name](*args, **kwargs) as view:
                acquired = time.perf_counter_ns()
                events.append(dict(op=f"mq_{name}_wait", start_ns=start, end_ns=acquired,
                                   reason="wait for every reader of prior slot" if name == "acquire_write" else "wait for writer publication"))
                try:
                    yield view
                finally:
                    events.append(dict(op=f"mq_{name}_held", start_ns=acquired, end_ns=time.perf_counter_ns(),
                                       reason="read/write size or copy/deserialize object; metadata publication follows context exit"))
        return traced

    dist.broadcast = broadcast
    mq.enqueue, mq.dequeue = envelope("enqueue"), envelope("dequeue")
    mq.broadcast_size = envelope("broadcast_size")
    mq.acquire_read, mq.acquire_write = ring("acquire_read"), ring("acquire_write")
    try:
        yield
    finally:
        dist.broadcast = original_broadcast
        for name in saved:
            delattr(mq, name)


def trace(rank, size, group, receivers, args):
    events = []
    for arm in ("A", "D"):
        for kind in ("empty", "batch", "overflow"):
            for skew in ("aligned", "late_reader"):
                first = len(events)
                with trace_operations(group, events):
                    measurement = run_arm(rank, size, group, receivers, arm, kind, skew, args, 2)
                for event in events[first:]:
                    event.update(arm=arm, payload=kind, skew=skew, rank=rank)
                    event["iteration"] = next((i for i, sample in enumerate(measurement["samples_ns"])
                                                if sample[0] <= event["start_ns"] <= sample[4]), -1)
                for iteration, (start, arrival, poll_end, hb_start, end) in enumerate(measurement["samples_ns"]):
                    for op, begin, stop, reason in (
                        ("arrival_wait", start, arrival, "injected scheduler arrival skew"),
                        ("request_poll", arrival, poll_end, "receiver including transport"),
                        ("heartbeat_prepare", poll_end, hb_start, "fill CPU heartbeat tensor"),
                        ("gloo_MIN_heartbeat", hb_start, end, "synchronous MIN after polling; includes peer wait"),
                    ):
                        events.append(dict(arm=arm, payload=kind, skew=skew, rank=rank, iteration=iteration,
                                           op=op, start_ns=begin, end_ns=stop, reason=reason))
    # A distinct production object-channel trace proves the overflow socket
    # remains exercised; this is not timed as receiver polling performance.
    for kind in ("mixed", "overflow"):
        RUNTIME.dist.barrier()
        first = len(events)
        stock = payload(kind, 400000, args.chunk_bytes)
        with trace_operations(group, events):
            result = group.broadcast_object(stock if rank == 0 else None)
        if not payload_equal(result, stock):
            raise AssertionError("Traced stock MQ object channel changed its payload")
        for event in events[first:]:
            event.update(arm="stock-object", payload=kind, skew="aligned", rank=rank, iteration=0)
    return events


def subgroup_control(rank, size, group, receivers, args):
    """Exercise a subgroup whose source has a nonzero global rank."""
    if size < 4:
        return []
    dist = RUNTIME.dist
    ranks = list(range(1, size, 2))
    sub = dist.new_group(ranks=ranks, backend="gloo", timeout=timedelta(seconds=args.timeout))
    covered = []
    if rank in ranks:
        subgroup = RUNTIME.parallel.GroupCoordinator.__new__(RUNTIME.parallel.GroupCoordinator)
        subgroup.cpu_group, subgroup.rank, subgroup.ranks = sub, rank, ranks
        subgroup.world_size, subgroup.rank_in_group = len(ranks), ranks.index(rank)
        subgroup.gloo_timeout = args.timeout
        mq = RUNTIME.mq_module.MessageQueue.create_from_process_group(sub, 4096, 3)
        subgroup.mq_broadcaster = mq
        install_context(subgroup, len(ranks))
        for i, kind in enumerate(("empty", "one", "tensor", "overflow")):
            data = payload(kind, i, 4096)
            a = call_receiver("A", receivers, data if rank == ranks[0] else None)
            b = call_receiver("D", receivers, data if rank == ranks[0] else None)
            assert payload_equal(a, data) and payload_equal(b, data)
            covered.append(dict(source=ranks[0], members=ranks, kind=kind))
        dist.barrier(group=sub)
        mq.local_socket.close(linger=0)
        mq.buffer.shared_memory.close()
        if rank == ranks[0]:
            mq.buffer.shared_memory.unlink()
            mq.buffer.is_creator = False
        dist.destroy_process_group(sub)
    dist.barrier()
    install_context(group, size)
    return covered


def worker(rank, size, args):
    dist = RUNTIME.dist
    try:
        # Fresh Gloo construction after fork; no communicator exists in parent.
        dist.init_process_group("gloo", init_method=(args.work / f"gloo-{size}").as_uri(),
                                rank=rank, world_size=size, timeout=timedelta(seconds=args.timeout))
        group = RUNTIME.parallel.GroupCoordinator(
            group_ranks=[list(range(size))], local_rank=rank, torch_distributed_backend="gloo",
            use_pynccl=False, use_mscclpp=False, use_custom_allreduce=False,
            use_torch_symm_mem_all_reduce=False, use_hpu_communicator=False, use_xpu_communicator=False,
            use_message_queue_broadcaster=True, group_name="poll_probe", gloo_timeout=timedelta(seconds=args.timeout))
        mq = group.mq_broadcaster
        assert mq.buffer.max_chunk_bytes == args.chunk_bytes and mq.buffer.max_chunks == args.chunks
        assert group.gloo_timeout == args.timeout and group.ranks == list(range(size))
        local_readers = mq.handle.local_reader_ranks
        if local_readers != list(range(1, size)):
            raise AssertionError("MQ same-node detection did not select every non-source rank")
        install_context(group, size)
        receivers = {"A": make_receiver(RUNTIME.original.SchedulerRequestReceiver),
                     "D": make_receiver(RUNTIME.candidate_cls)}
        controls = correctness(rank, size, group, receivers, args)
        controls["subgroup"] = subgroup_control(rank, size, group, receivers, args)
        controls["size_wire_controls"] = size_wire_controls(rank, group, args)
        controls["timeout_controls"] = timeout_controls(rank, size, group, receivers, args)
        rows = []
        for kind in ("empty", "one", "batch"):
            for skew in ("aligned", "late_reader", "staggered"):
                for arm in ("A", "C", "D"):
                    run_arm(rank, size, group, receivers, arm, kind, skew, args, args.warmup)
                for sweep in range(args.sweeps):
                    # Six positions: each arm appears twice at complementary
                    # positions; rotate all three orders over successive sweeps.
                    forward = ("A", "C", "D")
                    offset = sweep % 3
                    forward = forward[offset:] + forward[:offset]
                    order = forward + tuple(reversed(forward))
                    for position, arm in enumerate(order):
                        measurement = run_arm(rank, size, group, receivers, arm, kind, skew, args, args.iterations)
                        rows.append(dict(payload=kind, skew=skew, sweep=sweep, position=position,
                                         arm=arm, **measurement))
        traced = trace(rank, size, group, receivers, args)
        result = dict(rank=rank, world_size=size, correctness=controls, rows=rows,
                      trace=traced, mq=dict(chunk_bytes=args.chunk_bytes, chunks=args.chunks,
                                           local_readers=local_readers, ordered_stores=mq._ordered_stores,
                                           supports_size_exchange=mq.supports_size_exchange),
                      cuda_initialized=RUNTIME.torch.cuda.is_initialized())
        if result["cuda_initialized"]:
            raise AssertionError("Unexpected CUDA initialization")
        (args.out / f"world-{size}-rank-{rank}.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        dist.barrier()
        # Close actual socket and shared-memory handles after all readers finish.
        mq.local_socket.close(linger=0)
        if mq.remote_socket is not None:
            mq.remote_socket.close(linger=0)
        mq.buffer.shared_memory.close()
        if rank == 0:
            mq.buffer.shared_memory.unlink()
            mq.buffer.is_creator = False  # Explicit teardown already unlinked it.
        dist.destroy_process_group()
    except BaseException:
        # No request content or environment dump enters diagnostics.
        (args.out / f"world-{size}-rank-{rank}-error.txt").write_text(traceback.format_exc())
        raise


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def paired_interval(ratios):
    # Whole sweeps are the resampling unit; iterations are not independent.
    rng = random.Random(181126)
    draws = [statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(1000)]
    return [percentile(draws, .025), percentile(draws, .975)]


def lane_svg(events, size):
    # An operation lane diagram from trace spans, not a claim about Gloo internals.
    chosen = [e for e in events if e["arm"] == "D" and e["payload"] == "batch" and e["skew"] == "late_reader"]
    origins = [e["start_ns"] for e in chosen if e["op"] == "arrival_wait"]
    begin, finish = min(origins), max(e["end_ns"] for e in chosen)
    scale = 1000 / max(finish - begin, 1)
    colors = {"arrival_wait": "#aeb7c2", "request_poll": "#4e91d2", "gloo_MIN_heartbeat": "#d48935",
              "mq_acquire_read_wait": "#ad67b3", "mq_acquire_write_wait": "#b35b62"}
    width, height = 1240, 75 + size * 72
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#555"/></marker></defs>',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="12" y="22" font-size="14">MEASURED CPU trace; D batch / late reader / {size} ranks (instrumented)</text>',
             f'<text x="150" y="43" font-size="11">0 us; full width = {(finish - begin) / 1000:.1f} us. Blue poll, orange MIN, gray arrival; lower lane ring waits.</text>']
    for rank in range(size):
        y = 66 + rank * 72
        parts.append(f'<text x="12" y="{y + 12}" font-size="12">rank {rank}</text>')
        for event in chosen:
            if event["rank"] != rank or event["op"] not in colors:
                continue
            lower = event["op"].startswith("mq_acquire")
            x = 150 + (event["start_ns"] - begin) * scale
            w = max((event["end_ns"] - event["start_ns"]) * scale, .4)
            yy = y + (27 if lower else 0)
            title = f'{event["op"]}: {(event["end_ns"] - event["start_ns"]) / 1000:.2f} us; {event["reason"]}'
            parts.append(f'<rect x="{x:.3f}" y="{yy}" width="{w:.3f}" height="20" fill="{colors[event["op"]]}"><title>{title}</title></rect>')
    for iteration in (0, 1):
        writes = [e for e in chosen if e["rank"] == 0 and e["iteration"] == iteration and e["op"] == "mq_acquire_write_held"]
        if not writes:
            continue
        for read in chosen:
            if read["op"] != "mq_acquire_read_held" or read["iteration"] != iteration:
                continue
            x1 = 150 + (writes[0]["end_ns"] - begin) * scale
            x2 = 150 + (read["start_ns"] - begin) * scale
            y1, y2 = 66 + 47, 66 + read["rank"] * 72 + 27
            parts.append(f'<path d="M{x1:.3f},{y1} L{x2:.3f},{y2}" stroke="#555" stroke-width=".6" fill="none" marker-end="url(#arrow)"><title>Ring slot write to matching read; endpoints bound metadata publication.</title></path>')
    parts.append('</svg>')
    return "\n".join(parts) + "\n"


def summarize(size, args):
    ranks = [json.loads((args.out / f"world-{size}-rank-{rank}.json").read_text()) for rank in range(size)]
    raw = []
    events = [event for rank in ranks for event in rank["trace"]]
    for row_index, row in enumerate(ranks[0]["rows"]):
        for iteration in range(args.iterations):
            samples = [rank["rows"][row_index]["samples_ns"][iteration] for rank in ranks]
            for rank in ranks:
                other = rank["rows"][row_index]
                if any(other[key] != row[key] for key in ("payload", "skew", "sweep", "position", "arm")):
                    raise AssertionError("Rank sample alignment changed")
            raw.append({key: row[key] for key in ("payload", "skew", "sweep", "position", "arm")} |
                       dict(iteration=iteration,
                            max_wall_ns=max(s[4] - s[0] for s in samples),
                            global_envelope_ns=max(s[4] for s in samples) - min(s[0] for s in samples),
                            max_poll_ns=max(s[2] - s[1] for s in samples),
                            max_heartbeat_ns=max(s[4] - s[3] for s in samples),
                            max_injected_wait_ns=max(s[1] - s[0] for s in samples)))
    (args.out / f"world-{size}-samples.json").write_text(json.dumps(raw, separators=(",", ":")) + "\n")
    with (args.out / f"world-{size}-lanes.jsonl").open("w") as output:
        for event in sorted(events, key=lambda e: e["start_ns"]):
            output.write(json.dumps(event, separators=(",", ":")) + "\n")
    (args.out / f"world-{size}-lanes.svg").write_text(lane_svg(events, size))
    cpu = []
    for rank in ranks:
        for kind in ("empty", "one", "batch"):
            for skew in ("aligned", "late_reader", "staggered"):
                for sweep in range(args.sweeps):
                    for arm in ("A", "C", "D"):
                        selected = [r for r in rank["rows"] if r["payload"] == kind and r["skew"] == skew
                                    and r["sweep"] == sweep and r["arm"] == arm]
                        cpu.append(dict(rank=rank["rank"], world_size=size, payload=kind, skew=skew, sweep=sweep, arm=arm,
                                        polls=2 * args.iterations, process_time_ns=sum(r["process_time_ns"] for r in selected)))
    (args.out / f"world-{size}-cpu.json").write_text(json.dumps(cpu, separators=(",", ":")) + "\n")
    summary = []
    for kind in ("empty", "one", "batch"):
        for skew in ("aligned", "late_reader", "staggered"):
            selected = [r for r in raw if r["payload"] == kind and r["skew"] == skew]
            arm_medians = {arm: {metric: statistics.median(r[metric] for r in selected if r["arm"] == arm) / 1000
                                 for metric in ("max_wall_ns", "global_envelope_ns", "max_poll_ns", "max_heartbeat_ns")}
                           for arm in ("A", "C", "D")}
            ratio_ac, ratio_ad = [], []
            cpu_per_poll = {arm: [] for arm in ("A", "C", "D")}
            for sweep in range(args.sweeps):
                medians = {arm: statistics.median(r["max_wall_ns"] for r in selected if r["arm"] == arm and r["sweep"] == sweep)
                           for arm in ("A", "C", "D")}
                ratio_ac.append(medians["A"] / medians["C"])
                ratio_ad.append(medians["A"] / medians["D"])
                for arm in cpu_per_poll:
                    cpu_per_poll[arm].append(sum(r["process_time_ns"] for r in cpu if r["payload"] == kind and r["skew"] == skew
                                                and r["sweep"] == sweep and r["arm"] == arm) / (2 * args.iterations * 1000))
            summary.append(dict(world_size=size, payload=kind, skew=skew, all_rank_max_median_us=arm_medians,
                                summed_rank_process_cpu_per_poll_us={arm: statistics.median(values) for arm, values in cpu_per_poll.items()},
                                paired_sweep_A_over_C=ratio_ac, paired_sweep_A_over_D=ratio_ad,
                                A_over_C_median=statistics.median(ratio_ac), A_over_C_95pct=paired_interval(ratio_ac),
                                A_over_D_median=statistics.median(ratio_ad), A_over_D_95pct=paired_interval(ratio_ad)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/work"))
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--sweeps", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--chunk-bytes", type=int, default=1 << 22)
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--delay-reader-ms", type=float, default=50)
    parser.add_argument("--timeout", type=int, default=240, help="Gloo and per-world deadline, seconds")
    args = parser.parse_args()
    if any(size not in (2, 4, 8) for size in args.world_sizes) or len(set(args.world_sizes)) != len(args.world_sizes):
        parser.error("world sizes must be distinct members of 2,4,8")
    if min(args.sweeps, args.iterations, args.warmup, args.chunks, args.timeout) < 1 or args.chunk_bytes < 4096 or args.delay_reader_ms <= 0:
        parser.error("positive sweeps/iterations/warmup/chunks/timeouts/delay and chunk-bytes >=4096 required")
    if list(args.out.glob("world-*")) or (args.out / "summary.json").exists():
        parser.error("output directory already contains probe evidence")
    args.base = args.base.resolve()
    args.tree = args.tree.resolve()
    args.work = args.work.resolve()
    metadata = load_runtime(args)
    metadata.update(started_utc=datetime.now(timezone.utc).isoformat(),
                    cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=RUNTIME.torch.get_num_threads(),
                    process_start="fork after CPU-only imports; Gloo and MQ created only in children",
                    timing="MEASURED clean per-rank monotonic spans; all-rank max per iteration; synchronous Gloo MIN follows every poll",
                    trace="MEASURED separate instrumented operation spans; nested spans overlap; wait and transport are not separable inside Gloo",
                    qualification="CPU-only, single-node correctness and host timing; no GPU, physical multi-node or serving performance claim",
                    fixture_boundary="Normal full-file D receiver/common/MQ/GroupCoordinator methods; pristine A receiver and exact pristine broadcast_pyobj function with actual module globals; CPU CI sgl_kernel import stub; real static CPU Gloo GroupCoordinator constructor and ring; offset subgroup supplies a group fixture; get_parallel/get_exec context fixtures; remote/elastic/alternative-backend/ordered-store guards use mocked configuration",
                    settings={key: value for key, value in vars(args).items() if key not in ("base", "tree", "candidate", "out", "work")})
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    ctx = mp.get_context("fork")
    summaries = []
    for size in args.world_sizes:
        processes = [ctx.Process(target=worker, args=(rank, size, args)) for rank in range(size)]
        for process in processes:
            process.start()
        deadline = time.monotonic() + args.timeout
        try:
            while any(process.is_alive() for process in processes):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"CPU Gloo world {size} exceeded deadline")
                if any(process.exitcode not in (None, 0) for process in processes):
                    raise RuntimeError(f"CPU Gloo world {size} failed; retained rank error receipt")
                for process in processes:
                    process.join(timeout=.05)
            if any(process.exitcode != 0 for process in processes):
                raise RuntimeError(f"CPU Gloo world {size} failed")
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
        summaries.extend(summarize(size, args))
        print(f"MQ_CPU_WORLD_PASS ranks={size}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(dict(correctness_verdict="PASS", performance_verdict="REPORT_ONLY_NO_THRESHOLD", rows=summaries), indent=2) + "\n")
    print("MQ_CPU_PASS (host-only evidence; no serving/GPU claim)", flush=True)
    for row in summaries:
        print(f"ranks={row['world_size']} payload={row['payload']} skew={row['skew']} "
              f"A/A={row['A_over_C_median']:.4f} A/D={row['A_over_D_median']:.4f} "
              f"CI95={row['A_over_D_95pct']}", flush=True)


if __name__ == "__main__":
    main()
