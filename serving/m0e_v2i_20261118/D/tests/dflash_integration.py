"""Actual DFLASH integration, with an independent prepare oracle and separate traces.

No timing claim is made: profiler execution/gaps are diagnostic only. The bounded
slot inventory replaces server ownership/eviction, not allocation orchestration,
req-to-token assignment, worker selector acceptance, or the Triton sampler.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ARCHIVE_SHA256 = "585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591"
BASE_SHA256 = {
    "python/sglang/srt/speculative/dflash_info_v2.py": "c66fd2a9629c5f0f36ad4eca34f2910dc8e8af509fd8c6b2fa3fd2722f18004f",
    "python/sglang/srt/speculative/dflash_utils.py": "72270b7d4e01012e4b0d04b283db0f57120be37ea0c94c820056ad9a5a9a0d5a",
    "python/sglang/srt/speculative/dflash_worker_v2.py": "87a7f5808ea12bec0fb4abb8ffc0d2082963a79b5de9ab435063e0dfa8ce8431",
    "python/sglang/kernels/ops/speculative/dspark/dspark_accept.py": "d5657fbab56949a9a2788039153ecf510c88efb825fdba9535b84d427a0dda99",
    "python/sglang/kernels/ops/speculative/reject_sampling.py": "62caac17755082e2f89b1c81a743f55c81c31b7ff0485b7533c0267e72e9262c",
    "python/sglang/srt/mem_cache/allocation.py": "1dc7eada25c3f22763b4c0578aefeaf9792b068c6928b8837937b420ded7d5bc",
    "python/sglang/srt/model_executor/runner_utils/pool.py": "6bf16a4fb162f057e8f66d5c57cf0a3108b30717df5af8a15c8b28a09828ba0b",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.out / "source-manifest.json").read_text())
    for rel, both in manifest["files"].items():
        assert sha(args.base / rel) == both["base"] == BASE_SHA256[rel]
        assert sha(args.candidate / rel) == both["candidate"]
    assert sha(Path(__file__)) == manifest["fixture_sha256"]

    import torch
    from sglang.kernels.ops.speculative.dspark import dspark_accept as accept
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache import allocation
    from sglang.srt.model_executor.runner_utils import pool
    from sglang.srt.speculative import dflash_info_v2 as stock_info
    from sglang.srt.speculative import dflash_utils as stock_utils
    from sglang.srt.speculative import dflash_worker_v2 as worker

    torch.set_grad_enabled(False)
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    torch.manual_seed(914318)
    info_rel = "python/sglang/srt/speculative/dflash_info_v2.py"
    utils_rel = "python/sglang/srt/speculative/dflash_utils.py"
    candidate_info = load("integration_candidate_dflash_info", args.candidate / info_rel)
    candidate_utils = load("integration_candidate_dflash_utils", args.candidate / utils_rel)
    modules = {"parent": (stock_info, stock_utils), "candidate": (candidate_info, candidate_utils)}
    for mod, rel in [(stock_info, info_rel), (stock_utils, utils_rel),
                     (worker, "python/sglang/srt/speculative/dflash_worker_v2.py"),
                     (accept, "python/sglang/kernels/ops/speculative/dspark/dspark_accept.py"),
                     (allocation, "python/sglang/srt/mem_cache/allocation.py"),
                     (pool, "python/sglang/srt/model_executor/runner_utils/pool.py")]:
        assert Path(mod.__file__).resolve() == (args.base / rel).resolve(), mod.__file__
    assert worker.accept_sampling is accept.accept_sampling
    assert accept.chain_speculative_sampling_triton.__module__ == "sglang.kernels.ops.speculative.reject_sampling"
    for mod, _ in modules.values():
        mod.get_spec = lambda: NS(speculative_num_draft_tokens=8)

    results = {"qualification": "local RTX integration; no H200 or serving qualification",
               "timing": "none; trace durations are profiled diagnostics",
               "source_manifest": manifest, "device": torch.cuda.get_device_name(),
               "bindings": [], "probability_cells": [], "selector_cells": [],
               "borrow_cells": [], "prepare_cells": [], "queued_prepare": [], "traces": []}

    @contextlib.contextmanager
    def arm(name):
        _, utils = modules[name]
        old = (accept.build_speculative_verify_target_probs, accept._get_or_create_chain_verify_buffers)
        accept.build_speculative_verify_target_probs = utils.build_speculative_verify_target_probs
        accept._get_or_create_chain_verify_buffers = utils._get_or_create_chain_verify_buffers
        identity = (accept._accept_sampling_core.__globals__["build_speculative_verify_target_probs"]
                    is utils.build_speculative_verify_target_probs)
        cache_identity = (accept._accept_sampling_core.__globals__["_get_or_create_chain_verify_buffers"]
                          is utils._get_or_create_chain_verify_buffers)
        results["bindings"].append({"arm": name, "probability_global_identity": bool(identity),
                                    "cache_global_identity": bool(cache_identity),
                                    "worker_accept_identity": bool(worker.accept_sampling is accept.accept_sampling)})
        assert identity and cache_identity and worker.accept_sampling is accept.accept_sampling
        try:
            yield
        finally:
            accept.build_speculative_verify_target_probs, accept._get_or_create_chain_verify_buffers = old

    def sampling(bs, vocab, mode="request", topk=True, topp=False):
        # Deliberately retain non-unit request/vocab strides through both arms.
        width = 1 if mode == "request" else vocab
        backing = torch.linspace(.51, 1.73, bs * 2 * width * 2, device=dev).view(bs * 2, width * 2)
        temperatures = backing[::2, ::2]
        ks_backing = torch.tensor(([1, 7, 11, 5] * (bs + 1))[:bs * 2], device=dev, dtype=torch.int32)
        ks = ks_backing[::2]
        return NS(temperatures=temperatures, top_ks=ks,
                  top_ps=torch.linspace(.72, .98, bs, device=dev), need_top_k_sampling=topk,
                  need_top_p_sampling=topp, is_all_greedy=False)

    def probabilities(utils, logits, info, bs, block, high, uniform, sparse=True):
        return utils.build_speculative_verify_target_probs(next_token_logits=logits, sampling_info=info,
                    draft_token_num=block, bs=bs, max_top_k=high, uniform_top_k_value=uniform,
                    use_sparse_topk=sparse)

    # Incorrect hints are a distinct parity contract: the parent itself trusts them.
    for mode in ("request", "vocab"):
        for topk, topp, sparse in [(True, False, True), (True, True, True),
                                    (False, True, True), (True, False, False)]:
            bs, block, vocab = 3, 5, 133
            logits = torch.randn((bs * block, vocab * 2), device=dev)[:, ::2]
            info = sampling(bs, vocab, mode, topk, topp)
            for hint, high, uniform in [("correct", 11, None), ("missing", None, None),
                                        ("wrong-low", 2, None), ("wrong-uniform", 11, 11),
                                        ("wrong-high", vocab + 9, 4), ("wrong-negative", -4, -4)]:
                outputs = [probabilities(utils, logits, info, bs, block, high, uniform, sparse)
                           for _, utils in modules.values()]
                assert torch.equal(*outputs), (mode, topk, topp, sparse, hint)
                assert torch.isfinite(outputs[1]).all()
                results["probability_cells"].append(dict(temperature=mode, temperature_stride=list(info.temperatures.stride()),
                            logits_stride=list(logits.stride()), topk=topk, topp=topp, sparse=sparse,
                            hint=hint, exact_stock_parity=True))
    print("DFLASH_PROBABILITY_CELLS_PASS", len(results["probability_cells"]), flush=True)

    def selector_inputs(bs, block=8, vocab=257, kind="random"):
        gamma, support = block - 1, 7
        ids_cpu = ((torch.arange(bs * gamma).view(bs, gamma, 1) * 13
                    + torch.arange(support).view(1, 1, support) + 17) % vocab).long()
        candidates_cpu = torch.cat([torch.ones((bs, 1), dtype=torch.long), ids_cpu[:, :, 0]], dim=1)
        ids, candidates = ids_cpu.to(dev), candidates_cpu.to(dev)
        q_rows = torch.softmax(torch.randn((bs, gamma, support), device=dev), -1)
        logits = torch.randn((bs * block, vocab), device=dev)
        info = sampling(bs, vocab)
        high, uniform = 11, None
        expected = None
        if kind != "random":
            q_rows.zero_(); q_rows[..., 0] = 1
            logits.fill_(-60)
            targets = torch.cat([candidates_cpu[:, 1:], torch.full((bs, 1), 251)], dim=1)
            if kind == "reject":
                targets[:, 0] = 252
            logits.scatter_(1, targets.reshape(-1, 1).to(dev), 60)
            info.top_ks.fill_(1)
            high, uniform = 1, 1
            expected = ([gamma if kind == "accept" else 0] * bs,
                        [251 if kind == "accept" else 252] * bs)
        return dict(candidates=candidates, next_token_logits=logits, candidate_ids=ids, q_rows=q_rows,
                    sampling_info=info, draft_input=NS(max_top_k=high, uniform_top_k_value=uniform)), expected

    def selector_call(state, kw):
        return worker.DFlashWorkerV2._selector_sampling_accept(state, **kw)

    def snapshot_sampling(state, utils, out):
        accepted, bonus = out
        # Clone before the following call can overwrite a cached accept-token alias.
        cpu = [accepted.cpu().tolist(), bonus.cpu().tolist()]
        assert accepted.dtype == torch.int32 and bonus.dtype == torch.int64
        assert torch.count_nonzero(state._draft_probs_buf).item() == 0, "reusable q buffer not cleared"
        next_draw = torch.rand((37,), device=dev)
        rng_after = torch.cuda.get_rng_state()
        return cpu, next_draw.cpu(), rng_after, tuple(state._draft_probs_buf.shape)

    for block_verification in (False, True):
        states = {name: NS(_draft_probs_buf=None, _block_verification=block_verification) for name in modules}
        previous = {}
        for step, (bs, kind) in enumerate([(4, "random"), (4, "accept"), (1, "reject"),
                                          (9, "random"), (3, "random"), (3, "random")]):
            kw, oracle = selector_inputs(bs, kind=kind)
            saved_rng = torch.cuda.get_rng_state()
            snapshots = []
            cache_records = []
            for name, (_, utils) in modules.items():
                torch.cuda.set_rng_state(saved_rng)
                with arm(name):
                    out = selector_call(states[name], kw)
                    snap = snapshot_sampling(states[name], utils, out)
                snapshots.append(snap)
                cached = utils._DFLASH_CHAIN_VERIFY_BUFFERS[(dev.index, 8)]
                record = dict(arm=name, cap_bs=cached["cap_bs"], q_capacity=snap[3][0])
                pointers = (states[name]._draft_probs_buf.data_ptr(), cached["accept_token_num"].data_ptr())
                if name in previous and bs <= previous[name][0]:
                    assert pointers == previous[name][1], (name, "buffers replaced without growth")
                    record["no_growth_pointer_reused"] = True
                previous[name] = (max(bs, previous.get(name, (0,))[0]), pointers)
                cache_records.append(record)
            assert snapshots[0][0] == snapshots[1][0], (block_verification, step, "accept/bonus")
            assert torch.equal(snapshots[0][1], snapshots[1][1]), "subsequent RNG draw differs"
            assert torch.equal(snapshots[0][2], snapshots[1][2]), "subsequent RNG state differs"
            assert snapshots[0][3] == snapshots[1][3]
            if oracle is not None:
                assert snapshots[1][0] == list(oracle), (kind, snapshots[1][0], oracle)
            results["selector_cells"].append(dict(step=step, batch=bs, kind=kind, block_verification=block_verification,
                       accepted=snapshots[1][0][0], bonus=snapshots[1][0][1], exact_stock_parity=True,
                       q_buffer_cleared=True, next_rng_exact=True, cache=cache_records))
    print("DFLASH_SELECTOR_CELLS_PASS", len(results["selector_cells"]), flush=True)

    # Use free extents of a real captured graph, as the upstream pool test does.
    # Active allocations from the default CUDA allocator cannot be lent twice.
    pool_id = torch.cuda.graph_pool_handle()
    pool_graph = torch.cuda.CUDAGraph()
    pool_input = torch.zeros(8, device=dev)
    pool_stream = torch.cuda.Stream()
    with torch.cuda.stream(pool_stream), torch.cuda.graph(pool_graph, pool=pool_id, stream=pool_stream):
        transient = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
        pool_output = pool_input + 1
        del transient
    torch.cuda.synchronize()
    runs = pool.find_free_graph_pool_runs(pool_id)
    assert any(size >= 64 << 20 for _, size in runs)
    for borrowing in (False, True):
        with envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(borrowing):
            pool.set_graph_pool_borrow_runs(runs)
            assert pool.graph_pool_borrow_enabled() is borrowing
            for bs in (3, 3, 1, 7, 2):
                kw, _ = selector_inputs(bs)
                saved_rng = torch.cuda.get_rng_state()
                observed = []
                for name, (_, utils) in modules.items():
                    torch.cuda.set_rng_state(saved_rng)
                    out = utils.compute_dflash_sampling_correct_drafts_and_bonus(
                        candidates=kw["candidates"], next_token_logits=kw["next_token_logits"],
                        sampling_info=kw["sampling_info"], max_top_k=11, uniform_top_k_value=None,
                        threshold_single=1.0, threshold_acc=1.0)
                    # Keep originals alive across replay-scope leak detection.
                    with pool.graph_pool_replay_scope():
                        cpu = [t.cpu().tolist() for t in out]
                    observed.append((cpu, torch.rand(29, device=dev).cpu(), torch.cuda.get_rng_state()))
                    del out
                assert observed[0][0] == observed[1][0]
                assert torch.equal(observed[0][1], observed[1][1]) and torch.equal(observed[0][2], observed[1][2])
                state = pool._get_graph_pool_borrow_state()
                if borrowing:
                    assert state.mem_pool is not None and state.stub.cursor_bytes > 0
                results["borrow_cells"].append(dict(batch=bs, borrowing=borrowing, exact_stock_parity=True,
                              replay_scope_no_live_borrow=True, next_rng_exact=True,
                              borrowed_cursor_bytes=state.stub.cursor_bytes if borrowing else 0))
    pool.set_graph_pool_borrow_runs([])
    pool_graph.replay()
    assert torch.equal(pool_output, pool_input + 1)
    del pool_graph, pool_input, pool_output
    print("DFLASH_BORROW_CELLS_PASS", len(results["borrow_cells"]), flush=True)

    # Only ownership/eviction are replaced. Use the real alloc_for_spec_decode,
    # actual last-loc gather and actual Triton req_to_token assignment.
    saved_alloc = allocation.alloc_token_slots
    saved_paged = allocation.ALLOC_EXTEND_FUNCS["cuda"]
    saved_backends = allocation.attention_backends
    allocation.attention_backends = lambda: ("fa4", "fa4")

    def alloc_slots(tree, count):
        tree.calls.append(count)
        slots = tree.slots[tree.offset:tree.offset + count]
        assert slots.numel() == count, "fixture inventory exhausted"
        tree.offset += count
        return slots

    def paged_slots(tree, cur, cur_cpu, nxt, nxt_cpu, last_loc, count, **kw):
        # GPU clones stay queued; no host read/sync in this allocator adapter.
        tree.inputs.append((cur.clone(), nxt.clone(), last_loc.clone(), cur_cpu.tolist(), nxt_cpu.tolist()))
        return alloc_slots(tree, count)

    allocation.alloc_token_slots = alloc_slots
    allocation.ALLOC_EXTEND_FUNCS["cuda"] = paged_slots
    plan_streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    caller_streams = [torch.cuda.Stream(), torch.cuda.Stream()]

    def make_pool():
        initial = torch.arange(8 * 256, dtype=torch.int32).view(8, 256)
        return NS(req_to_token=initial.to(dev)), initial

    def make_batch(n, pg, growth, step=0, shared=None, indices=None):
        token_pool, expected = make_pool() if shared is None else shared
        indices = list(range(n - 1, -1, -1)) if indices is None else indices
        reqs = [NS(kv=NS(kv_committed_len=30 + 3 * i + step,
                           kv_allocated_len=(32 + 3 * i if growth else 192)),
                   decode_batch_idx=7, sampling_params=NS(top_k=[1, 7, 11][i % 3])) for i in range(n)]
        allocator = NS(page_size=pg)
        tree = NS(token_to_kv_pool_allocator=allocator, calls=[], inputs=[], offset=0,
                  slots=torch.arange(1 << 17, dtype=torch.int64, device=dev) + 100000 + 200000 * step)
        batch = NS(device=dev, batch_size=lambda: len(reqs), reqs=reqs,
                   token_to_kv_pool_allocator=allocator, tree_cache=tree, req_to_token_pool=token_pool,
                   req_pool_indices=torch.tensor(indices, dtype=torch.int64, device=dev),
                   hisparse_coordinator=None, evictions=[])
        batch.maybe_evict_swa = lambda: batch.evictions.append(1)
        return batch, expected, indices

    def oracle(batch, expected, indices):
        cur = [r.kv.kv_allocated_len for r in batch.reqs]
        pg = batch.token_to_kv_pool_allocator.page_size
        nxt = [max(c, (r.kv.kv_committed_len + 16 + pg - 1) // pg * pg) for c, r in zip(cur, batch.reqs)]
        committed = [r.kv.kv_committed_len for r in batch.reqs]
        last = [int(expected[row, c - 1]) for row, c in zip(indices, cur)]
        offset = 0
        for row, c, n in zip(indices, cur, nxt):
            count = n - c
            expected[row, c:n] = torch.arange(count, dtype=torch.int32) + 100000 + 200000 * batch.step + offset
            offset += count
        return dict(cur=cur, nxt=nxt, committed=committed, last=last, count=offset,
                    mapping=expected.clone(), clocks=[r.decode_batch_idx + 1 for r in batch.reqs])

    def assert_prepared(info, batch, want, mapping):
        assert batch.seq_lens_cpu.tolist() == want["committed"]
        assert batch.seq_lens_sum == sum(want["committed"])
        assert info.nxt_kv_lens_cpu.tolist() == want["nxt"] and info.nxt_kv_lens_sum == sum(want["nxt"])
        assert [r.kv.kv_allocated_len for r in batch.reqs] == want["nxt"]
        assert [r.decode_batch_idx for r in batch.reqs] == want["clocks"]
        assert info.max_top_k == max(1, max(r.sampling_params.top_k for r in batch.reqs))
        top_ks = [r.sampling_params.top_k for r in batch.reqs]
        assert info.uniform_top_k_value == (top_ks[0] if len(set(top_ks)) == 1 else None)
        assert torch.equal(mapping.cpu(), want["mapping"]), "req_to_token consumer saw wrong allocation"
        assert batch.tree_cache.calls == ([want["count"]] if want["count"] else [])
        for cur, nxt, last, cur_cpu, nxt_cpu in batch.tree_cache.inputs:
            assert cur.cpu().tolist() == cur_cpu == want["cur"]
            assert nxt.cpu().tolist() == nxt_cpu == want["nxt"]
            assert last.cpu().tolist() == want["last"]

    # Settled current-step parity remains separate from queued lifetime stress.
    for planned in (False, True):
        for size in (1, 3, 16, 33):
            for pg in (1, 4, 16):
                for growth in (False, True):
                    snapshots = []
                    for name, (mod, _) in modules.items():
                        mod._get_overlap_plan_stream = lambda _, p=planned: ((plan_streams[0], torch.cuda.stream(plan_streams[0]))
                                                              if p else (None, contextlib.nullcontext()))
                        # Large parity cells need a sufficiently large row pool.
                        initial = torch.arange(max(8, size) * 256, dtype=torch.int32).view(-1, 256)
                        batch, expected, indices = make_batch(size, pg, growth, shared=(NS(req_to_token=initial.to(dev)), initial))
                        batch.step = 0
                        want = oracle(batch, expected, indices)
                        info = mod.DFlashDraftInputV2.create_idle_input(dev)
                        info.prepare_for_decode(batch)
                        mapping = batch.req_to_token_pool.req_to_token.clone()
                        torch.cuda.synchronize()
                        assert_prepared(info, batch, want, mapping)
                        snapshots.append((batch.seq_lens_cpu.tolist(), info.nxt_kv_lens_cpu.tolist(), mapping.cpu()))
                    assert snapshots[0][:2] == snapshots[1][:2] and torch.equal(snapshots[0][2], snapshots[1][2])
                    results["prepare_cells"].append(dict(batch=size, page=pg, growth=growth, planned=planned, exact_stock_parity=True))
    print("DFLASH_SETTLED_PREPARE_PASS", len(results["prepare_cells"]), flush=True)

    def queue_prepare(name, pg, stress=True):
        mod, _ = modules[name]
        info = mod.DFlashDraftInputV2.create_idle_input(dev)
        token_pool, expected = make_pool()
        pending, retained, filter_merge = [], [], []
        # Same state, capacity never exceeds five: change streams without relying
        # on reallocations to fence previous work. Final two calls allocate no KV.
        schedule = [(3, True, 0, 0), (3, True, 1, 1), (2, True, None, 0),
                    (5, True, 0, 1), (5, False, 1, 0), (2, False, None, 1)]
        fixtures = []
        # Construct every CPU->GPU tensor before the queue. torch.tensor(...,
        # device='cuda') inside the loop could block the caller stream and mask
        # exactly the pinned-buffer lifetime hazard being tested.
        for step, (size, growth, plan, caller) in enumerate(schedule):
            batch, _, indices = make_batch(size, pg, growth, step, shared=(token_pool, expected))
            batch.step = step
            want = oracle(batch, expected, indices)
            expected = want["mapping"].clone()
            selected = [size - 1, 0] if size > 1 else [0]
            fixtures.append(dict(batch=batch, want=want,
                                 delayed_indices=torch.tensor(indices, dtype=torch.int64, device=dev),
                                 future_indices=torch.arange(size, dtype=torch.int64, device=dev),
                                 selected=selected, selected_gpu=torch.tensor(selected, device=dev),
                                 other_future=torch.tensor([99], device=dev)))
        torch.cuda.synchronize()  # Setup is outside the successive-prepare queue.
        for step, (size, growth, plan, caller) in enumerate(schedule):
            fixture = fixtures[step]
            batch, want = fixture["batch"], fixture["want"]
            stream = caller_streams[caller]
            with torch.cuda.stream(stream):
                # The real scheduler serializes changes to the shared mapping;
                # avoid manufacturing a concurrent reader/writer data race.
                if pending:
                    stream.wait_event(pending[-1]["done"])
                # Rebuild indices on caller, delayed behind real GPU work.
                batch.req_pool_indices.fill_(0)
                if stress:
                    torch.cuda._sleep(2_000_000)
                batch.req_pool_indices.copy_(fixture["delayed_indices"])
                mod._get_overlap_plan_stream = lambda _, p=plan: ((plan_streams[p], torch.cuda.stream(plan_streams[p]))
                                                                if p is not None else (None, contextlib.nullcontext()))
                if stress and plan is not None:
                    with torch.cuda.stream(plan_streams[plan]):
                        torch.cuda._sleep(2_000_000)
                with torch.profiler.record_function(f"DFLASH/{name}/prepare/{step}/page{pg}"):
                    info.prepare_for_decode(batch)
                assert batch.seq_lens_cpu.tolist() == want["committed"]
                assert batch.seq_lens_sum == sum(want["committed"])
                assert info.nxt_kv_lens_cpu.tolist() == want["nxt"]
                assert info.nxt_kv_lens_sum == sum(want["nxt"])
                assert [r.decode_batch_idx for r in batch.reqs] == want["clocks"]
                assert [r.kv.kv_allocated_len for r in batch.reqs] == want["nxt"]
                committed_ref, nxt_ref = batch.seq_lens_cpu, info.nxt_kv_lens_cpu
                retained.append((committed_ref, committed_ref.tolist(), nxt_ref, nxt_ref.tolist()))
                with torch.profiler.record_function(f"DFLASH/{name}/consumer/{step}"):
                    mapping = token_pool.req_to_token.clone()
                done = torch.cuda.Event()
                done.record(stream)
                pending.append(dict(batch=batch, want=want, mapping=mapping, done=done,
                                    committed=committed_ref, nxt=nxt_ref))
                # Exercise real filter/merge using the overlap's future-index path.
                info.future_indices = fixture["future_indices"]
                selected = fixture["selected"]
                info.filter_batch(fixture["selected_gpu"], new_indices_cpu=selected)
                filtered = [want["nxt"][i] for i in selected]
                assert info.nxt_kv_lens_cpu.tolist() == filtered
                other = mod.DFlashDraftInputV2.create_idle_input(dev)
                other.future_indices = fixture["other_future"]
                other.nxt_kv_lens_cpu = torch.tensor([71], dtype=torch.int32)
                other.nxt_kv_lens_sum = 71
                info.merge_batch(other)
                assert info.nxt_kv_lens_cpu.tolist() == filtered + [71]
                assert info.nxt_kv_lens_sum == sum(filtered) + 71
                pending[-1]["future"] = info.future_indices.clone()
                pending[-1]["expected_future"] = selected + [99]
                filter_merge.append(dict(step=step, filtered=filtered, merged=filtered + [71]))
        torch.cuda.synchronize()  # First fixture synchronization since the queue began.
        errors = []
        for step, record in enumerate(pending):
            try:
                assert torch.equal(record["mapping"].cpu(), record["want"]["mapping"])
                assert record["future"].cpu().tolist() == record["expected_future"]
                for cur, nxt, last, cur_cpu, nxt_cpu in record["batch"].tree_cache.inputs:
                    assert cur.cpu().tolist() == cur_cpu == record["want"]["cur"]
                    assert nxt.cpu().tolist() == nxt_cpu == record["want"]["nxt"]
                    assert last.cpu().tolist() == record["want"]["last"]
            except AssertionError:
                errors.append(step)
        mirrors_stable = all(c.tolist() == old_c and n.tolist() == old_n for c, old_c, n, old_n in retained)
        if name == "candidate":
            assert not errors, (name, pg, "queued GPU consumer mismatch", errors)
            assert mirrors_stable, (name, pg, "published CPU mirror mutated")
        return dict(arm=name, page=pg, queued_steps=len(schedule), explicit_fixture_syncs_before_drain=0,
                    gpu_consumer_mismatch_steps=errors, retained_cpu_mirrors_stable=mirrors_stable,
                    filter_merge=filter_merge, schedule=[list(x) for x in schedule],
                    stock_observation_only=(name == "parent"))

    try:
        for pg in (1, 4, 16):
            for name in modules:
                results["queued_prepare"].append(queue_prepare(name, pg))
        print("DFLASH_QUEUED_PREPARE_PASS", len(results["queued_prepare"]), flush=True)

        # Standalone diagnostic capture, after correctness/warmup. Both arms,
        # actual prepare and selector verify; never mixed into clean timing.
        kw, _ = selector_inputs(3)
        trace_rng = torch.cuda.get_rng_state()
        trace_samples = []
        for name in modules:
            torch.cuda.set_rng_state(trace_rng)
            state = NS(_draft_probs_buf=None, _block_verification=False)
            with arm(name):
                selector_call(state, kw)
            torch.cuda.synchronize()
            trace = args.out / f"{name}-prepare-verify.chrometrace.json"
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                queued = queue_prepare(name, 4)
                with arm(name), torch.profiler.record_function(f"DFLASH/{name}/selector_verify"):
                    out = selector_call(state, kw)
                torch.cuda.synchronize()
            assert torch.count_nonzero(state._draft_probs_buf).item() == 0
            prof.export_chrome_trace(str(trace))
            summary = summarize_trace(trace, name)
            summary["queued_correctness"] = queued
            summary["verify_sample"] = [t.cpu().tolist() for t in out]
            trace_samples.append((summary["verify_sample"], torch.cuda.get_rng_state()))
            summary["verify_same_inputs_same_rng"] = True
            (args.out / f"{name}-trace-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            results["traces"].append(summary)
        assert trace_samples[0][0] == trace_samples[1][0], "profiled verify sample differs"
        assert torch.equal(trace_samples[0][1], trace_samples[1][1]), "profiled verify RNG differs"
    finally:
        allocation.alloc_token_slots = saved_alloc
        allocation.ALLOC_EXTEND_FUNCS["cuda"] = saved_paged
        allocation.attention_backends = saved_backends

    for rel, both in manifest["files"].items():
        assert sha(args.base / rel) == both["base"] and sha(args.candidate / rel) == both["candidate"]
    results["verdict"] = "PASS"
    (args.out / "integration-results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print("DFLASH_INTEGRATION_PASS", len(results["probability_cells"]), len(results["selector_cells"]),
          len(results["borrow_cells"]), len(results["prepare_cells"]), len(results["queued_prepare"]), flush=True)


def summarize_trace(path, arm):
    """Best-effort per-stream gaps, explicitly not causal wait measurements."""
    data = json.loads(path.read_text())
    events = data["traceEvents"]
    gpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    assert gpu, (arm, "profiler produced no GPU activities")
    runtime = [e for e in events if e.get("ph") == "X" and e.get("cat") == "cuda_runtime"]
    launches = {str(e.get("args", {}).get("correlation")): e for e in runtime}

    def classify_gap(event, previous_end):
        if event["ts"] <= previous_end:
            return "no idle gap on this stream"
        launch = launches.get(str(event.get("args", {}).get("correlation")))
        if launch is None:
            return "unresolved: runtime correlation absent"
        return ("host enqueue gap (launch began after previous GPU activity)"
                if launch["ts"] >= previous_end
                else "queued dependency/device scheduling; causality unresolved")

    lanes = {}
    for event in gpu:
        stream = str(event.get("args", {}).get("stream", event.get("tid")))
        lanes.setdefault(stream, []).append(event)
    operations, by_op = [], {}
    for stream, lane in lanes.items():
        lane.sort(key=lambda e: e["ts"])
        for i, event in enumerate(lane):
            start, duration = event["ts"], event["dur"]
            before = None if i == 0 else max(0, start - lane[i - 1]["ts"] - lane[i - 1]["dur"])
            after = None if i + 1 == len(lane) else max(0, lane[i + 1]["ts"] - start - duration)
            reason = (classify_gap(event, lane[i - 1]["ts"] + lane[i - 1]["dur"])
                      if i else "trace boundary")
            row = dict(op=event["name"], stream=stream, category=event["cat"], gpu_execution_us=duration,
                       start_us=start, gap_before_us=before, gap_after_us=after,
                       gap_before_classification=reason,
                       gap_after_classification=(classify_gap(lane[i + 1], start + duration)
                                                 if after is not None else "trace boundary"))
            operations.append(row)
            agg = by_op.setdefault(event["name"], dict(calls=0, gpu_execution_us=0.0))
            agg["calls"] += 1
            agg["gpu_execution_us"] += duration
    return dict(arm=arm, source="MEASURED torch.profiler Chrome trace", trace_file=path.name,
                timing_use="diagnostic only; profiled, no clean A/B timing", gap_classification="best effort, not causal wait attribution",
                floor="not computed: bounded integration shapes, no device bandwidth/compute calibration",
                by_op=by_op, operations=operations,
                cpu_regions=[dict(op=e["name"], cpu_execution_us=e["dur"]) for e in events
                             if e.get("ph") == "X" and e.get("name", "").startswith("DFLASH/")],
                runtime_waits=[dict(op=e["name"], cpu_execution_us=e["dur"]) for e in runtime
                               if any(token in e["name"].lower() for token in ("synchron", "waitevent"))])


if __name__ == "__main__":
    main()
