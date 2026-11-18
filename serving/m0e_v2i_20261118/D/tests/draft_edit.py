"""Produce the draft scheduler change from the public SGLang source."""
def transform(text):
    def remove(start,end):
        nonlocal text
        i,j=text.index(start),text.index(end,text.index(start))
        text=text[:i]+text[j:]
    remove("    _prepare_batch_seq_lens_cpu_buf:", "    # Filled by scheduler")
    remove("    def _ensure_prepare_length_buffers(", "    @classmethod")
    remove("        plan_stream, plan_stream_ctx =", "        bs = batch.batch_size()")
    remove("        self._ensure_prepare_length_buffers(", "        # For DFLASH,")
    i=text.index("        max_top_k = 1\n")
    j=text.index("        for req in batch.reqs:\n            req.decode_batch_idx",i)
    text=text[:i]+'''        committed = [int(req.kv.kv_committed_len) for req in batch.reqs]
        top_ks = [int(req.sampling_params.top_k) for req in batch.reqs]
        largest_k = max(top_ks)
        self.max_top_k = max(1, largest_k)
        self.uniform_top_k_value = top_ks[0] if min(top_ks) == largest_k else None

        # Stage both contiguous length vectors in a single transfer. The
        # CPU tensors belong to this batch and can outlive its plan stream.
        kv_lens_cpu = torch.tensor(
            [cur_kv_lens, nxt_kv_lens],
            dtype=torch.int32,
            device="cpu",
            pin_memory=is_pin_memory_available(batch.device),
        )
        if num_needed_tokens:
            plan_stream, plan_stream_ctx = _get_overlap_plan_stream(batch.device)
            caller_stream = (
                torch.get_device_module(batch.device).current_stream()
                if plan_stream is not None
                else None
            )
            with plan_stream_ctx:
                if plan_stream is not None:
                    plan_stream.wait_stream(caller_stream)
                kv_lens = kv_lens_cpu.to(batch.device, non_blocking=True)
                alloc_for_spec_decode(
                    batch.tree_cache,
                    batch.req_to_token_pool,
                    reqs=batch.reqs,
                    req_pool_indices=batch.req_pool_indices,
                    cur_kv_lens=kv_lens[0],
                    cur_kv_lens_cpu=kv_lens_cpu[0],
                    nxt_kv_lens=kv_lens[1],
                    nxt_kv_lens_cpu=kv_lens_cpu[1],
                    num_needed_tokens=num_needed_tokens,
                    batch=batch,
                )
            if plan_stream is not None:
                caller_stream.wait_stream(plan_stream)
'''+text[j:]
    text=text.replace("batch.seq_lens_cpu = batch_seq_lens_cpu_t","batch.seq_lens_cpu = torch.tensor(committed, dtype=torch.int64, device=\"cpu\")").replace("batch.seq_lens_sum = committed_seq_lens_sum","batch.seq_lens_sum = sum(committed)").replace("self.nxt_kv_lens_cpu = nxt_kv_lens_cpu_t","self.nxt_kv_lens_cpu = kv_lens_cpu[1]").replace("self.nxt_kv_lens_sum = nxt_kv_lens_sum","self.nxt_kv_lens_sum = sum(nxt_kv_lens)")
    return text
