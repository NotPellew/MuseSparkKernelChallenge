"""Remove redundant per-token metadata expansion from speculative verification."""
def transform(text):
    start = text.index("    expanded_temperature = torch.repeat_interleave(", text.index("def build_speculative_verify_target_probs("))
    stop = text.index("    sparse_topk_applied = False", start)
    text = text[:start] + '''    # Every position in a verify block uses its request's temperature.
    logits = next_token_logits.unflatten(0, (bs, draft_token_num))
    scaled_logits = (logits / sampling_info.temperatures.unsqueeze(1)).flatten(0, 1)
''' + text[stop:]
    start = text.index("        repeated_top_ks = torch.repeat_interleave(", start)
    stop = text.index("        # Sparse exact path", start)
    text = text[:start] + '''        vocab_size = int(scaled_logits.shape[-1])
        if max_top_k is not None:
            max_top_k = min(vocab_size, max(1, int(max_top_k)))

        # A known uniform k needs no row mask. For heterogeneous rows and
        # callers without a host maximum, prepare the mask before topk as usual.
        repeated_top_ks = None
        if max_top_k is None or (
            max_top_k < vocab_size and uniform_top_k_value != max_top_k
        ):
            repeated_top_ks = torch.repeat_interleave(
                sampling_info.top_ks, draft_token_num, dim=0
            ).to(dtype=torch.int64)
            repeated_top_ks.clamp_(min=1, max=vocab_size)
            if max_top_k is None:
                max_top_k = int(repeated_top_ks.max().item())

''' + text[stop:]
    before = "            if uniform_top_k_value is None or int(uniform_top_k_value) != max_top_k:"
    assert text.count(before) == 1
    return text.replace(before, "            if repeated_top_ks is not None and uniform_top_k_value != max_top_k:")
