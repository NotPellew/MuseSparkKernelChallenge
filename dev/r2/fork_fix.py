# ================================================================ concurrency: forked states also own the zeroed sk / TMA-aws workspaces
_fork_state_base = fork_state


def fork_state(state):
    """As the base fork_state, plus fresh zeroed self-resetting workspaces (sk and TMA ATOMIC=2 entries), so concurrent
    calls of the same (layer, bucket) on different streams never share partial tiles or counters."""
    st = _fork_state_base(state)
    st["sk_slots"] = {k: (torch.zeros_like(a), torch.zeros_like(b)) for k, (a, b) in state.get("sk_slots", {}).items()}
    return st
