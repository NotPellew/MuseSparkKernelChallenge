

BND_ENABLE = True
BND_MAX_T = 256


def _bnd_mod(state):
    return _LSK["mod"] if (BND_ENABLE and state.get("lsk") is not None and hasattr(_LSK["mod"], "bnd_attn")) else None


def _f32c(t):
    return t.dtype == torch.float32 and t.is_contiguous() and t.data_ptr() % 16 == 0


def _b16c(t):
    return t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0


def _cb(plan, i, T):
    cb = plan.get("cbnd")
    return bool(cb) and bool(cb[i]) and 1 <= T <= BND_MAX_T


def _cbpdl(plan):
    """cbnd = (attn, rownorm, ffn[, pdl]): the cluster kernels' own PDL launch (default on)."""
    cb = plan.get("cbnd") or ()
    return len(cb) < 4 or bool(cb[3])


def _bnd_attn_run(state, a, s, s1, h, pdl):
    mod = _bnd_mod(state)
    if mod is None or not (_b16c(a) and _f32c(s) and _f32c(s1) and _b16c(h) and a.shape[1] == HIDDEN):
        return False
    err = mod.bnd_attn(a.data_ptr(), s.data_ptr(), s1.data_ptr(), h.data_ptr(), state["alpha1"].data_ptr(),
                       state["beta1"].data_ptr(), state["w_pre_ffn"].data_ptr(), POST_NORM_EPS, RMS_EPS, a.shape[0],
                       int(bool(pdl)), torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"bnd_attn: cuda error {err}")
    return True


def _bnd_rownorm_run(state, x, out, pdl):
    mod = _bnd_mod(state)
    if mod is None or not (_b16c(x) and _b16c(out) and x.shape[1] == D_EXPERT):
        return False
    err = mod.bnd_rownorm(x.data_ptr(), state["w_pre_expert"].data_ptr(), out.data_ptr(), RMS_EPS, x.shape[0],
                          int(bool(pdl)), torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"bnd_rownorm: cuda error {err}")
    return True


def _bnd_ffn_run(state, f, ncols, s1, hidden, s2, pdl):
    mod = _bnd_mod(state)
    if (mod is None or f.dtype != torch.bfloat16 or f.stride(1) != 1 or f.stride(0) % 8 or ncols % 8
            or f.data_ptr() % 16 or not (_f32c(s1) and _b16c(hidden) and _f32c(s2))):
        return False
    err = mod.bnd_ffn(f.data_ptr(), f.stride(0), ncols, s1.data_ptr(), hidden.data_ptr(), s2.data_ptr(),
                      state["w_post_ffn"].data_ptr(), state["alpha2"].data_ptr(), state["beta2"].data_ptr(),
                      state["w_next"].data_ptr(), POST_NORM_EPS, RMS_EPS, f.shape[0], int(bool(pdl)),
                      torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"bnd_ffn: cuda error {err}")
    return True


