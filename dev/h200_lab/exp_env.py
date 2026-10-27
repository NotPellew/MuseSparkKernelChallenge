"""Probe (a): environment, libraries, and whether hardware counters are reachable in-process."""
import glob
import os
import time

import torch

import labutil as LU


def _try(f):
    try:
        return f()
    except Exception as e:
        return f"no({type(e).__name__}:{str(e)[:60]})"


def _libs():
    out = []
    # flashinfer, incl. the bf16 GEMM entry points
    try:
        import flashinfer
        fi = [f"flashinfer={getattr(flashinfer, '__version__', '?')}"]
        names = []
        for n in ("mm_bf16", "tinygemm_bf16", "bmm_bf16", "mm_fp8", "gemm"):
            if hasattr(flashinfer, n):
                names.append(n)
        try:
            import flashinfer.gemm as fg
            extra = sorted(n for n in dir(fg) if "bf16" in n.lower() or "tinygemm" in n.lower())
            names.append("gemm:" + "|".join(extra[:12]))
        except Exception as e:
            names.append(f"gemm:no({type(e).__name__})")
        out.append(" ".join(fi + names))
    except Exception as e:
        out.append(f"flashinfer=no({type(e).__name__})")
    try:
        import deep_gemm
        fns = sorted(n for n in dir(deep_gemm) if not n.startswith("_"))
        out.append(f"deep_gemm={getattr(deep_gemm, '__version__', '?')} n={len(fns)} " + "|".join(
            n for n in fns if "bf16" in n or "gemm" in n)[:300])
    except Exception as e:
        out.append(f"deep_gemm=no({type(e).__name__}:{str(e)[:60]})")
    try:
        import sgl_kernel
        fns = sorted(n for n in dir(sgl_kernel) if not n.startswith("_"))
        out.append(f"sgl_kernel={getattr(sgl_kernel, '__version__', '?')} n={len(fns)}")
    except Exception as e:
        out.append(f"sgl_kernel=no({type(e).__name__}:{str(e)[:60]})")
    try:
        import hpc
        fns = sorted(n for n in dir(hpc) if not n.startswith("_"))
        out.append(f"hpc={getattr(hpc, '__version__', '?')} " + "|".join(fns)[:300])
    except Exception as e:
        out.append(f"hpc=no({type(e).__name__}:{str(e)[:60]})")
    try:
        import sglang
        out.append(f"sglang={getattr(sglang, '__version__', '?')}")
    except Exception as e:
        out.append(f"sglang=no({type(e).__name__})")
    try:
        from cuda import bindings as cb
        out.append(f"cuda.bindings={getattr(cb, '__version__', '?')}")
    except Exception as e:
        out.append(f"cuda.bindings=no({type(e).__name__})")
    try:
        import cuda.core as cc  # noqa: F401
        out.append(f"cuda.core={getattr(cc, '__version__', '?')}")
    except Exception as e:
        out.append(f"cuda.core=no({type(e).__name__})")
    try:
        import pynvml
        out.append(f"pynvml={getattr(pynvml, '__version__', 'y')}")
    except Exception as e:
        out.append(f"pynvml=no({type(e).__name__})")
    try:
        import cutlass
        sub = []
        try:
            import cutlass.cute  # noqa: F401
            sub.append("cute")
        except Exception as e:
            sub.append(f"cute=no({type(e).__name__})")
        out.append(f"cutlass_dsl={getattr(cutlass, '__version__', '?')} {' '.join(sub)}")
    except Exception as e:
        out.append(f"cutlass_dsl=no({type(e).__name__})")
    try:
        import cupti
        out.append(f"cupti_python={getattr(cupti, '__version__', '?')} " + "|".join(
            n for n in dir(cupti) if not n.startswith("_"))[:200])
    except Exception as e:
        out.append(f"cupti_python=no({type(e).__name__})")
    try:
        import tilelang
        out.append(f"tilelang={getattr(tilelang, '__version__', '?')}")
    except Exception as e:
        out.append(f"tilelang=no({type(e).__name__})")
    try:
        import triton.language.extra.cuda as tlc
        out.append("triton_gdc=" + ("y" if hasattr(tlc, "gdc_wait") else "n"))
    except Exception as e:
        out.append(f"triton_gdc=no({type(e).__name__})")
    out.append("torch_ops: " + " ".join(f"{n}={'y' if hasattr(torch, n) else 'n'}" for n in (
        "_grouped_mm", "_scaled_mm", "_scaled_grouped_mm")))
    try:
        from torch.utils import cpp_extension as ce
        ch = ce.CUDA_HOME
        out.append(f"cuda_home={ch} nvcc={'y' if ch and os.path.exists(os.path.join(ch, 'bin', 'nvcc')) else 'n'}")
    except Exception as e:
        out.append(f"cpp_extension=no({type(e).__name__})")
    return out


def exp_libs(budget):
    return _libs()


def _gpu_attrs():
    out = []
    p = torch.cuda.get_device_properties(0)
    fields = []
    for n in ("multi_processor_count", "L2_cache_size", "shared_memory_per_block_optin",
              "shared_memory_per_multiprocessor", "regs_per_multiprocessor", "max_threads_per_multi_processor",
              "warp_size", "total_memory"):
        if hasattr(p, n):
            fields.append(f"{n}={getattr(p, n)}")
    out.append("props " + " ".join(fields))
    try:
        from cuda.bindings import runtime as rt
        A = rt.cudaDeviceAttr
        want = [("clk_khz", "cudaDevAttrClockRate"), ("memclk_khz", "cudaDevAttrMemoryClockRate"),
                ("bus_bits", "cudaDevAttrGlobalMemoryBusWidth"), ("l2", "cudaDevAttrL2CacheSize"),
                ("persist_l2_max", "cudaDevAttrMaxPersistingL2CacheSize"),
                ("smem_sm", "cudaDevAttrMaxSharedMemoryPerMultiprocessor"),
                ("blocks_sm", "cudaDevAttrMaxBlocksPerMultiprocessor"),
                ("cluster_launch", "cudaDevAttrClusterLaunch"),
                ("concurrent_kernels", "cudaDevAttrConcurrentKernels"),
                ("async_engines", "cudaDevAttrAsyncEngineCount"),
                ("ecc", "cudaDevAttrEccEnabled"),
                ("mem_pools", "cudaDevAttrMemoryPoolsSupported")]
        vals = []
        for k, a in want:
            try:
                err, v = rt.cudaDeviceGetAttribute(getattr(A, a), torch.cuda.current_device())
                vals.append(f"{k}={v}")
            except Exception:
                vals.append(f"{k}=?")
        out.append("attrs " + " ".join(vals))
    except Exception as e:
        out.append(f"attrs no({type(e).__name__}:{str(e)[:60]})")
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        g = lambda f, *a: _try(lambda: f(h, *a))  # noqa: E731
        C = pynvml
        out.append("nvml " + " ".join([
            f"sm={g(C.nvmlDeviceGetClockInfo, C.NVML_CLOCK_SM)}",
            f"sm_max={g(C.nvmlDeviceGetMaxClockInfo, C.NVML_CLOCK_SM)}",
            f"mem={g(C.nvmlDeviceGetClockInfo, C.NVML_CLOCK_MEM)}",
            f"mem_max={g(C.nvmlDeviceGetMaxClockInfo, C.NVML_CLOCK_MEM)}",
            f"app_sm={g(C.nvmlDeviceGetApplicationsClock, C.NVML_CLOCK_SM)}",
            f"power_lim={g(C.nvmlDeviceGetEnforcedPowerLimit)}",
            f"temp={g(C.nvmlDeviceGetTemperature, C.NVML_TEMPERATURE_GPU)}",
            f"pstate={g(C.nvmlDeviceGetPerformanceState)}",
            f"throttle=0x{_try(lambda: '%x' % C.nvmlDeviceGetCurrentClocksEventReasons(h))}",
            f"persist={g(C.nvmlDeviceGetPersistenceMode)}",
            f"mig={_try(lambda: C.nvmlDeviceGetMigMode(h)[0])}",
            f"cc_mode={_try(lambda: C.nvmlSystemGetConfComputeState().ccFeature)}",
            f"drv={_try(lambda: C.nvmlSystemGetDriverVersion())}",
        ]))
    except Exception as e:
        out.append(f"nvml no({type(e).__name__}:{str(e)[:60]})")
    return out


def exp_gpu(budget):
    return _gpu_attrs()


def _counters_env():
    out = []
    # driver policy: RmProfilingAdminOnly=1 means only admin (CAP_SYS_ADMIN) may read perf counters
    try:
        with open("/proc/driver/nvidia/params") as f:
            prm = [ln.strip() for ln in f if "Profiling" in ln]
        out.append("drv_params " + " ".join(p.replace(" ", "") for p in prm))
    except Exception as e:
        out.append(f"drv_params no({type(e).__name__})")
    try:
        cap = "?"
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("CapEff"):
                    cap = ln.split()[1]
        ce = int(cap, 16) if cap != "?" else 0
        out.append(f"euid={os.geteuid()} CapEff={cap} cap_sys_admin={(ce >> 21) & 1} cap_perfmon={(ce >> 38) & 1}")
    except Exception as e:
        out.append(f"caps no({type(e).__name__})")
    # where libcupti / nvperf / headers live (a load_inline CUPTI range-profiler probe needs them)
    try:
        roots = [os.path.dirname(torch.__file__) + "/../nvidia", "/usr/local/cuda", "/usr/local/cuda/extras/CUPTI"]
        hits = []
        for r in roots:
            for pat in ("**/libcupti.so*", "**/libnvperf_host.so*", "**/cupti_range_profiler.h",
                        "**/cupti_profiler_host.h", "**/cupti_pmsampling.h"):
                hits += glob.glob(os.path.join(r, pat), recursive=True)
        hits = sorted(set(os.path.realpath(h) for h in hits))
        out.append("cupti_files " + " ".join(h.replace("/usr/local/lib/python3", "PY3")[-90:] for h in hits[:10]))
    except Exception as e:
        out.append(f"cupti_files no({type(e).__name__})")
    # torch.profiler counters: torch>=2.13 marks profiler_metrics as deprecated/ignored; verify on the judge
    try:
        from torch._C._profiler import _ExperimentalConfig
        doc = _ExperimentalConfig.__init__.__doc__ or ""
        dep = "DEPRECATED" in doc.split("profiler_metrics")[-1][:60] if "profiler_metrics" in doc else "absent"
        x = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
        cfg = _ExperimentalConfig(profiler_metrics=["dram__bytes_read.sum", "sm__warps_active.avg.pct_of_peak"],
                                  profiler_measure_per_kernel=True)
        from torch.profiler import ProfilerActivity, profile
        t0 = time.time()
        with profile(activities=[ProfilerActivity.CUDA], experimental_config=cfg) as prof:
            x.sum(dtype=torch.int64)
            torch.cuda.synchronize()
        evs = list(prof.profiler.kineto_results.events())
        kinds = sorted(set(str(e.device_type()).split(".")[-1] + ":" + e.name()[:28] for e in evs))[:6]
        path = "/tmp/_h200lab_trace.json"
        prof.export_chrome_trace(path)
        with open(path) as f:
            txt = f.read()
        os.remove(path)
        has = [k for k in ("cuda_profiler_range", "dram__bytes_read", "sm__warps_active") if k in txt]
        out.append(f"torch_metrics deprecated={dep} trace_has={has or 'none'} n_ev={len(evs)} "
                   f"{time.time() - t0:.1f}s kinds={kinds}")
        del x
    except Exception as e:
        out.append(f"torch_metrics ERR {type(e).__name__}: {str(e)[:120]}")
    return out


def exp_counters(budget):
    return _counters_env()


EXPERIMENTS = [
    dict(name="env_libs", fn=exp_libs, est_s=8, risky=False, doc="library versions / availability"),
    dict(name="env_gpu", fn=exp_gpu, est_s=2, risky=False, doc="device attributes, clocks (nvml)"),
    dict(name="env_counters", fn=exp_counters, est_s=8, risky=False,
         doc="perf-counter policy (RmProfilingAdminOnly, caps), CUPTI files, torch.profiler metrics"),
]
