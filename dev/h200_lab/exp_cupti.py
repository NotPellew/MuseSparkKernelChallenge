"""Probe (a2): hardware counters in-process through the CUPTI Range Profiler (C API via load_inline, links libcupti
+ libnvperf_host from the torch wheel or the CUDA toolkit). Auto range (one range per kernel) + kernel replay.

Lines: step-by-step status (the first failing CUPTI call and its error string, e.g. CUPTI_ERROR_INSUFFICIENT_PRIVILEGES),
then, if counters work, per-kernel metric values for a 64 MB read kernel and a tiny kernel (so the numbers can be
checked against known bytes).
"""
import glob
import os
import time

import torch

import labutil as LU

_EXT = {}

CPP_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cupti.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_range_profiler.h>
#include <string>
#include <vector>

struct RP {
  std::string chip;
  std::vector<uint8_t> avail, config, counterData;
  std::vector<std::string> metricStore;
  std::vector<const char*> metrics;
  CUpti_Profiler_Host_Object* host = nullptr;
  CUpti_RangeProfiler_Object* obj = nullptr;
  CUcontext ctx = nullptr;
  bool inited = false;
};
static RP g;

static std::string err(const char* step, CUptiResult r) {
  const char* s = nullptr;
  cuptiGetResultString(r, &s);
  return std::string("ERR ") + step + " " + std::to_string((int)r) + " " + (s ? s : "?");
}

std::string rp_version() {
  uint32_t v = 0;
  cuptiGetVersion(&v);
  return std::to_string(v);
}

// validate metric names on the host side (no device privileges needed): returns "ok" + list of bad names
std::vector<std::string> rp_check_metrics(std::string chip, std::vector<std::string> names) {
  std::vector<std::string> bad;
  for (auto& n : names) {
    CUpti_Profiler_Host_Initialize_Params hi = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    hi.profilerType = CUPTI_PROFILER_TYPE_RANGE_PROFILER;
    hi.pChipName = chip.c_str();
    hi.pCounterAvailabilityImage = nullptr;
    CUptiResult r = cuptiProfilerHostInitialize(&hi);
    if (r != CUPTI_SUCCESS) { bad.push_back(err("HostInitialize", r)); return bad; }
    const char* p = n.c_str();
    CUpti_Profiler_Host_ConfigAddMetrics_Params am = {CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
    am.pHostObject = hi.pHostObject;
    am.ppMetricNames = &p;
    am.numMetrics = 1;
    r = cuptiProfilerHostConfigAddMetrics(&am);
    if (r != CUPTI_SUCCESS) bad.push_back(n);
    CUpti_Profiler_Host_Deinitialize_Params hd = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    hd.pHostObject = hi.pHostObject;
    cuptiProfilerHostDeinitialize(&hd);
  }
  return bad;
}

std::string rp_chip(int64_t dev) {
  CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
  CUptiResult r = cuptiProfilerInitialize(&pi);
  if (r != CUPTI_SUCCESS) return err("ProfilerInitialize", r);
  g.inited = true;
  CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
  cn.deviceIndex = (size_t)dev;
  r = cuptiDeviceGetChipName(&cn);
  if (r != CUPTI_SUCCESS) return err("GetChipName", r);
  g.chip = cn.pChipName;
  return g.chip;
}

std::string rp_supported(int64_t dev) {
  CUpti_Profiler_DeviceSupported_Params ds = {CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE};
  CUdevice d; cuDeviceGet(&d, (int)dev);
  ds.cuDevice = d;
  ds.api = CUPTI_PROFILER_RANGE_PROFILING;
  CUptiResult r = cuptiProfilerDeviceSupported(&ds);
  if (r != CUPTI_SUCCESS) return err("DeviceSupported", r);
  char buf[256];
  snprintf(buf, sizeof buf, "supported=%d arch=%d sli=%d vgpu=%d cc=%d cmp=%d wsl=%d", (int)ds.isSupported,
           (int)ds.architecture, (int)ds.sli, (int)ds.vGpu, (int)ds.confidentialCompute, (int)ds.cmp, (int)ds.wsl);
  return buf;
}

std::string rp_begin(std::vector<std::string> names, int64_t max_ranges) {
  CUptiResult r;
  if (cuCtxGetCurrent(&g.ctx) != CUDA_SUCCESS || g.ctx == nullptr) return "ERR no current context";
  g.metricStore = names;
  g.metrics.clear();
  for (auto& s : g.metricStore) g.metrics.push_back(s.c_str());
  CUpti_Profiler_GetCounterAvailability_Params ca = {CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE};
  ca.ctx = g.ctx;
  ca.bAllowDeviceLevelCounters = 1;
  r = cuptiProfilerGetCounterAvailability(&ca);
  if (r != CUPTI_SUCCESS) return err("GetCounterAvailability(size)", r);
  g.avail.assign(ca.counterAvailabilityImageSize, 0);
  ca.pCounterAvailabilityImage = g.avail.data();
  r = cuptiProfilerGetCounterAvailability(&ca);
  if (r != CUPTI_SUCCESS) return err("GetCounterAvailability", r);
  CUpti_Profiler_Host_Initialize_Params hi = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
  hi.profilerType = CUPTI_PROFILER_TYPE_RANGE_PROFILER;
  hi.pChipName = g.chip.c_str();
  hi.pCounterAvailabilityImage = g.avail.data();
  r = cuptiProfilerHostInitialize(&hi);
  if (r != CUPTI_SUCCESS) return err("HostInitialize", r);
  g.host = hi.pHostObject;
  CUpti_Profiler_Host_ConfigAddMetrics_Params am = {CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
  am.pHostObject = g.host;
  am.ppMetricNames = g.metrics.data();
  am.numMetrics = g.metrics.size();
  r = cuptiProfilerHostConfigAddMetrics(&am);
  if (r != CUPTI_SUCCESS) return err("ConfigAddMetrics", r);
  CUpti_Profiler_Host_GetConfigImageSize_Params cs = {CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
  cs.pHostObject = g.host;
  r = cuptiProfilerHostGetConfigImageSize(&cs);
  if (r != CUPTI_SUCCESS) return err("GetConfigImageSize", r);
  g.config.assign(cs.configImageSize, 0);
  CUpti_Profiler_Host_GetConfigImage_Params ci = {CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
  ci.pHostObject = g.host;
  ci.pConfigImage = g.config.data();
  ci.configImageSize = g.config.size();
  r = cuptiProfilerHostGetConfigImage(&ci);
  if (r != CUPTI_SUCCESS) return err("GetConfigImage", r);
  CUpti_Profiler_Host_GetNumOfPasses_Params np = {CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
  np.pConfigImage = g.config.data();
  np.configImageSize = g.config.size();
  r = cuptiProfilerHostGetNumOfPasses(&np);
  size_t passes = r == CUPTI_SUCCESS ? np.numOfPasses : 0;
  CUpti_RangeProfiler_Enable_Params en = {CUpti_RangeProfiler_Enable_Params_STRUCT_SIZE};
  en.ctx = g.ctx;
  r = cuptiRangeProfilerEnable(&en);
  if (r != CUPTI_SUCCESS) return err("RangeProfilerEnable", r);
  g.obj = en.pRangeProfilerObject;
  CUpti_RangeProfiler_GetCounterDataSize_Params gs = {CUpti_RangeProfiler_GetCounterDataSize_Params_STRUCT_SIZE};
  gs.pRangeProfilerObject = g.obj;
  gs.pMetricNames = g.metrics.data();
  gs.numMetrics = g.metrics.size();
  gs.maxNumOfRanges = (size_t)max_ranges;
  gs.maxNumRangeTreeNodes = (size_t)max_ranges;
  r = cuptiRangeProfilerGetCounterDataSize(&gs);
  if (r != CUPTI_SUCCESS) return err("GetCounterDataSize", r);
  g.counterData.assign(gs.counterDataSize, 0);
  CUpti_RangeProfiler_CounterDataImage_Initialize_Params cdi = {
      CUpti_RangeProfiler_CounterDataImage_Initialize_Params_STRUCT_SIZE};
  cdi.pRangeProfilerObject = g.obj;
  cdi.pCounterData = g.counterData.data();
  cdi.counterDataSize = g.counterData.size();
  r = cuptiRangeProfilerCounterDataImageInitialize(&cdi);
  if (r != CUPTI_SUCCESS) return err("CounterDataImageInitialize", r);
  CUpti_RangeProfiler_SetConfig_Params sc = {CUpti_RangeProfiler_SetConfig_Params_STRUCT_SIZE};
  sc.pRangeProfilerObject = g.obj;
  sc.pConfig = g.config.data();
  sc.configSize = g.config.size();
  sc.pCounterDataImage = g.counterData.data();
  sc.counterDataImageSize = g.counterData.size();
  sc.maxRangesPerPass = (size_t)max_ranges;
  sc.numNestingLevels = 1;
  sc.minNestingLevel = 1;
  sc.passIndex = 0;
  sc.targetNestingLevel = 1;
  sc.range = CUPTI_AutoRange;
  sc.replayMode = CUPTI_KernelReplay;
  r = cuptiRangeProfilerSetConfig(&sc);
  if (r != CUPTI_SUCCESS) return err("SetConfig", r);
  CUpti_RangeProfiler_Start_Params st = {CUpti_RangeProfiler_Start_Params_STRUCT_SIZE};
  st.pRangeProfilerObject = g.obj;
  r = cuptiRangeProfilerStart(&st);
  if (r != CUPTI_SUCCESS) return err("Start", r);
  return "ok passes=" + std::to_string(passes);
}

// stop, decode, evaluate: returns rows "range_name|v0|v1|..." (or one "ERR ..." row)
std::vector<std::string> rp_end() {
  std::vector<std::string> rows;
  CUptiResult r;
  CUpti_RangeProfiler_Stop_Params sp = {CUpti_RangeProfiler_Stop_Params_STRUCT_SIZE};
  sp.pRangeProfilerObject = g.obj;
  r = cuptiRangeProfilerStop(&sp);
  if (r != CUPTI_SUCCESS) { rows.push_back(err("Stop", r)); return rows; }
  CUpti_RangeProfiler_DecodeData_Params dd = {CUpti_RangeProfiler_DecodeData_Params_STRUCT_SIZE};
  dd.pRangeProfilerObject = g.obj;
  r = cuptiRangeProfilerDecodeData(&dd);
  if (r != CUPTI_SUCCESS) { rows.push_back(err("DecodeData", r)); return rows; }
  CUpti_RangeProfiler_GetCounterDataInfo_Params gi = {CUpti_RangeProfiler_GetCounterDataInfo_Params_STRUCT_SIZE};
  gi.pCounterDataImage = g.counterData.data();
  gi.counterDataImageSize = g.counterData.size();
  r = cuptiRangeProfilerGetCounterDataInfo(&gi);
  if (r != CUPTI_SUCCESS) { rows.push_back(err("GetCounterDataInfo", r)); return rows; }
  rows.push_back("allpass=" + std::to_string((int)sp.isAllPassSubmitted) + " ranges=" +
                 std::to_string(gi.numTotalRanges));
  for (size_t i = 0; i < gi.numTotalRanges; ++i) {
    CUpti_RangeProfiler_CounterData_GetRangeInfo_Params ri = {
        CUpti_RangeProfiler_CounterData_GetRangeInfo_Params_STRUCT_SIZE};
    ri.counterDataImageSize = g.counterData.size();
    ri.pCounterDataImage = g.counterData.data();
    ri.rangeIndex = i;
    ri.rangeDelimiter = "/";
    r = cuptiRangeProfilerCounterDataGetRangeInfo(&ri);
    std::string row = r == CUPTI_SUCCESS && ri.rangeName ? std::string(ri.rangeName).substr(0, 40) : "?";
    std::vector<double> vals(g.metrics.size(), -1.0);
    CUpti_Profiler_Host_EvaluateToGpuValues_Params ev = {CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
    ev.pHostObject = g.host;
    ev.pCounterDataImage = g.counterData.data();
    ev.counterDataImageSize = g.counterData.size();
    ev.ppMetricNames = g.metrics.data();
    ev.numMetrics = g.metrics.size();
    ev.rangeIndex = i;
    ev.pMetricValues = vals.data();
    r = cuptiProfilerHostEvaluateToGpuValues(&ev);
    if (r != CUPTI_SUCCESS) { row += "|" + err("Evaluate", r); }
    else for (double v : vals) row += "|" + std::to_string(v);
    rows.push_back(row);
  }
  return rows;
}

std::string rp_close() {
  std::string s = "closed";
  if (g.obj) {
    CUpti_RangeProfiler_Disable_Params di = {CUpti_RangeProfiler_Disable_Params_STRUCT_SIZE};
    di.pRangeProfilerObject = g.obj;
    CUptiResult r = cuptiRangeProfilerDisable(&di);
    if (r != CUPTI_SUCCESS) s = err("Disable", r);
    g.obj = nullptr;
  }
  if (g.host) {
    CUpti_Profiler_Host_Deinitialize_Params hd = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    hd.pHostObject = g.host;
    cuptiProfilerHostDeinitialize(&hd);
    g.host = nullptr;
  }
  return s;
}
"""

METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_bytes.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
    "smsp__inst_executed.sum",
]


def _find_cupti():
    """(include dirs, lib dir) holding cupti_range_profiler.h + libcupti.so* + libnvperf_host.so."""
    roots = [os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cu13"),
             os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cuda_cupti"),
             "/usr/local/cuda/extras/CUPTI", "/usr/local/cuda", "/usr/local/cuda/targets/x86_64-linux"]
    for r in roots:
        r = os.path.realpath(r)
        incs = glob.glob(os.path.join(r, "include", "cupti_range_profiler.h"))
        libs = glob.glob(os.path.join(r, "lib*", "libcupti.so*"))
        nvp = glob.glob(os.path.join(r, "lib*", "libnvperf_host.so*"))
        if incs and libs and nvp:
            return [os.path.dirname(incs[0])], os.path.dirname(libs[0]), os.path.basename(sorted(libs)[0]), r
    return None


def _ext():
    if "m" in _EXT:
        return _EXT["m"]
    if "err" in _EXT:
        raise RuntimeError(_EXT["err"])
    from torch.utils.cpp_extension import load_inline
    import hashlib
    import tempfile

    found = _find_cupti()
    if found is None:
        _EXT["err"] = "no cupti headers+libs found"
        raise RuntimeError(_EXT["err"])
    incs, libdir, libname, root = found
    h = hashlib.sha1((CPP_SRC + libdir).encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"h200lab_cupti_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        m = load_inline(name=f"h200lab_cupti_{h}", cpp_sources=CPP_SRC,
                        functions=["rp_version", "rp_check_metrics", "rp_chip", "rp_supported", "rp_begin", "rp_end",
                                   "rp_close"],
                        build_directory=bdir, with_cuda=True, extra_include_paths=incs,
                        extra_ldflags=[f"-L{libdir}", f"-l:{libname}", "-lnvperf_host", "-lnvperf_target", "-lcuda",
                                       f"-Wl,-rpath,{libdir}"],
                        extra_cflags=["-O1"], verbose=False)
    except Exception as e:
        _EXT["err"] = f"build failed: {type(e).__name__}: {str(e)[-300:]}"
        raise
    _EXT["m"] = m
    _EXT["info"] = f"build={time.time() - t0:.1f}s lib={libdir[-60:]}/{libname}"
    return m


def exp_cupti_counters(budget):
    out = []
    m = _ext()
    out.append(_EXT["info"] + f" cupti_api={m.rp_version()}")
    chip = m.rp_chip(torch.cuda.current_device())
    out.append(f"chip={chip} {m.rp_supported(torch.cuda.current_device())}")
    if chip.startswith("ERR"):
        return out
    bad = m.rp_check_metrics(chip, METRICS)
    good = [x for x in METRICS if x not in bad]
    out.append(f"metrics bad={bad}")
    if not good:
        return out
    x = torch.ones((64 << 20) // 4, dtype=torch.int32, device="cuda")
    y = torch.zeros(1024, device="cuda")
    torch.cuda.synchronize()
    st = m.rp_begin(good, 16)
    out.append(f"begin: {st}")
    if st.startswith("ok"):
        x.sum(dtype=torch.int64)      # 64 MB read
        y.add_(1.0)                   # 4 KB r+w
        torch.cuda.synchronize()
        rows = m.rp_end()
        out.append("cols=" + ",".join(good))
        out.extend(rows[:8])
    out.append(m.rp_close())
    del x, y
    return out


EXPERIMENTS = [
    dict(name="cupti_counters", fn=exp_cupti_counters, est_s=60, risky=True,
         doc="CUPTI range profiler via load_inline: does dram__bytes_read etc. work in-process? (first failing step)"),
]
