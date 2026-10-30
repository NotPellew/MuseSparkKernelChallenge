"""NVML energy / power / clock sampler over ctypes (no pynvml in .venv-judge).

Sampler thread polls every `period` s: (t, energy_mJ, power_mW, sm_MHz, mem_MHz, temp_C, reasons, util_gpu, pstate).
energy_between(t0, t1) interpolates the cumulative counter linearly between its updates, so a window does not depend on
when the counter last ticked. Reason bits (nvmlClocksEventReasons): 0x1 idle, 0x4 SW power cap, 0x8 HW slowdown,
0x20 SW thermal, 0x40 HW thermal, 0x80 HW power brake, 0x100 display clock setting.
"""
import ctypes
import threading
import time

_lib = ctypes.CDLL("libnvidia-ml.so.1")
NVML_CLOCK_GRAPHICS, NVML_CLOCK_SM, NVML_CLOCK_MEM = 0, 1, 2


class _Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def _chk(r, what):
    if r != 0:
        raise RuntimeError(f"NVML {what} failed: {r}")


_chk(_lib.nvmlInit_v2(), "init")
_h = ctypes.c_void_p()
_chk(_lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(_h)), "handle")
_reason_fn = getattr(_lib, "nvmlDeviceGetCurrentClocksEventReasons", None) or _lib.nvmlDeviceGetCurrentClocksThrottleReasons


def energy_mj():
    v = ctypes.c_ulonglong()
    _chk(_lib.nvmlDeviceGetTotalEnergyConsumption(_h, ctypes.byref(v)), "energy")
    return v.value


def power_mw():
    v = ctypes.c_uint()
    _chk(_lib.nvmlDeviceGetPowerUsage(_h, ctypes.byref(v)), "power")
    return v.value


def clock(kind=NVML_CLOCK_SM):
    v = ctypes.c_uint()
    _chk(_lib.nvmlDeviceGetClockInfo(_h, kind, ctypes.byref(v)), "clock")
    return v.value


def temp():
    v = ctypes.c_uint()
    _chk(_lib.nvmlDeviceGetTemperature(_h, 0, ctypes.byref(v)), "temp")
    return v.value


def reasons():
    v = ctypes.c_ulonglong()
    _chk(_reason_fn(_h, ctypes.byref(v)), "reasons")
    return v.value


def util():
    u = _Util()
    _chk(_lib.nvmlDeviceGetUtilizationRates(_h, ctypes.byref(u)), "util")
    return u.gpu


def pstate():
    v = ctypes.c_int()
    _chk(_lib.nvmlDeviceGetPerformanceState(_h, ctypes.byref(v)), "pstate")
    return v.value


def power_limit_mw():
    v = ctypes.c_uint()
    _chk(_lib.nvmlDeviceGetEnforcedPowerLimit(_h, ctypes.byref(v)), "plimit")
    return v.value


def sample():
    return (time.perf_counter(), energy_mj(), power_mw(), clock(NVML_CLOCK_SM), clock(NVML_CLOCK_MEM), temp(), reasons(),
            util(), pstate())


class Sampler:
    def __init__(self, period=0.01):
        self.period = period
        self.rows = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.rows.append(sample())
            time.sleep(self.period)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._th.join()

    def energy_between(self, t0, t1):
        """J consumed in [t0, t1] (perf_counter times), counter interpolated linearly between its update points."""
        pts = []  # (time of the first sample showing a new counter value, value)
        last = None
        for r in self.rows:
            if last is None or r[1] != last:
                pts.append((r[0], r[1]))
                last = r[1]
        if len(pts) < 2:
            raise RuntimeError("energy counter did not move")

        def at(t):
            if t <= pts[0][0]:
                return pts[0][1]
            for (ta, ea), (tb, eb) in zip(pts, pts[1:]):
                if ta <= t <= tb:
                    return ea + (eb - ea) * (t - ta) / (tb - ta)
            return pts[-1][1]
        return (at(t1) - at(t0)) / 1000.0

    def stats(self, t0, t1):
        rs = [r for r in self.rows if t0 <= r[0] <= t1]
        if not rs:
            return {}
        import statistics as st
        n = len(rs)
        return {"n": n, "power_W_med": st.median(r[2] for r in rs) / 1000.0, "sm_MHz_med": st.median(r[3] for r in rs),
                "sm_MHz_min": min(r[3] for r in rs), "sm_MHz_max": max(r[3] for r in rs),
                "mem_MHz_med": st.median(r[4] for r in rs), "temp_C_max": max(r[5] for r in rs),
                "temp_C_med": st.median(r[5] for r in rs),
                "swcap_frac": sum(1 for r in rs if r[6] & 0x4) / n, "hwslow_frac": sum(1 for r in rs if r[6] & 0xC8) / n,
                "thermal_frac": sum(1 for r in rs if r[6] & 0x60) / n, "idle_frac": sum(1 for r in rs if r[6] & 0x1) / n,
                "reasons_or": hex(__import__("functools").reduce(lambda a, b: a | b, (r[6] for r in rs), 0)),
                "util_med": st.median(r[7] for r in rs), "pstate_med": st.median(r[8] for r in rs)}


if __name__ == "__main__":
    # counter update cadence and idle readings
    e0 = energy_mj()
    t0 = time.perf_counter()
    ticks = []
    last = e0
    while time.perf_counter() - t0 < 3.0:
        e = energy_mj()
        if e != last:
            ticks.append((time.perf_counter() - t0, e - last))
            last = e
        time.sleep(0.001)
    dts = [b[0] - a[0] for a, b in zip(ticks, ticks[1:])]
    print("energy ticks in 3 s:", len(ticks), "median dt (ms):", sorted(dts)[len(dts) // 2] * 1000 if dts else None,
          "first deltas (mJ):", [d for _, d in ticks[:8]])
    print("power W", power_mw() / 1000, "sm", clock(), "mem", clock(NVML_CLOCK_MEM), "temp", temp(), "reasons", hex(reasons()),
          "util", util(), "pstate", pstate(), "limit W", power_limit_mw() / 1000)
