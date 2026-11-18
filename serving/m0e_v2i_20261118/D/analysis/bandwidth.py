"""Read the local device's peak DRAM parameters through dev/gpurun."""
import csv
import ctypes
import json
from pathlib import Path

driver = ctypes.CDLL("libcuda.so.1")
assert driver.cuInit(0) == 0
device = ctypes.c_int()
assert driver.cuDeviceGet(ctypes.byref(device), 0) == 0
name = ctypes.create_string_buffer(256)
assert driver.cuDeviceGetName(name, len(name), device) == 0


def attribute(number):
    # cuda.h CUdevice_attribute. These are device capabilities, not live clocks.
    value = ctypes.c_int()
    assert driver.cuDeviceGetAttribute(ctypes.byref(value), number, device) == 0
    return value.value


clock_khz = attribute(36)
bus_bits = attribute(37)
peak_bytes_us = 2 * clock_khz / 1000 * bus_bits / 8
assert peak_bytes_us > 0
out = Path(__file__).resolve().parents[1] / "evidence"
rows = []
with (out / "dflash-times.csv").open() as data:
    for row in csv.DictReader(data):
        if row["metric"] != "wall" or row["operation"] != "probabilities/uniform":
            continue
        bs = int(row["users"])
        # 8 positions, FP32 logits and dense FP32 output as in sample_probe.py.
        io_bytes = 2 * bs * 8 * 202048 * 4
        floor = io_bytes / peak_bytes_us
        rows.append(dict(batch=bs, input_plus_output_bytes=io_bytes,
                         streaming_io_floor_us=floor,
                         candidate_wall_over_floor=float(row["candidate_us"]) / floor))
print(json.dumps(dict(device=name.value.decode(), peak_dram_clock_khz=clock_khz,
                      bus_bits=bus_bits, theoretical_bytes_us=peak_bytes_us,
                      scenario="Read logits and write probabilities once, both through VRAM at peak. Warm small rows can fit in cache. Top-k scanning, division, softmax and scratch traffic excluded.",
                      cells=rows), indent=2))
