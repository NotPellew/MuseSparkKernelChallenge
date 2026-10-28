# Run a candidate's warm build inside the judge image on a machine without an H200: report sm_90a to the build code.
import runpy, sys, torch
torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
_props = type("P", (), {"major": 9, "minor": 0, "multi_processor_count": 132, "name": "NVIDIA H200"})()
torch.cuda.get_device_properties = lambda *a, **k: _props
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
