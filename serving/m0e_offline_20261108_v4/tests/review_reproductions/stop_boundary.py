import ast
import json
import pathlib
import sys
import types

source = pathlib.Path(sys.argv[1]).read_text()
tree = ast.parse(source)
fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "cleanup")
calls = []
def stop_sequence(*args):
    calls.append({"label": "stop_sequence_returned", "fake_time": 1800})
    return "UNKNOWN", 1
def cmd(label, *args):
    calls.append({"label": label, "fake_time": 1800, "default_timeout_s": 30})
    return 0, b"", b""
env = {
    "ssh": ["fake"], "remote": "/fake", "armed": False, "started": True, "remoteop": None,
    "hold": False, "root": pathlib.Path(sys.argv[2]), "ops": pathlib.Path(sys.argv[2]),
    "final_verified": False, "newresult": None, "start_epoch": 0, "fuse": "fake",
    "SP": types.SimpleNamespace(stop_sequence=stop_sequence),
    "time": types.SimpleNamespace(time=lambda: 1800, sleep=lambda _: None),
    "fetch_all": lambda final: None, "cleanup_remote_operator": lambda: None,
    "event": lambda *a, **k: None, "mark": lambda *a: None, "cmd": cmd,
    "cloud": lambda *a: "UNKNOWN", "print": lambda *a, **k: None,
}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "session.py", "exec"), env)
env["cleanup"]()
print(json.dumps({"calls": calls, "source_cmd_default_timeout_s": 30, "observation_boundary_s": 1800}))
