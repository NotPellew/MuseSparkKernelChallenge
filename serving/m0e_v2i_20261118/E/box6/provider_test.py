"""Stub the provider and timer in a disposable, offline root container."""
import datetime
import json
import os
from pathlib import Path
import sys

def main():
    cmd = Path(sys.argv[0]).name
    args = sys.argv[1:]
    root = Path("/work")
    if cmd == "nebius":
        if args[:3] == ["iam","project","get"]:
            print(json.dumps({"spec":{"region":"eu-north1"}})); return
        if args[:3] == ["billing","pricing-policy","get"]:
            print(json.dumps({"metadata":{"parent_id":"project"},"spec":{"compute_instance_spec":{"v1":{"platform":"gpu-h200-sxm"}},"pricing":{"max_price_v1":{"max_price":"2.140"}}}})); return
        if args[:2] == ["billing","v1alpha1"]:
            print(json.dumps({"hourly_cost":{"general":{"total":{"cost":"15.04"}}}}));return
        if args[:3] == ["compute","instance","get"]:
            state=(root/"state").read_text().strip()
            print(json.dumps({"metadata":{"id":"fixture","parent_id":"project"},"spec":{"resources":{"platform":"gpu-h200-sxm","preset":"8gpu-128vcpu-1600gb"},"recovery_policy":"FAIL","preemptible":{"on_preemption":"STOP"},"spot_pricing_policy":{"id":"policy"}},"status":{"state":state,"network_interfaces":[{"ip_address":{"address":"127.0.0.1/32"}}]}}));return
        if args[:3] == ["compute","instance","start"]:
            assert "--retries" in args and args[args.index("--retries")+1]=="1"
            assert (root/"timer-verified").exists()
            with (root/"one-start").open("x") as f:f.write("started")
            (root/"state").write_text("RUNNING");print("operation-fixture");return
        if args[:3] == ["compute","instance","stop"]:
            (root/"state").write_text("STOPPED");return
    if cmd=="systemctl":
        if args[0] in ("daemon-reload","enable","is-active"):return
        if args[0]=="show":
            unit=Path("/etc/systemd/system")/args[1]
            field="OnCalendar=" if "NextElapseUSecRealtime" in args else "ExecStart="
            print(next(s.split("=",1)[1] for s in unit.read_text().splitlines() if s.startswith(field)))
            if field=="ExecStart=":(root/"timer-verified").touch()
            return
    if cmd=="ssh":
        if "cat >" in args[-1]: (root/"guest-receipt").write_bytes(sys.stdin.buffer.read())
        if "run.sh" in args[-1]:print("M0E6 VERDICT CAPTURES_DURABLE")
        return
    raise ValueError((cmd,args))


if __name__=="__main__":main()

