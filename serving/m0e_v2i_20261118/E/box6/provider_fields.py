"""Validate public release fields without logging the provider object or guest metadata."""
from decimal import Decimal
import json
import sys

from setup import require

def value(mode, obj, args):
    if mode=="region":
        require(obj["spec"]["region"]=="eu-north1","project region")
        return "eu-north1"
    if mode=="instance":
        project,policy,vm=args
        spec=obj["spec"]
        require(obj["metadata"]["id"]==vm and obj["metadata"]["parent_id"]==project
                and obj["status"]["state"].upper()=="STOPPED","instance identity/state")
        require(spec["resources"]["platform"]=="gpu-h200-sxm" and spec["resources"]["preset"]=="8gpu-128vcpu-1600gb",
                "GPU platform/preset")
        require(spec["recovery_policy"].upper()=="FAIL" and spec["preemptible"]["on_preemption"].upper()=="STOP"
                and spec["spot_pricing_policy"]["id"]==policy, "preemption/price policy")
        return vm
    if mode=="bid":
        spec=obj["spec"]
        require(obj["metadata"]["parent_id"]==args[0] and spec["compute_instance_spec"]["v1"]["platform"]=="gpu-h200-sxm","pricing policy scope")
        return spec["pricing"]["max_price_v1"]["max_price"]
    if mode=="price":
        return Decimal(str(obj["hourly_cost"]["general"]["total"]["cost"]))/8
    if mode=="address":
        status=obj["status"]
        nics=status.get("network_interfaces",[])
        addr=nics[0].get("ip_address",{}).get("address") if nics else None
        return status["state"].upper()+" "+(addr or "-")
    raise ValueError("unknown provider field")


if __name__=="__main__":
    print(value(sys.argv[1],json.load(sys.stdin),sys.argv[2:]))

