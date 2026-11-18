#!/usr/bin/python3 -B
"""File-backed provider transport for the stopped-provisioning test."""
import json
from pathlib import Path
import sys


def run(folder, args):
    dbfile = folder / "resource-db.json"
    db = json.loads(dbfile.read_text())
    group, kind, action, *rest = args[args.index("--format") + 2:]
    def arg(name):
        return rest[rest.index(name)+1]
    if (group, kind, action) == ("iam","project","get"):
        return dict(spec=dict(region="eu-north1"))
    table = db[kind]
    def row(rid):
        r = table[rid]
        return dict(metadata=dict(id=rid,parent_id="project-fixture",name=r["name"]),spec=r["spec"],
                    status=dict(state="STOPPED"))
    if action == "list":
        return dict(items=[row(rid) for rid in table])
    if action == "get":
        return row(arg("--id"))
    if action == "create":
        assert arg("--parent-id") == "project-fixture" and not any(r["name"] == arg("--name") for r in table.values())
        rid = kind + "-" + arg("--name")
        spec = {}
        if kind == "disk":
            assert arg("--type") == "network_ssd"
            if arg("--size-gibibytes") == "500":
                assert arg("--source-image-id") == "computeimage-e00jhg7b67qwxawyqa"
            else:
                assert arg("--size-gibibytes") == "250" and "--source-image-id" not in rest
        elif kind == "pricing-policy":
            assert arg("--compute-instance-spec-v1-platform") == "gpu-h200-sxm"
            assert arg("--pricing-max-price-v1-max-price") == "2.140"
        else:
            assert kind == "instance" and "--stopped=true" in rest
            nic, = json.loads(arg("--network-interfaces"))
            assert nic["subnet_id"] == "subnet-fixture" and nic["public_ip_address"] == {"static":False}
            assert arg("--resources-platform") == "gpu-h200-sxm" and arg("--resources-preset") == "8gpu-128vcpu-1600gb"
            assert arg("--preemptible-on-preemption") == "stop" and arg("--recovery-policy") == "fail"
            sec, = json.loads(arg("--secondary-disks"))
            boot = arg("--boot-disk-existing-disk-id")
            policy = arg("--spot-pricing-policy-id")
            assert sec["device_id"] == "muse6data" and sec["existing_disk"]["id"] in db["disk"] and boot in db["disk"]
            assert policy in db["pricing-policy"]
            cfg = json.loads(arg("--cloud-init-user-data").removeprefix("#cloud-config\n"))
            assert cfg["users"][0]["name"] == "okc" and "/dev/disk/by-id/virtio-muse6data" in cfg["runcmd"][1][2]
            spec = dict(resources=dict(platform="gpu-h200-sxm",preset="8gpu-128vcpu-1600gb"),
                        preemptible=dict(on_preemption="STOP"),recovery_policy="FAIL",spot_pricing_policy=dict(id=policy),
                        boot_disk=dict(existing_disk=dict(id=boot)),secondary_disks=[sec])
        table[rid] = dict(name=arg("--name"),spec=spec)
        dbfile.write_text(json.dumps(db))
        if (folder/"lose-create-reply").exists() and kind=="instance":
            sys.exit(3)
        return row(rid)
    if action == "delete":
        rid = arg("--id")
        assert rid in table and "--async" in rest
        assert kind=="instance" or not db["instance"]
        del table[rid]
        dbfile.write_text(json.dumps(db))
        return {}
    raise AssertionError("unplanned provider API")


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[0]).resolve().parent,sys.argv[1:])))

