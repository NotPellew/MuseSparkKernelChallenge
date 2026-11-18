#!/usr/bin/python3 -B
"""Offline Nebius transport fixture. The PC systemd timer and stop worker are real."""
import json
import os
from pathlib import Path
import sys
import time
import uuid

from provider_fields import MAX_BID, PLATFORM, PRESET, capacity, public_address, quote

def write(path, obj):
    path.write_text(json.dumps(obj))


def init(folder, stopped=False):
    folder.mkdir(mode=0o700)
    folder.joinpath("nebius").symlink_to(Path(__file__).resolve())
    suffix = uuid.uuid4().hex[:16]
    ids = {"instance":"computeinstance-fixture","boot_disk":"computedisk-fixture-boot",
           "data_disk":"computedisk-fixture-data","pricing_policy":"pricingpolicy-fixture"}
    names = {k:"fixture-"+k for k in ids}
    owned = dict(ids=ids,names=names,project="project-fixture",tenant="tenant-fixture",attempted=list(ids),
                 provision_profile="dryprovision",control_profile="drycontrol",cli=str(folder/"nebius"),
                 unit="muse6b-"+suffix+"-stop")
    write(folder/"owned.json",owned)
    now = int(time.time())
    release = dict(instance_id=ids["instance"],packet_md5="a"*32,start_request_epoch=now,stop_fuse_epoch=now+6,
                   deadline_epoch=now+45)
    if not stopped:
        write(folder/"release.pending",release)
    write(folder/"cloud.json",dict(ids=ids,state="STOPPED" if stopped else "RUNNING"))
    return


def stub(folder, args):
    owner = json.loads((folder/"owned.json").read_text())
    cloud = json.loads((folder/"cloud.json").read_text())
    assert args[:2] in (["--profile","dryprovision"],["--profile","drycontrol"])
    group, kind, action, *rest = args[args.index("--format")+2:]
    with (folder/"calls").open("a") as f:
        print(int(time.time()),group,kind,action,file=f)
    if (group,kind,action)==("iam","project","get"):
        return {"spec":{"region":"eu-north1"}}
    if (group,kind,action)==("capacity","resource-advice","list"):
        return {"items":[dict(spec=dict(region="eu-north1",compute_instance=dict(platform=PLATFORM,preset=dict(name=PRESET))),
                          status=dict(preemptible=dict(data_state="DATA_STATE_FRESH",available=1,
                                            availability_level="AVAILABILITY_LEVEL_MEDIUM")))]}
    if (group,kind,action)==("billing","v1alpha1","spot-price"):
        return {"items":[dict(region="eu-north1",compute_instance=dict(platform=PLATFORM),
                         price=dict(value="2.0",currency="USD",unit_title="GPU hour"))]}
    members = {"instance":("instance",),"disk":("data_disk","boot_disk"),"pricing-policy":("pricing_policy",)}[kind]
    def entry(key):
        return dict(metadata=dict(id=owner["ids"][key],name=owner["names"][key],parent_id=owner["project"]),
                    status=dict(state=cloud["state"]))
    if action=="list":
        return dict(items=[entry(key) for key in members if key in cloud["ids"]])
    rid = rest[rest.index("--id")+1]
    key = next(k for k in members if cloud["ids"].get(k)==rid)
    if action=="get":
        # One stale STOPPED observation from an uncertain start, followed by the real RUNNING state.
        if key=="instance" and (folder/"stale-start").exists() and (folder/"start.dispatched").exists() and not (folder/"stale-seen").exists():
            (folder/"stale-seen").touch()
            row = entry(key)
            row["status"]["state"] = "STOPPED"
            return row
        row=entry(key)
        if key=="pricing_policy":
            row["spec"]={"compute_instance_spec":{"v1":{"platform":PLATFORM}},
                         "pricing":{"max_price_v1":{"max_price":str(MAX_BID)}}}
        if key=="instance":
            ids=owner["ids"]
            row["spec"]=dict(resources=dict(platform=PLATFORM,preset=PRESET),recovery_policy="FAIL",
                     spot_pricing_policy=dict(id=ids["pricing_policy"]),preemptible=dict(on_preemption="STOP"),
                     boot_disk=dict(existing_disk=dict(id=ids["boot_disk"])),
                     secondary_disks=[dict(existing_disk=dict(id=ids["data_disk"]),device_id="muse6data")])
            row["status"]["network_interfaces"]=[{"public_ip_address":{"address":"8.8.8.8/32"}}]
        return row
    if action=="start":
        assert (folder/"fuse.txt").is_file() and (folder/"release.json").is_file()
        assert cloud["state"]=="STOPPED"
        cloud["state"]="RUNNING"
    elif action=="stop":
        assert key=="instance" and cloud["state"]=="RUNNING"
        cloud["state"]="STOPPED"
    elif action=="delete":
        assert (folder/"stop.json").is_file() and cloud["state"]=="STOPPED"
        if (folder/"fuse.intent").exists():
            directory = Path.home() / ".config/systemd/user"
            for suffix, target in (("timer","timers.target"),("service","default.target")):
                name = owner["unit"] + "." + suffix
                assert not os.path.lexists(directory / name)
                assert not os.path.lexists(directory / (target + ".wants") / name)
        assert key=="instance" or "instance" not in cloud["ids"]
        del cloud["ids"][key]
    else:
        raise ValueError("unknown fixture operation")
    write(folder/"cloud.json",cloud)
    if action == "start" and ((folder/"lose-start-reply").exists() or (folder/"stale-start").exists()):
        sys.exit(3)
    return {}


def check(folder, early=False):
    o=json.loads((folder/"owned.json").read_text())
    r=json.loads((folder/"release.json").read_text())
    s=json.loads((folder/"stop.json").read_text())
    c=json.loads((folder/"cleanup.json").read_text())
    assert s["state"]=="STOPPED" and (r["start_request_epoch"] if early else r["stop_fuse_epoch"]) <= s["stopped_confirmed_epoch"] <= r["deadline_epoch"]
    assert c["absent"]==o["ids"] and c["fuse_disarmed_before_delete"] is True
    assert c["deleted_confirmed_epoch"] <= c["cleanup_deadline_epoch"]
    assert json.loads((folder/"cloud.json").read_text()) == {"ids":{},"state":"STOPPED"}
    calls=[x.split() for x in (folder/"calls").read_text().splitlines()]
    assert [x[2] for x in calls if x[3]=="delete"] == ["instance","disk","disk","pricing-policy"]
    assert sum(x[3]=="stop" for x in calls)==1 and sum(x[3]=="start" for x in calls)==int(early)
    assert public_address({"status":{"state":"RUNNING","network_interfaces":[{"ip_address":{"address":"10.0.1.2/32"},
               "public_ip_address":{"address":"8.8.8.8/32"}}]}})=="8.8.8.8"
    row = dict(region="eu-north1",compute_instance=dict(platform=PLATFORM),
               price=dict(value="2.0",currency="USD",unit_title="GPU hour"))
    assert quote(dict(items=[row]))=="2.0"
    row["price"]["value"]="3.0"
    try: quote(dict(items=[row]))
    except ValueError: pass
    else: raise AssertionError("high price accepted")
    print("PASS real PC user timer read back and fired, provider transport dry-run, STOPPED read back, timer disarmed,"
          " instance + 2 disks + policy deleted/absent",s["stopped_confirmed_epoch"],c["deleted_confirmed_epoch"])


if __name__=="__main__":
    if Path(sys.argv[0]).name=="nebius":
        print(json.dumps(stub(Path(sys.argv[0]).parent,sys.argv[1:])))
    else:
        {"init":init, "check":check, "stopped":lambda p:init(p,True), "early":lambda p:check(p,True)}[sys.argv[1]](Path(sys.argv[2]))

