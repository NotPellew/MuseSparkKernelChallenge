"""PC-only provider operations. Persist only resource IDs and filtered evidence."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

from provider_fields import MAX_BID, PLATFORM, PRESET, REGION, capacity, instance, public_address, quote, require

GROUPS = {"instance": ["compute", "instance"], "boot_disk": ["compute", "disk"],
          "data_disk": ["compute", "disk"], "pricing_policy": ["billing", "pricing-policy"]}
PINNED_BOOT = "computeimage-e00jhg7b67qwxawyqa"
BOX = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_name(path.name + ".tmp-" + uuid4().hex)
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def call(owned, args, *, provision=False, seconds=20, output=True):
    profile = owned["provision_profile" if provision else "control_profile"]
    cmd = [owned["cli"], "--profile", profile, "--timeout", f"{seconds}s", "--retries", "1",
           "--format", "json", *args]
    # A create response may contain cloud-init. Log only the operation name, never provider output.
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=seconds + 3)
    except subprocess.TimeoutExpired:
        raise RuntimeError("provider RPC timed out: " + " ".join(args[:3])) from None
    require(proc.returncode == 0, "provider RPC failed: " + " ".join(args[:3]))
    return json.loads(proc.stdout) if output else None


def allocated(owned, kind):
    reply = call(owned, GROUPS[kind] + ["list", "--parent-id", owned["project"], "--all"], provision=True)
    items = reply["items"]
    require(isinstance(items, list) and not reply.get("next_page_token"), "incomplete provider inventory")
    rows = [row["metadata"] for row in items if row["metadata"]["name"] == owned["names"][kind]]
    require(len(rows) <= 1, "ambiguous named resource")
    if not rows:
        require(all(r["metadata"]["id"] != owned["ids"].get(kind) for r in items), "recorded ID under another name")
        return None
    row = rows[0]
    require(row["parent_id"] == owned["project"] and re.fullmatch("[a-zA-Z0-9_-]+", row["id"]),
            "resource parent/ID mismatch")
    if kind in owned["ids"]:
        require(row["id"] == owned["ids"][kind], "same name is now owned by another ID")
    return row["id"]


def create(owned, folder, kind, args):
    require(allocated(owned, kind) is None, "resource name collision")
    owned["attempted"].append(kind)
    save(folder / "owned.json", owned)
    row = call(owned, GROUPS[kind] + ["create", "--parent-id", owned["project"], "--name",
               owned["names"][kind], *args], provision=True, seconds=180)
    rid = row["metadata"]["id"]
    require(allocated(owned, kind) == rid, "create ID/name not confirmed")
    owned["ids"][kind] = rid
    save(folder / "owned.json", owned)
    return rid


def provision(folder):
    prefix = "muse6b-" + uuid4().hex[:16]
    names = {k: prefix + {"instance":"", "boot_disk":"-boot", "data_disk":"-data", "pricing_policy":"-bid"}[k]
             for k in GROUPS}
    owned = dict(cli=str(Path(os.getenv("NEBIUS", "/home/yannic/.nebius/bin/nebius")).resolve(strict=True)),
                 project=os.environ["PROJECT"], subnet=os.environ["SUBNET"], tenant=os.environ["TENANT"],
                 provision_profile=os.environ["PROVISION_PROFILE"], control_profile=os.environ["CONTROL_PROFILE"],
                 names=names, ids={}, attempted=[], unit=prefix + "-stop")
    require(all(re.fullmatch("[A-Za-z0-9_.-]+", owned[k]) for k in
                ("project", "subnet", "tenant", "provision_profile", "control_profile")), "bad project/profile")
    ssh = Path(os.getenv("SSH_KEY", "/home/yannic/.ssh/okc_h200"))
    # Only the PUBLIC key enters cloud-init. Accept the two OpenSSH public fields; discard its comment.
    pub = Path(str(ssh) + ".pub").read_text().split()
    require(len(pub) >= 2 and re.fullmatch(r"(?:ssh-|ecdsa-sha2-)[\w-]+", pub[0])
            and re.fullmatch(r"[A-Za-z0-9+/=]+", pub[1]), "malformed public SSH key")
    pubkey = " ".join(pub[:2])
    bootstrap = {"users":[{"name":"okc","sudo":"ALL=(ALL) NOPASSWD:ALL","shell":"/bin/bash",
                           "ssh_authorized_keys":[pubkey]}],
                 "runcmd":[["udevadm","settle","--timeout=90"], ["sh","-ec",
                      "d=/dev/disk/by-id/virtio-muse6data; test -b \"$d\"; "
                      "if ! blkid -p \"$d\" >/dev/null; then mkfs.ext4 -m0 -F \"$d\"; fi; "
                      "mkdir -p /mnt/muse6; mount \"$d\" /mnt/muse6; "
                      "chown okc:okc /mnt/muse6; chmod 0750 /mnt/muse6"]]}
    require(call(owned, ["iam", "project", "get", "--id", owned["project"]])["spec"]["region"] == REGION,
            "project region")
    folder.mkdir(mode=0o700)
    save(folder / "owned.json", owned)
    policy = create(owned, folder, "pricing_policy", ["--compute-instance-spec-v1-platform", PLATFORM,
                    "--pricing-max-price-v1-max-price", str(MAX_BID)])
    boot = create(owned, folder, "boot_disk", ["--type", "network_ssd", "--size-gibibytes", "500",
                  "--source-image-id", PINNED_BOOT])
    data = create(owned, folder, "data_disk", ["--type", "network_ssd", "--size-gibibytes", "250"])
    secondary = [{"device_id": "muse6data", "attach_mode": "read_write", "existing_disk": {"id": data}}]
    nics = [{"name": "eth0", "subnet_id": owned["subnet"], "ip_address": {}, "public_ip_address": {"static": False}}]
    vm = create(owned, folder, "instance", ["--stopped=true", "--resources-platform", PLATFORM,
                "--resources-preset", PRESET, "--boot-disk-existing-disk-id", boot, "--boot-disk-attach-mode",
                "read_write", "--secondary-disks", json.dumps(secondary), "--network-interfaces", json.dumps(nics),
                "--recovery-policy", "fail", "--preemptible-on-preemption", "stop", "--reservation-policy-policy",
                "forbid", "--spot-pricing-policy-id", policy, "--cloud-init-user-data", "#cloud-config\n" + json.dumps(bootstrap)])
    require(instance(call(owned, ["compute","instance","get","--id", vm]), owned) == "STOPPED", "initial state")
    print("STOPPED, fresh instance, disks and dedicated policy recorded")


def validate(owned):
    require(set(owned["ids"]) == set(GROUPS), "incomplete provisioning receipt")
    for kind, rid in owned["ids"].items():
        require(allocated(owned, kind) == rid, "missing owned " + kind)
    require(call(owned, ["iam","project","get","--id",owned["project"]])["spec"]["region"] == REGION, "project region")
    row = call(owned, ["compute","instance","get","--id",owned["ids"]["instance"]])
    require(instance(row, owned) == "STOPPED", "initial release state")
    policy = call(owned, ["billing","pricing-policy","get","--id",owned["ids"]["pricing_policy"]])
    require(policy["metadata"]["parent_id"] == owned["project"]
            and policy["spec"]["compute_instance_spec"]["v1"]["platform"] == PLATFORM
            and str(policy["spec"]["pricing"]["max_price_v1"]["max_price"]).rstrip("0").rstrip(".") == "2.14", "bid")
    capacity(call(owned, ["capacity","resource-advice","list","--parent-id",owned["tenant"],"--all"]))


def release(folder, seal):
    from window import epochs
    owned = read(folder / "owned.json")
    validate(owned)
    quoted = int(time.time())
    price = quote(call(owned, ["billing","v1alpha1","spot-price","list"]))
    r = int(time.time()) + 15
    b,f,d = epochs(r, MAX_BID)
    row = dict(start_request_epoch=r,body_end_epoch=b,stop_fuse_epoch=f,deadline_epoch=d,quote_epoch=quoted,
               usd_per_gpu_hour=price,provider_max_usd_per_gpu_hour=str(MAX_BID),instance_id=owned["ids"]["instance"],
               packet_md5=seal,gpu_count=8,region=REGION,one_start_per_hour_checked=True,
               independent_fuse_read_back=True,pc_fuse_tested=True,bounded_idle_setting_verified=True)
    # Published only after the independent timer read-back and pre-start checks.
    save(folder / "release.pending", row)
    print(r, b, f, d, owned["unit"])


def delete_owned(owned, folder, kind, before_delete=None):
    rid = allocated(owned, kind)
    if rid:
        # Recovery for a partially completed synchronous create under this invocation's fresh UUID name.
        owned["ids"][kind] = rid
        save(folder / "owned.json", owned)
        if before_delete:
            before_delete(rid)
        call(owned, GROUPS[kind] + ["delete", "--id", rid, "--async"], provision=True, output=False)
        for _ in range(30):
            if allocated(owned, kind) is None:
                return
            time.sleep(1)
        raise RuntimeError("resource deletion not confirmed: " + kind)


def remove_fuse(unit):
    ctl = ["systemctl", "--user"]
    directory = Path.home() / ".config/systemd/user"
    for suffix in ("timer", "service"):
        name = unit + "." + suffix
        path = directory / name
        if path.exists():
            subprocess.run([*ctl, "disable", "--now", name], check=True)
            path.unlink()
    subprocess.run([*ctl, "daemon-reload"], check=True)
    for suffix, target in (("timer", "timers.target"), ("service", "default.target")):
        name = unit + "." + suffix
        state = subprocess.check_output([*ctl, "show", name, "-p", "LoadState", "-p", "ActiveState",
                                         "-p", "FragmentPath"], text=True)
        enabled = subprocess.run([*ctl, "is-enabled", name], capture_output=True, text=True)
        require(set(state.splitlines()) == {"LoadState=not-found", "ActiveState=inactive", "FragmentPath="}
                and enabled.returncode != 0 and enabled.stdout.strip() == "not-found"
                and not os.path.lexists(directory / name)
                and not os.path.lexists(directory / (target + ".wants") / name), "stop fuse still installed")


def close(folder, unstarted=False):
    with (folder / "close.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "cleanup.json").is_file():
            return
        owned = read(folder / "owned.json")
        rel_path = folder / "release.json"
        if unstarted:
            require(not rel_path.exists() and not (folder/"start.claimed").exists(), "already released")
        rel = read(rel_path) if rel_path.exists() else None
        # Stop through the control profile even if the provisioning/list API is unavailable.
        vm = owned["ids"].get("instance")
        if vm is None and "instance" in owned["attempted"]:
            vm = allocated(owned, "instance")
        stopfile = folder / "stop.json"
        def confirm_stopped(rid):
            # A queued Start may publish RUNNING after an earlier STOPPED response.
            # Revalidate on service retry and immediately before sending Delete.
            changed = False
            while True:
                row = call(owned, ["compute","instance","get","--id",rid])
                state = row["status"]["state"].upper()
                require(row["metadata"]["id"] == rid and row["metadata"]["parent_id"] == owned["project"], "stop identity")
                if state == "STOPPED" and not row["status"].get("reconciling", False):
                    break
                if unstarted and state != "STOPPED":
                    raise ValueError("unexpected live instance during pre-start cleanup")
                if state not in ("STOPPING","STOPPED"):
                    changed = True
                    call(owned, ["compute","instance","stop","--id",rid,"--async"], output=False)
                time.sleep(2)
            if changed or not stopfile.exists():
                save(stopfile, dict(instance_id=rid,start_request_epoch=rel["start_request_epoch"] if rel else None,
                     stopped_confirmed_epoch=int(time.time()),deadline_epoch=rel["deadline_epoch"] if rel else None,
                     state="STOPPED",seal=rel["packet_md5"] if rel else None))

        if vm and (not stopfile.exists() or allocated(owned, "instance") is not None):
            confirm_stopped(vm)
        if rel:
            require(stopfile.exists(), "missing provider STOPPED proof")
        if (folder / "fuse.intent").exists():
            unit = owned["unit"]
            require(re.fullmatch(r"muse6b-[0-9a-f]{16}-stop", unit), "invalid stop unit name")
            if os.environ.get("MUSE6_FUSE_SERVICE") == unit + ".service":
                # STOPPED is durable. Finish outside the service that must itself be stopped before Delete.
                subprocess.run(["systemd-run", "--user", "--no-block", "--collect", "--unit", unit + "-dispose",
                                "--property=Restart=on-failure", "--property=RestartSec=2s",
                                "--property=StartLimitIntervalSec=0", "/bin/bash", str(BOX / "provider-stop.sh"),
                                str(folder)], check=True)
                return
            remove_fuse(unit)
        for kind in ("instance", "data_disk", "boot_disk", "pricing_policy"):
            if kind in owned["attempted"]:
                delete_owned(owned, folder, kind, confirm_stopped if kind == "instance" else None)
        for kind in owned["attempted"]:
            require(allocated(owned, kind) is None, "resource still present: " + kind)
        confirmed = int(time.time())
        stopped = read(stopfile)["stopped_confirmed_epoch"] if stopfile.exists() else confirmed
        save(folder / "cleanup.json", dict(instance_id=owned["ids"].get("instance"),absent=owned["ids"],
             stopped_confirmed_epoch=stopped,cleanup_deadline_epoch=stopped+300,deleted_confirmed_epoch=confirmed,
             fuse_disarmed_before_delete=True,seal=rel["packet_md5"] if rel else None))
        print("STOPPED and fresh resources confirmed absent", flush=True)


def main():
    mode, directory, *args = sys.argv[1:]
    folder = Path(directory)
    require(folder.is_absolute(), "control path must be absolute")
    if mode == "provision":
        provision(folder)
    elif mode == "release":
        release(folder, args[0])
    elif mode in ("close","abandon"):
        close(folder, unstarted=mode == "abandon")
    else:
        owned = read(folder/"owned.json")
        vm = owned["ids"]["instance"]
        if mode == "probe-stop":
            # Same PC service manager, executable and CLI profile as the fuse. Read-only.
            row = call(owned, ["compute","instance","get","--id",vm])
            require(instance(row, owned) == "STOPPED", "fuse identity cannot see fresh stopped instance")
            save(folder/"stop-probe.json",dict(instance_id=vm,state="STOPPED",epoch=int(time.time())))
        elif mode == "address":
            print(public_address(call(owned, ["compute","instance","get","--id",vm])))
        elif mode == "start":
            # Synchronous transport failure consumes this claim as well. No VM-start retry.
            require((folder/"release.json").exists() and (folder/"start.claimed").exists(), "missing start claim")
            receipt = read(folder / "release.json")
            now = int(time.time())
            require(receipt["instance_id"] == vm and receipt["start_request_epoch"] <= now <= receipt["start_request_epoch"] + 2,
                    "outside one-start dispatch window")
            with (folder/"start.dispatched").open("x") as claim:
                claim.write(str(now) + "\n")
            call(owned, ["compute","instance","start","--id",vm,"--async"], output=False)
        else:
            raise ValueError("unknown control operation")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        # Never echo provider payloads (including cloud-init) or CLI command arguments.
        msg = str(exc) if type(exc) in (ValueError, RuntimeError) and len(str(exc)) < 160 else type(exc).__name__
        print("CONTROL FAILED:", msg, file=sys.stderr)
        sys.exit(2)
