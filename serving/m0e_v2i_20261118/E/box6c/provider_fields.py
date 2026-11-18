"""Filter provider replies to the public fields used for the release decision."""
from decimal import Decimal
import ipaddress

PLATFORM = "gpu-h200-sxm"
PRESET = "8gpu-128vcpu-1600gb"
REGION = "eu-north1"
MAX_BID = Decimal("2.140")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def capacity(reply):
    for row in reply["items"]:
        spec = row["spec"]
        shape = spec.get("compute_instance", {})
        spot = row["status"].get("preemptible", {})
        if (spec.get("region") == REGION and shape.get("platform") == PLATFORM
                and shape.get("preset", {}).get("name") == PRESET
                and spot.get("data_state") == "DATA_STATE_FRESH"
                and int(spot.get("available", 0)) >= 1
                and spot.get("availability_level") in ("AVAILABILITY_LEVEL_HIGH", "AVAILABILITY_LEVEL_MEDIUM")):
            return
    raise ValueError("fresh spot capacity unavailable for exact preset")


def quote(reply):
    rows = [row["price"] for row in reply["items"] if row.get("region") == REGION
            and row.get("compute_instance", {}).get("platform") == PLATFORM]
    require(len(rows) == 1, "spot quote ambiguous or missing")
    price = Decimal(rows[0]["value"])
    require(rows[0]["currency"].lower() == "usd" and rows[0]["unit_title"] == "GPU hour"
            and price.is_finite() and 0 < price <= MAX_BID < 3, "outside capped USD/GPU-hour quote")
    return str(price)


def instance(row, owned):
    ids = owned["ids"]
    spec = row["spec"]
    require(row["metadata"]["parent_id"] == owned["project"] and row["metadata"]["id"] == ids["instance"]
            and row["metadata"]["name"] == owned["names"]["instance"], "wrong instance identity")
    require(spec["resources"]["platform"] == PLATFORM and spec["resources"]["preset"] == PRESET,
            "wrong instance shape")
    require(spec["recovery_policy"].upper() == "FAIL" and spec["preemptible"]["on_preemption"].upper() == "STOP"
            and spec["spot_pricing_policy"]["id"] == ids["pricing_policy"], "wrong recovery/preemption/bid")
    require(spec["boot_disk"]["existing_disk"]["id"] == ids["boot_disk"]
            and len(spec["secondary_disks"]) == 1
            and spec["secondary_disks"][0]["existing_disk"]["id"] == ids["data_disk"]
            and spec["secondary_disks"][0]["device_id"] == "muse6data", "wrong attached disks")
    return row["status"]["state"].upper()


def public_address(row):
    if row["status"]["state"].upper() != "RUNNING":
        return "-"
    nics = row["status"].get("network_interfaces", [])
    require(len(nics) <= 1, "unexpected NIC count")
    if not nics:
        return "-"
    value = nics[0].get("public_ip_address", {}).get("address")
    if not value:
        return "-"
    ip = ipaddress.ip_interface(value).ip
    require(ip.version == 4 and ip.is_global, "provider did not return public IPv4")
    return str(ip)
