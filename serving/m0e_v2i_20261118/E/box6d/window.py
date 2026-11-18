"""All UTC epochs are anchored before the only start, including provisioning time."""
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import sys
import time

from setup import require


def epochs(release, maximum):
    bid = Decimal(str(maximum))
    require(bid.is_finite() and 0 < bid < 3, "spot maximum must be strictly under three")
    deadline = release + min(2100, int(Decimal(4500) / bid))
    return deadline - 600, deadline - 300, deadline


def window(receipt, now):
    release = receipt["start_request_epoch"]
    require(type(release) is int and release > 0, "release epoch")
    body, fuse, deadline = epochs(release, receipt["provider_max_usd_per_gpu_hour"])
    expected = dict(body_end_epoch=body, stop_fuse_epoch=fuse, deadline_epoch=deadline)
    require(all(type(receipt[k]) is int and receipt[k]==v for k,v in expected.items()), "incorrect epoch bounds")
    require(release <= now < body, "outside body window")
    price = Decimal(str(receipt["usd_per_gpu_hour"]))
    require(price.is_finite() and 0 < price <= Decimal(str(receipt["provider_max_usd_per_gpu_hour"])), "spot quote")
    require(type(receipt["quote_epoch"]) is int and 0<=release-receipt["quote_epoch"]<=60, "stale quote")
    require(receipt["region"]=="eu-north1" and receipt["gpu_count"]==8 and
            all(receipt[k] is True for k in ("one_start_per_hour_checked","independent_fuse_read_back","bounded_idle_setting_verified","pc_fuse_tested")), "operator release evidence")
    require(re.fullmatch(r"[a-zA-Z0-9_-]+",receipt["instance_id"]) and
            re.fullmatch(r"[0-9a-f]{32}",receipt["packet_md5"]), "instance or packet receipt")
    return body-now


if __name__=="__main__":
    if sys.argv[1]=="epochs":
        print(*epochs(int(sys.argv[2]),sys.argv[3]))
    else:
        print(window(json.loads(Path(sys.argv[1]).read_bytes()),math.ceil(time.time())))

