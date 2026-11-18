"""Validate T3's non-secret pre-start receipt, independent fuse and price bounds."""
from decimal import Decimal
import json
from pathlib import Path
import sys
import time

from setup import require

def window(r,now):
    start,deadline,fuse=(r[k] for k in ('start_request_epoch','deadline_epoch','stop_fuse_epoch'))
    price=Decimal(str(r['usd_per_gpu_hour']))
    require(all(type(v) is int for v in (start,deadline,fuse)) and 0<deadline-start<=7200 and
            start <= now < deadline-600 and fuse==deadline-300,'expired or oversized 8-GPU window')
    require(price.is_finite() and 0<price<=Decimal(str(r['provider_max_usd_per_gpu_hour']))<3 and 0<=start-r['quote_epoch']<=60,'fresh spot price strictly below $3')
    require(r['gpu_count']==8 and r['one_start_per_hour_checked'] is True and
            r['independent_fuse_read_back'] is True and r['bounded_idle_setting_verified'] is True,
            'operator receipt incomplete')
    return deadline-600-now

if __name__=='__main__':print(window(json.loads(Path(sys.argv[1]).read_text()),int(time.time())))
