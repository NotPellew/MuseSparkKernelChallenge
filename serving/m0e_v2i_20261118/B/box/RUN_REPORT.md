# v2i-B vs A H200 batch run

Written 2026-11-18T02:27:02Z. One authorized release, one VM start attempt, and one host-entry invocation. No retry, scorer rerun, git command or okc command. The sealed job printed `MOEB VERDICT ADVANCE`; the job and host-entry result are `0`.

**Identity and admission.** SEAL `bbfa2a9accfe7af5776f0ead19497d2c`; B patch `8f97133774f5acf97cd6e2a034392291`; A/C patch `fcaab758fcb8a0f8a6a2bd56aabc2bee`. Both requested checks exited 0; the slice check printed `SLICES 11 914373632`. The prior start request was outside the one-hour interval, and the project VM inventory contained only the stopped H200 VM. The results, gate and batch directories were absent before release. The exact proposed HOLD queue line was appended once. Job: `0881-nw-m0eb2-rank-prefill`. All 32 sealed inputs still match SEALED.md5 after the run.

**Time and budget (UTC).** Local start request: `2026-11-18T01:41:14.735197+00:00`. Provider Start Instance created `2026-11-18T01:41:14.888740Z`, finished `2026-11-18T01:42:09.007122Z`. Stop requested `2026-11-18T02:22:13.630797Z`; provider stop finished `2026-11-18T02:22:55.561341Z`. Persisted independent STOPPED confirmation: `2026-11-18T02:25:05Z`; another provider read at `2026-11-18T02:25:26Z` confirmed STOPPED. Start-request to provider stop completion: **41.680436 GPU-min**, an elapsed upper bound, not a provider billing measurement. The deliberately more conservative start-request to persisted STOPPED read bound is **43.837747 GPU-min**. This is the first batch under the 120 GPU-min aggregate allowance; this batch's cap was 90 GPU-min. Provider history has exactly one Start Instance and one Stop Instance for this run.

**Fresh price gate.** The quote was read immediately before release, less than two seconds before the local start request:

```json
{
  "observed_utc": "2026-11-18T01:41:13Z",
  "region": "eu-north1",
  "price": {
    "value": "1.88",
    "currency": "usd",
    "unit_title": "GPU hour"
  },
  "pass": true
}
```

**Deadlines and independent fuse.** Deadline epoch `1794971473` was computed immediately before release (03:11:13 UTC). The independent user-systemd timer `m0eb2-stop-20261118t013937z.timer` was armed and read back active before release, for 03:06:13 UTC (85 minutes after the pre-release epoch); its stop/status service was bounded to 180 seconds, providing a stop attempt and confirmation window before 88 minutes. It ran independently of the batch watcher and SSH. It did not fire. It was disarmed only after the persisted STOPPED confirmation, at `2026-11-18T02:25:06Z`, with stop rc 0 and final state `inactive`. Arm/readback receipts: `h200/results/m0eb2_ops_20261118T013937Z/fuse_*`; deadline receipt: `deadlines.json`.

**Results and cleanup.** Results are `h200/results/m0eb2_20261118_measure/`; operator receipts are `h200/results/m0eb2_ops_20261118T013937Z/`. The worker ended `===== 0881-nw-m0eb2-rank-prefill end 2026-11-18T02:21:37Z rc=0`. The gate's `done` contains `0`. The sealed host EXIT trap removes its container, resets SM clocks with `nvidia-smi -i 0 -rgc`, and removes its scratch; any failed cleanup command changes its result to 3 (`host.sh:17-31`). Result 0 therefore records successful cleanup command returns. Clock-reset output is redirected to /dev/null: no independent post-reset clock value was recorded. The read-only observer independently verified no `m0eb-` container or `/var/tmp/m0eb.*` directory remained:

```json
{
  "checked_utc": "2026-11-18T02:21:37Z",
  "gate_done": "0",
  "docker_query_rc": 0,
  "remaining_m0eb_containers": [],
  "remaining_m0eb_scratch_dirs": [],
  "containers_and_scratch_absent": true,
  "clock_reset_log_lines": [],
  "scope": "All m0eb- containers and /var/tmp/m0eb.* directories; no removals/signals/clock changes performed"
}
```

The watcher fetched the complete results on its first attempt and then requested the stop:

```text
2026-11-18T02:22:06+00:00 job 0881-nw-m0eb2-rank-prefill rc=0
2026-11-18T02:22:07+00:00 skip h200/results/m0eb2_20261118_batch (not on the box)
2026-11-18T02:22:13+00:00 fetch try 1: rsync rc=0, logs complete
waiting for operation "computeoperation-e00ydqzm6k7xc6ke2y" over resource "computeinstance-e00vwce8ptjwj23dad" to complete
vmctl: stop requested; log /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/vmctl.log
2026-11-18T02:22:56+00:00 vmctl stop rc=0
```

Provider operation receipt:

```json
[
  {
    "id": "computeoperation-e00ydqzm6k7xc6ke2y",
    "description": "Stop Instance",
    "created_at": "2026-11-18T02:22:13.630797Z",
    "finished_at": "2026-11-18T02:22:55.561341Z",
    "status": {},
    "resource_id": "computeinstance-e00vwce8ptjwj23dad"
  },
  {
    "id": "computeoperation-e00gd7fr2r8abcgqxw",
    "description": "Start Instance",
    "created_at": "2026-11-18T01:41:14.888740Z",
    "finished_at": "2026-11-18T01:42:09.007122Z",
    "status": {},
    "resource_id": "computeinstance-e00vwce8ptjwj23dad"
  }
]
```

Final provider state (only safe whitelisted fields retained):

```json
{
  "observed_utc": "2026-11-18T02:25:26Z",
  "id": "computeinstance-e00vwce8ptjwj23dad",
  "state": "STOPPED",
  "stopped": true,
  "recovery_policy": "FAIL",
  "reservation_policy": {
    "policy": "FORBID"
  }
}
```

Final hold/fuse receipt:

```json
{
  "STOPPED_confirmed_utc": "2026-11-18T02:25:05Z",
  "vmctl_rc": 0,
  "vmctl_status": "state STOPPED  started-today 0.68 h (cap 24 h)",
  "HOLD_START_restored_byte_identical": true,
  "WANT_BOX_absent": true,
  "fuse_disarmed_utc": "2026-11-18T02:25:06Z",
  "fuse_stop_rc": 0,
  "fuse_active_rc": 4,
  "fuse_state": "inactive",
  "fuse_fired": false,
  "fuse_fire_evidence": "external_stop.log and fuse_STOPPED absent"
}
```

HOLD_START is restored byte-identical to its original bytes; WANT_BOX is absent. The final local measurement directory contains the unmodified decision, all block/process/clock reports, soak evidence, four nsys reports and SQLite traces, and generated per-operation CSV and SVG files. No remote measurement, test, probe or scorer was rerun.

**Unusual output, as written.** During production `remote_dev up`, its default 1980 MHz setup clock check failed (the release retained its warning). The sealed request has `CLOCK_GROUPS=()`; this check was not this batch's admission clock gate. The batch's sealed host selects a supported SM clock at or below 1320 MHz and the scorer checks its measurement/profile clocks. Its decision below is reproduced unchanged; no override or rescoring was applied. Setup log: `h200/results/up_logs/up_20261118T014309Z.log`.

```text
[clock_gate] CLOCK_GATE FAIL 2026-11-18T01:49:19Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830
[clock_gate] VERDICT: FAIL
[clock_gate] CLOCK_GATE FAIL 2026-11-18T01:49:30Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830
[clock_gate] VERDICT: FAIL
[remote_dev 01:49:30] WARN clock gate rc=3: CLOCK_GATE FAIL 2026-11-18T01:49:30Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 (absolute timings are not judge-comparable)
```

**decision.json, verbatim.** SHA-256 `ee35d394d0af840affb77a42a7af40a1c495fb91f600a0546eeee94026f2e5c9`. Source `h200/results/m0eb2_20261118_measure/decision.json`.

```json
{
  "verdict": "ADVANCE",
  "numerical": [],
  "median_gain": {
    "8192-R": 1.3005320574566106,
    "8192-U": 1.30890540896526,
    "8192-S": 1.3443773878861347,
    "16384-R": 1.3249575327658556,
    "16384-U": 1.3253775866990671,
    "16384-S": 1.3598221184879629
  },
  "block_gains": {
    "8192-R": [
      1.29811999489949,
      1.3006666629927617,
      1.3029039109146328,
      1.3003974519204595,
      1.3065270963178364,
      1.2955410669967216
    ],
    "8192-U": [
      1.3071902097918415,
      1.3110342058283853,
      1.3090707206727417,
      1.3087400972577783,
      1.3124507989380148,
      1.3083008025759393
    ],
    "8192-S": [
      1.3421943922879578,
      1.346439863448185,
      1.3452833235719983,
      1.3447628897078374,
      1.343991886064432,
      1.3408103051140212
    ],
    "16384-R": [
      1.3244217251216153,
      1.3279673330688806,
      1.3255180194970129,
      1.3237471800982037,
      1.325493340410096,
      1.3217855900898727
    ],
    "16384-U": [
      1.324356956800979,
      1.3267979075670537,
      1.3259231599765406,
      1.325426729518659,
      1.3253284438794752,
      1.3224306867971047
    ],
    "16384-S": [
      1.3604386514852893,
      1.3607151282092085,
      1.3604669247513383,
      1.3584155998065968,
      1.353219605075348,
      1.3592055854906366
    ]
  },
  "aa_ratios": {
    "8192-R": [
      1.0019089130211345,
      1.0019595503347651,
      0.9969535071600747,
      1.0071902559587869,
      0.9964843557807348,
      0.9964863587028084
    ],
    "8192-U": [
      1.00195145495607,
      1.0006348375579017,
      0.999018154016246,
      1.0040579304024797,
      0.9985415231393133,
      0.9975597058059023
    ],
    "8192-S": [
      1.0020800174966822,
      0.9993950711631424,
      0.9977677896637591,
      1.0033889287835882,
      0.9965205223326317,
      0.9965830201424163
    ],
    "16384-R": [
      1.0021504941354018,
      1.002112672798783,
      0.9977779237494279,
      1.0026313462921523,
      0.9983885411632464,
      0.996864876743915
    ],
    "16384-U": [
      1.0018951179441344,
      1.0020050114473125,
      0.9993748553453382,
      1.003656528649453,
      0.9990453418033226,
      0.9972398369858736
    ],
    "16384-S": [
      1.002745755480334,
      1.0025699538118567,
      0.9980258366798124,
      1.0036925895571849,
      0.9964541020670938,
      0.9968709188721278
    ]
  },
  "transient_delta_bytes": 236808704,
  "details": [
    {
      "block": 0,
      "cell": "8192-R",
      "gain": 1.29811999489949,
      "graph_wall_us": {
        "A": 3328.914,
        "C": 3322.5715,
        "B": 2561.9674999999997
      },
      "graph_event_us": {
        "A": 3313.2799863815308,
        "C": 3306.496024131775,
        "B": 2547.119975090027
      },
      "eager_wall_us": {
        "A": 3284.9505,
        "C": 3276.1414999999997,
        "B": 2519.8285
      }
    },
    {
      "block": 0,
      "cell": "8192-U",
      "gain": 1.3071902097918415,
      "graph_wall_us": {
        "A": 3971.1875,
        "C": 3963.453,
        "B": 3034.997
      },
      "graph_event_us": {
        "A": 3955.392003059387,
        "C": 3947.200059890747,
        "B": 3019.8400020599365
      },
      "eager_wall_us": {
        "A": 3925.691,
        "C": 3916.0825000000004,
        "B": 2992.3865
      }
    },
    {
      "block": 0,
      "cell": "8192-S",
      "gain": 1.3421943922879578,
      "graph_wall_us": {
        "A": 5039.9865,
        "C": 5029.525,
        "B": 3751.1355
      },
      "graph_event_us": {
        "A": 5024.0161418914795,
        "C": 5013.055801391602,
        "B": 3735.9520196914673
      },
      "eager_wall_us": {
        "A": 4991.4385,
        "C": 5019.550499999999,
        "B": 3697.4125
      }
    },
    {
      "block": 0,
      "cell": "16384-R",
      "gain": 1.3244217251216153,
      "graph_wall_us": {
        "A": 5846.321,
        "C": 5833.7755,
        "B": 4409.5055
      },
      "graph_event_us": {
        "A": 5830.175876617432,
        "C": 5817.071914672852,
        "B": 4394.255876541138
      },
      "eager_wall_us": {
        "A": 5746.991,
        "C": 5760.531,
        "B": 4330.5985
      }
    },
    {
      "block": 0,
      "cell": "16384-U",
      "gain": 1.324356956800979,
      "graph_wall_us": {
        "A": 7400.61,
        "C": 7386.6115,
        "B": 5582.7905
      },
      "graph_event_us": {
        "A": 7384.495973587036,
        "C": 7370.191812515259,
        "B": 5567.327976226807
      },
      "eager_wall_us": {
        "A": 7318.8255,
        "C": 7329.476,
        "B": 5513.6720000000005
      }
    },
    {
      "block": 0,
      "cell": "16384-S",
      "gain": 1.3604386514852893,
      "graph_wall_us": {
        "A": 9722.862000000001,
        "C": 9696.2385,
        "B": 7137.0665
      },
      "graph_event_us": {
        "A": 9706.223964691162,
        "C": 9678.847789764404,
        "B": 7121.680021286011
      },
      "eager_wall_us": {
        "A": 9629.939,
        "C": 9618.3725,
        "B": 7048.9305
      }
    },
    {
      "block": 1,
      "cell": "8192-R",
      "gain": 1.3006666629927617,
      "graph_wall_us": {
        "B": 2559.4719999999998,
        "C": 3325.763,
        "A": 3332.2799999999997
      },
      "graph_event_us": {
        "B": 2544.3999767303467,
        "C": 3309.823989868164,
        "A": 3316.2399530410767
      },
      "eager_wall_us": {
        "B": 2519.4049999999997,
        "C": 3271.9715,
        "A": 3295.0995000000003
      }
    },
    {
      "block": 1,
      "cell": "8192-U",
      "gain": 1.3110342058283853,
      "graph_wall_us": {
        "B": 3029.339,
        "C": 3970.307,
        "A": 3972.8275000000003
      },
      "graph_event_us": {
        "B": 3014.1279697418213,
        "C": 3954.2239904403687,
        "A": 3956.9599628448486
      },
      "eager_wall_us": {
        "B": 2989.5095,
        "C": 3926.651,
        "A": 3945.219
      }
    },
    {
      "block": 1,
      "cell": "8192-S",
      "gain": 1.346439863448185,
      "graph_wall_us": {
        "B": 3745.3355,
        "C": 5044.395,
        "A": 5041.3435
      },
      "graph_event_us": {
        "B": 3730.1599979400635,
        "C": 5027.967929840088,
        "A": 5025.3119468688965
      },
      "eager_wall_us": {
        "B": 3693.1335,
        "C": 4981.1025,
        "A": 5002.3325
      }
    },
    {
      "block": 1,
      "cell": "16384-R",
      "gain": 1.3279673330688806,
      "graph_wall_us": {
        "B": 4400.019,
        "C": 5836.919,
        "A": 5849.2505
      },
      "graph_event_us": {
        "B": 4384.976148605347,
        "C": 5820.288181304932,
        "A": 5832.91220664978
      },
      "eager_wall_us": {
        "B": 4326.3795,
        "C": 5765.6325,
        "A": 5775.9115
      }
    },
    {
      "block": 1,
      "cell": "16384-U",
      "gain": 1.3267979075670537,
      "graph_wall_us": {
        "B": 5581.7654999999995,
        "C": 7398.461499999999,
        "A": 7413.2955
      },
      "graph_event_us": {
        "B": 5566.239833831787,
        "C": 7381.9520473480225,
        "A": 7396.399974822998
      },
      "eager_wall_us": {
        "B": 5501.9415,
        "C": 7284.33,
        "A": 7314.213
      }
    },
    {
      "block": 1,
      "cell": "16384-S",
      "gain": 1.3607151282092085,
      "graph_wall_us": {
        "B": 7138.3165,
        "C": 9700.758000000002,
        "A": 9725.6885
      },
      "graph_event_us": {
        "B": 7122.927904129028,
        "C": 9683.952331542969,
        "A": 9708.671569824219
      },
      "eager_wall_us": {
        "B": 7047.1235,
        "C": 9635.289,
        "A": 9646.753499999999
      }
    },
    {
      "block": 2,
      "cell": "8192-R",
      "gain": 1.3029039109146328,
      "graph_wall_us": {
        "C": 3337.116,
        "B": 2557.3865,
        "A": 3326.9494999999997
      },
      "graph_event_us": {
        "C": 3320.96004486084,
        "B": 2542.4320697784424,
        "A": 3311.087965965271
      },
      "eager_wall_us": {
        "C": 3295.8424999999997,
        "B": 2515.76,
        "A": 3274.6765
      }
    },
    {
      "block": 2,
      "cell": "8192-U",
      "gain": 1.3090707206727417,
      "graph_wall_us": {
        "C": 3971.6005,
        "B": 3032.4184999999998,
        "A": 3967.701
      },
      "graph_event_us": {
        "C": 3955.4879665374756,
        "B": 3017.375946044922,
        "A": 3951.807975769043
      },
      "eager_wall_us": {
        "C": 3914.1635,
        "B": 2985.9555,
        "A": 3924.025
      }
    },
    {
      "block": 2,
      "cell": "8192-S",
      "gain": 1.3452833235719983,
      "graph_wall_us": {
        "C": 5044.5515,
        "B": 3745.6185,
        "A": 5033.291
      },
      "graph_event_us": {
        "C": 5028.736114501953,
        "B": 3730.512022972107,
        "A": 5017.423868179321
      },
      "eager_wall_us": {
        "C": 5010.117,
        "B": 3701.2005,
        "A": 5007.992
      }
    },
    {
      "block": 2,
      "cell": "16384-R",
      "gain": 1.3255180194970129,
      "graph_wall_us": {
        "C": 5845.884,
        "B": 4405.361,
        "A": 5832.894
      },
      "graph_event_us": {
        "C": 5830.064058303833,
        "B": 4389.904022216797,
        "A": 5816.9920444488525
      },
      "eager_wall_us": {
        "C": 5750.1720000000005,
        "B": 4320.805,
        "A": 5745.8865000000005
      }
    },
    {
      "block": 2,
      "cell": "16384-U",
      "gain": 1.3259231599765406,
      "graph_wall_us": {
        "C": 7399.0875,
        "B": 5578.584500000001,
        "A": 7394.4619999999995
      },
      "graph_event_us": {
        "C": 7382.368087768555,
        "B": 5563.3440017700195,
        "A": 7378.576040267944
      },
      "eager_wall_us": {
        "C": 7313.353,
        "B": 5493.967500000001,
        "A": 7312.6515
      }
    },
    {
      "block": 2,
      "cell": "16384-S",
      "gain": 1.3604669247513383,
      "graph_wall_us": {
        "C": 9718.5475,
        "B": 7136.4835,
        "A": 9699.361499999999
      },
      "graph_event_us": {
        "C": 9701.856136322021,
        "B": 7121.135950088501,
        "A": 9682.976245880127
      },
      "eager_wall_us": {
        "C": 9644.615,
        "B": 7064.82,
        "A": 9632.780999999999
      }
    },
    {
      "block": 3,
      "cell": "8192-R",
      "gain": 1.3003974519204595,
      "graph_wall_us": {
        "A": 3332.6445,
        "B": 2553.625,
        "C": 3308.853
      },
      "graph_event_us": {
        "A": 3316.9280290603638,
        "B": 2539.072036743164,
        "C": 3293.3919429779053
      },
      "eager_wall_us": {
        "A": 3281.566,
        "B": 2503.212,
        "C": 3274.834
      }
    },
    {
      "block": 3,
      "cell": "8192-U",
      "gain": 1.3087400972577783,
      "graph_wall_us": {
        "A": 3977.2065000000002,
        "B": 3032.8109999999997,
        "C": 3961.1325
      },
      "graph_event_us": {
        "A": 3961.0719680786133,
        "B": 3017.967939376831,
        "C": 3945.2478885650635
      },
      "eager_wall_us": {
        "A": 3937.4755,
        "B": 2990.9255000000003,
        "C": 3916.5344999999998
      }
    },
    {
      "block": 3,
      "cell": "8192-S",
      "gain": 1.3447628897078374,
      "graph_wall_us": {
        "A": 5046.954,
        "B": 3746.7005,
        "C": 5029.907999999999
      },
      "graph_event_us": {
        "A": 5031.07213973999,
        "B": 3731.6160202026367,
        "C": 5013.935804367065
      },
      "eager_wall_us": {
        "A": 5016.62,
        "B": 3710.9700000000003,
        "C": 4992.6025
      }
    },
    {
      "block": 3,
      "cell": "16384-R",
      "gain": 1.3237471800982037,
      "graph_wall_us": {
        "A": 5846.1985,
        "B": 4410.602,
        "C": 5830.8555
      },
      "graph_event_us": {
        "A": 5830.127954483032,
        "B": 4395.279884338379,
        "C": 5814.080238342285
      },
      "eager_wall_us": {
        "A": 5765.832,
        "B": 4322.207,
        "C": 5742.3325
      }
    },
    {
      "block": 3,
      "cell": "16384-U",
      "gain": 1.325426729518659,
      "graph_wall_us": {
        "A": 7413.2485,
        "B": 5582.905500000001,
        "C": 7386.2405
      },
      "graph_event_us": {
        "A": 7395.840167999268,
        "B": 5567.679882049561,
        "C": 7369.663953781128
      },
      "eager_wall_us": {
        "A": 7319.3345,
        "B": 5491.823,
        "C": 7306.790999999999
      }
    },
    {
      "block": 3,
      "cell": "16384-S",
      "gain": 1.3584155998065968,
      "graph_wall_us": {
        "A": 9719.613,
        "B": 7141.936,
        "C": 9683.854500000001
      },
      "graph_event_us": {
        "A": 9702.672004699707,
        "B": 7126.09601020813,
        "C": 9667.03987121582
      },
      "eager_wall_us": {
        "A": 9641.0645,
        "B": 7070.3125,
        "C": 9592.1915
      }
    },
    {
      "block": 4,
      "cell": "8192-R",
      "gain": 1.3065270963178364,
      "graph_wall_us": {
        "B": 2546.736,
        "A": 3321.5254999999997,
        "C": 3333.244
      },
      "graph_event_us": {
        "B": 2532.3039293289185,
        "A": 3305.392026901245,
        "C": 3317.13604927063
      },
      "eager_wall_us": {
        "B": 2505.5159999999996,
        "A": 3282.268,
        "C": 3267.2394999999997
      }
    },
    {
      "block": 4,
      "cell": "8192-U",
      "gain": 1.3124507989380148,
      "graph_wall_us": {
        "B": 3027.026,
        "A": 3969.9245,
        "C": 3975.723
      },
      "graph_event_us": {
        "B": 3011.9199752807617,
        "A": 3953.968048095703,
        "C": 3959.07199382782
      },
      "eager_wall_us": {
        "B": 2984.8329999999996,
        "A": 3910.4695,
        "C": 3944.0325
      }
    },
    {
      "block": 4,
      "cell": "8192-S",
      "gain": 1.343991886064432,
      "graph_wall_us": {
        "B": 3750.096,
        "A": 5031.3225,
        "C": 5048.889999999999
      },
      "graph_event_us": {
        "B": 3735.071897506714,
        "A": 5015.071868896484,
        "C": 5032.431840896606
      },
      "eager_wall_us": {
        "B": 3706.374,
        "A": 4982.0275,
        "C": 4995.1835
      }
    },
    {
      "block": 4,
      "cell": "16384-R",
      "gain": 1.325493340410096,
      "graph_wall_us": {
        "B": 4403.3285,
        "A": 5831.878000000001,
        "C": 5841.291
      },
      "graph_event_us": {
        "B": 4388.144016265869,
        "A": 5815.487861633301,
        "C": 5824.672222137451
      },
      "eager_wall_us": {
        "B": 4310.5715,
        "A": 5747.296,
        "C": 5752.947
      }
    },
    {
      "block": 4,
      "cell": "16384-U",
      "gain": 1.3253284438794752,
      "graph_wall_us": {
        "B": 5578.904,
        "A": 7390.35,
        "C": 7397.412
      },
      "graph_event_us": {
        "B": 5563.104152679443,
        "A": 7373.88801574707,
        "C": 7380.576133728027
      },
      "eager_wall_us": {
        "B": 5493.074500000001,
        "A": 7326.0765,
        "C": 7324.709
      }
    },
    {
      "block": 4,
      "cell": "16384-S",
      "gain": 1.353219605075348,
      "graph_wall_us": {
        "B": 7171.032999999999,
        "A": 9686.7625,
        "C": 9721.233
      },
      "graph_event_us": {
        "B": 7155.408143997192,
        "A": 9669.600009918213,
        "C": 9703.984260559082
      },
      "eager_wall_us": {
        "B": 7035.1275000000005,
        "A": 9613.372,
        "C": 9636.909
      }
    },
    {
      "block": 5,
      "cell": "8192-R",
      "gain": 1.2955410669967216,
      "graph_wall_us": {
        "C": 3330.1634999999997,
        "A": 3318.4624999999996,
        "B": 2565.9610000000002
      },
      "graph_event_us": {
        "C": 3314.2080307006836,
        "A": 3302.464008331299,
        "B": 2551.087975502014
      },
      "eager_wall_us": {
        "C": 3295.4570000000003,
        "A": 3264.1504999999997,
        "B": 2514.206
      }
    },
    {
      "block": 5,
      "cell": "8192-U",
      "gain": 1.3083008025759393,
      "graph_wall_us": {
        "C": 3974.111,
        "A": 3964.413,
        "B": 3033.904
      },
      "graph_event_us": {
        "C": 3957.856059074402,
        "A": 3948.3680725097656,
        "B": 3018.7840461730957
      },
      "eager_wall_us": {
        "C": 3926.0475,
        "A": 3918.3835,
        "B": 2991.65
      }
    },
    {
      "block": 5,
      "cell": "8192-S",
      "gain": 1.3408103051140212,
      "graph_wall_us": {
        "C": 5040.855,
        "A": 5023.630499999999,
        "B": 3753.13
      },
      "graph_event_us": {
        "C": 5024.223804473877,
        "A": 5007.6000690460205,
        "B": 3737.855911254883
      },
      "eager_wall_us": {
        "C": 4991.947,
        "A": 4968.2255000000005,
        "B": 3706.7505
      }
    },
    {
      "block": 5,
      "cell": "16384-R",
      "gain": 1.3217855900898727,
      "graph_wall_us": {
        "C": 5842.673,
        "A": 5824.3555,
        "B": 4413.353499999999
      },
      "graph_event_us": {
        "C": 5825.775861740112,
        "A": 5807.775974273682,
        "B": 4398.047924041748
      },
      "eager_wall_us": {
        "C": 5756.089,
        "A": 5729.029,
        "B": 4345.5735
      }
    },
    {
      "block": 5,
      "cell": "16384-U",
      "gain": 1.3224306867971047,
      "graph_wall_us": {
        "C": 7400.831,
        "A": 7380.4035,
        "B": 5588.656
      },
      "graph_event_us": {
        "C": 7384.271860122681,
        "A": 7363.744020462036,
        "B": 5572.703838348389
      },
      "eager_wall_us": {
        "C": 7324.8795,
        "A": 7318.615,
        "B": 5510.8135
      }
    },
    {
      "block": 5,
      "cell": "16384-S",
      "gain": 1.3592055854906366,
      "graph_wall_us": {
        "C": 9722.343,
        "A": 9691.921,
        "B": 7141.76
      },
      "graph_event_us": {
        "C": 9704.976081848145,
        "A": 9674.720287322998,
        "B": 7126.5599727630615
      },
      "eager_wall_us": {
        "C": 9639.4555,
        "A": 9606.326000000001,
        "B": 7059.4285
      }
    }
  ]
}
```
