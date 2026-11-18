# H200 release for T3

This batch decides whether the grouped device kernel in B is worth taking past local validation. It uses one real L59/r0 expert bank and router from v28. Budget 90 GPU-minutes including startup and stop, body at most 70 minutes. The storage request includes 914,373,632 bytes of public, content-addressed checkpoint ranges. PREREG.md fixes all decisions before release.

Append the single proposed #HOLD line in queue.txt to the T3-managed queue and run the production release check. The line syncs every sealed input and holds the exclusive worker lane. The H200 worker normally runs in a general development container. host_entry.sh runs the measurement in a separate, digest-verified judge container on the same VM. The two communicate through a unique result directory shared by the host and worker. The guard times out in three minutes if the host never joins. The operator must preserve the fresh price, one-attempt-per-hour, independent reviews, stop fuse and remaining aggregate budget gates.

From the T3 checkout, with SEAL set to the independent digest in the handoff:

```bash
box=serving/m0e_v2i_20261118/B/box
bash "$box/run.sh" "$SEAL" --check
bash h200/release_batch.sh "$box/request.spec" --check
deadline=$(( $(date +%s) + 5400 ))
bash h200/release_batch.sh "$box/request.spec" &&
  ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p \
    "cd ~/MuseSparkKernelChallenge && bash $box/host_entry.sh $SEAL $deadline"
```

Set the external stop fuse no later than the computed deadline before releasing the batch. T3's batch watcher fetches h200/results/m0eb2_20261118_measure and stops the VM after the host completes the measured job and local cleanup. Inspect STOPPED on every exit. The worker, host entry and launcher refuse reused evidence directories. If explicit T3 host orchestration already holds the exclusive GPU and stop fuse, it can invoke the identical host body directly with `bash "$box/run.sh" "$SEAL" "$deadline"` and collect the same measurement directory.

Read decision.json, per-block CSV clock logs, per-arm process logs, the nsys SQLite traces and generated per-operation CSV and SVG files. Source and reference identities, numerical errors and the actual path at every cell are present in the corresponding JSON reports. Profile clocks and raw device activity are checked again by the scorer. A separate real-router diagnostic queues 2,000 actual B graph replays at each size over three changing inputs. The local CPU fixture exercises the complete scorer against fabricated evidence. release_check.py exercises the real release parser on a private copy of the current queue with the single proposed line added.

