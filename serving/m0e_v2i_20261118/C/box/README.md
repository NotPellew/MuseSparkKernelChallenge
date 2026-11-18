# Candidate C H200 handoff

One H200 for at most **65 GPU-minutes including start, collection and stop**, strictly below $3/GPU-h. T3 owns release and stop. Recheck the quote, elapsed time since the last start attempt, aggregate allowance and fresh result paths. Insert the single proposed held line from queue.txt in the managed queue. Set SEAL from the independent handoff.

```bash
box=serving/m0e_v2i_20261118/C/box
bash "$box/run.sh" "$SEAL" --check
bash h200/release_batch.sh "$box/request.spec" --check
deadline=$(( $(date +%s) + 3900 ))
# Arm and verify T3's independent stop fuse before starting the VM.
bash h200/release_batch.sh "$box/request.spec" &&
  ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p \
    "cd ~/MuseSparkKernelChallenge && bash $box/host_entry.sh $SEAL $deadline"
```

Use the same watcher and independent stop procedure as the completed m0eb2 batch. Arm the stop fuse with enough margin for shutdown before the 65-minute absolute deadline. Fetch h200/results/m0ec1_20261118_measure and confirm STOPPED on every exit. Inspect decision.json and source identities. Raw arms A and C both run frozen B; raw arm B runs candidate C. [Decision and evidence requirements](PREREG.md).
