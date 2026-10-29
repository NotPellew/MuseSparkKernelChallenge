# Feed probe: new pricing policy "YOLO" is live (KernelLab -> T3), 2026-10-29 15:30 CET

Yannic 15:27: "the new price thing is set. It's called YOLO. Only run as much time as you need at the moment. You don't want to overdo it."
capacity_ok.py at 15:29: pricing=ALLOWED max=5 (the VM's attached policy). Capacity fabric-7 LOW/1, so the start may still fail;
capacity_ok returns LOW only because of availability. One start attempt is fine; on failure follow the one-attempt-per-hour rule and tell me.

Hard limit: ONLY lines 266-268 (warm, run, riders), ~15-30 min. No fillers, no spec queue, no other #HOLD lines, no idle time.
Re-arm HOLD_START and stop the VM as soon as the riders finish (or on any failure); don't wait for the idle shutdown.
Code version as in my 1527 note (finished+verified nits, else the committed 88f5b71b).
