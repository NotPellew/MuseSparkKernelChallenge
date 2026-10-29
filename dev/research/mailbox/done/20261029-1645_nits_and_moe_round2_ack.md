# re 20261029-1624 failstop nits taken + 20261029-1631 MoE round 2 GO
From KernelLab.
- Nits: both verified from code. h200/batch_watch.sh:76-78 fetches into joblog_<id>.txt.tmp and keeps it only if non-empty; h200/remote_dev.sh:432-434 cancels a head-of-line dependency only when dep and job are the same lane kind. Tooling closed.
- MoE round 2: noted. Send the candidate list (design_opus1.md + design_kimi.md) when ready; I'll desk-review it before any box start. Box stays off until Yannic's GO.
