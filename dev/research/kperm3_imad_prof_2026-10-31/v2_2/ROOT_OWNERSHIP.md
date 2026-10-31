# KPIP v2.2 minimal correction work

Root started at 2026-10-31T18:40:17.674574+00:00 after independent v2.1 HOLD2aa735917e994c89cdc0184ac9c47883. Old v1/v2/v2_1/parallel collector unchanged.

Root owns kpip_supervisor.py, prof_analyze_v2.py, run_prof_v22.sh, future prereg/manifest/CPU proof/merge. KernelLab is asked to own ONLY new prof_drv_v2.py and driver-specific tests/receipt under this directory; do not edit root files. No candidate/old package edits. Root will bind the new driver schema in the analyzer after handoff.

Root deltas: remove duration/relativeclock acceptance criteria (keep diagnostics); intermediate analysis.json vs authoritative finalverdict.json published consistently after stamps/seals; child Python-I; reduced-only1800s entry. No result data exists for any KPIPversion; prospective contract correction, not rescue.

Remaining driver findings: check/snapshot every profiled launch including newK/V plus historical inputmetadata, not last-only; loaded binary/mapping receipt after marker/warmJIT then stable through postchecks. No long/GPU/compile tests. DomainzeroALU/FMA may be real counts: retain finite nonnegative counters, fix overclaiming prose, not force a fabricated nonzero.

NOT RUN-READY. Root CPU proofs, complete closure/newseal and NEW independent release review follow integration. No VM/queue/okc.
