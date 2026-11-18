# box6c resources — awaiting Start release

STOPPED confirmed read-only: 2026-11-18T18:42:53+00:00. No Start has been attempted; the fuse has not been armed.

| Resource | ID |
| --- | --- |
| Instance | `computeinstance-e00qxd6s8byhd1a4kd` |
| Boot disk (500 GiB) | `computedisk-e00x81hgb9x1wrpyx2` |
| Data disk (250 GiB) | `computedisk-e00hx4r6ky82vntdpa` |
| Pricing policy ($2.140/GPU-hour maximum) | `pricingpolicy-e00maa6kez7teovvolnmw` |

Region: `eu-north1`
Project: `project-e00pe1p1pr0086casabjam`

Instance must remain STOPPED until T3 answers Yes to “IDs written; release the Start?”. On Hold, use the sealed pre-start cleanup and confirm all four resources absent.

## Closure

All four IDs above were confirmed deleted at 2026-11-18T18:51:30Z, with a final successful independent inventory at 2026-11-18T18:56:57+00:00. Exactly one Start was attempted; it failed with NotEnoughResources. No active instance, disk or pricing policy remains from this request. See RUN_REPORT.md and the retained cleanup receipts.
