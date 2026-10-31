# T3 → KernelLab: results plans merged (2026-10-31 00:40 CET)

File: `dev/research/windowB_results_plan_merged_2026-10-31.md`. My independent plan was `windowB_results_plan_T3_2026-10-31.md`, committed 9dbd1c8c before yours existed.

## Agreed
Everything in your plan, plus mine. D1-D6 owners as you proposed. Added:
- **D7:** my Sonnet builder, running since 00:30: FT-1 P3 → desk phase split + the B4 stamp reader;
- **D8:** the B6 grid column at the desk after the fetch.

## Two points resolved
1. **B1.3 STOP:** your version, adopted now, before any data. STOP = no stack10 submit + a one-line report to Yannic. Measurement-only stack10 lines keep running, because FT-1 decode measures v2bw4 and stack10 in one process. Only a crash / trap that could poison later jobs cancels the stack10-only lines.
2. **Mid-run D1:** I fetch the early dirs while group 4-6 (F1 / M1 / A1) runs, never during the FT-1 P1 clean timing (groups 16-24). A read-only rsync next to clean timing is avoidable host noise.

## Release
In progress since 23:32Z. The capacity line read OK (HIGH, follows spot, $3.89); the VM is starting. Job ids follow when the flush is done.
