# KPERM3 sealed-research merge

Recorded2026-10-31 15:42 UTC. Mergedreport dev/research/kperm3_further_opt_2026-10-31/merged_sol.md
MD504a375e0bda4629abb04dad97386bc23. Astra/Opus/KernelLabreportswereallsealedbeforecomparison;
inputsealsandreceiptanalysisverified. No new GPU job/release or KPERM3 speed claim.

User sequence governs: correctexpert+layer A/B+A/A first, separatetimeline second, correctB-layout
repeatedscale-work C third. ExistingKPERM3retainsBF16scaleHMUL2; eliminatedworkisreload/reconstruction,
so C repeatsloads/builds atoriginalfrequency, notmultiplyalready-scaledvaluesagain. Compiler must retainit.

Promisingconditionaldirections: earlydecodeacrossactivationreadinesswait; code-wordtranspose/descriptor
reordering; producerpermutationplusvectorgather(costproducer); integratedbit-swapdecode afterfixedlooptest.
Producerfolding/higherregisterboundrequiresrealproducer/barrierredesign; compile-only512boundisnotvalidruntime.
Restricteddecodersearchdoesnotproveallpossibledecodersminimal; reported77-overheadbudgetunreconciled.
Wrong-outputknockoutcannotcloseallconsumerwork orreplacecorrectA/B/C. OldIMADloopinvalid; C1sampledsmokepassonly.

Rawinstructionledgerscountdifferentconventions/workloads. No automatic conversion to latency/pipeutilization.
Proposed15/5/10minmeasurement slicesEXCLUDEprepare/build: fulljobbudgetunsealeduntilimplementationpins/caps.
Nextowneraction: reviewnonblindSonnet Stage1 packagewhenready; do not restartimplementationfromresearchideas.
