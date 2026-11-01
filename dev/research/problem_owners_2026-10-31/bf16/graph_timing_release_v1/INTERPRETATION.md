# Required interpretation of descriptive model columns

The sealed packet is unchanged. This note records the independent review's Low
finding; it does not alter a timing rule, gate, threshold, cap or raw measurement.

analyze.py uses the judge's989TF/s BF16-dense constant in a model comparison.
I1/B is FP32 SIMT. Its FLOP-derived compute-floor component is NOT a qualified
SIMT compute floor, and duration_over_floor must NOT be presented as a validated
SIMT efficiency ratio. SIMT_compute_peak_flops_per_s stays null. No value is
invented, no hard roofline rejection is added. Treat the existing floor columns
as descriptive model comparisons; retain raw values unchanged. A future label
repair would require a new packet identity, not rewriting this result.

Unique logical operands, source-request counts, storage capacity and observed
HBM traffic are distinct. observed_hbm_bytes is null. Measured nsys durations
and gaps are descriptive, not clean timing; gap causes remain unknown. Main
operation plus flush plus CPU APIs cannot be added as independent nonoverlapping
time because host/API intervals overlap device execution. Only declared paired
unprofiled gross-graph rules produce the diagnostic gain/regression verdict.

These tests are NEW timing experiments following prior real CONTACT_PASS, not
same-seal contact reruns. Passing is neither serving/scored promotion nor official
full-shape accuracy/stress qualification. Driver-loaded SASS is unauthenticated;
the exact fetched native file, mapped inode/source stamp and available actual
path/ABI/profile gates are the declared identity evidence.
