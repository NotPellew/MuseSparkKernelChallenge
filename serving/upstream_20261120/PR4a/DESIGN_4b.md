# PR 4b · Muse Spark runtime integration

Build the integration at the existing Muse Spark NVFP4 weight-load and
W4A16 forward boundary. Use the model's resolved backend and the H200 results
to decide which configurations to enable automatically. Keep explicit backend
choices authoritative. WGS eligibility requires SM90, BF16 activations,
group-size-16 NVFP4 weights, the supported 32-expert contiguous EP shard,
4096 hidden and intermediate dimensions, top-8 routing, and the compatible
weight-first RMSNorm with epsilon 1e-8. The runtime must also establish
that the forward mode and graph captures have serialized access to the workspace.
Reduce placement decisions across EP ranks before publishing a backend.

The model loader supplies the gate-column and down global scales and converts
the effective post-expert norm gain to the kernel's zero-centered representation.
Check that the conversion reproduces the runtime gain at the BF16 rounding
boundary. On an eligible layer, reserve both WGS banks before allocating repack
temporaries and warm the selected JIT variant before graph capture. The runtime
owns the resulting banks and a workspace per concurrently executing forward
stream. Release the checkpoint tensors after publishing the derived weights.
Measure whether releasing unused allocator blocks at the load boundary returns
memory to KV-cache sizing. Keep that allocator decision scoped to the load path.

Choose one resident bank per layer. A load-time incompatibility or recoverable
prepare failure, detected while the checkpoint tensors are still intact, goes
through the existing Marlin preparation path. Any token-dependent selection
between backends must account for the cost of retaining both layouts. Keep
Marlin as the choice for configurations where the timing results do not
support a WGS default.

For the first integration, reject in-place online updates consistently across
ranks serving WGS before any rank mutates weights. Keep stock updates available
when every rank serves stock. Supporting WGS updates later requires staging new
checkpoint tensors and banks, collective validation, draining in-flight work and
captured graphs, and publishing the new bank generation only after all ranks
succeed.

Qualify with same-settings full-model Marlin/WGS runs, quality agreement,
CUDA-graph coverage, peak allocation and retained memory before KV sizing.
Test the stock branch, unsupported configurations, and rank-uniform update
refusal through the public loader and update interfaces.
