# Known-answer input range: source/CPU contract check, not a GPU result

The selector searches exact powers of two from 2^-12 through 2^19. The final CPU receipt records the actual
chosen exponents, exact BF16 round-trip, and all reference intermediate maxima for each family/T case.
It fails closed if any token has no fully sensitive input inside this fixed range.

## Where the limits come from

- `patch.diff:4323-4326`: `FastMoe.forward` requires BF16 hidden states with hidden width 4096. There is no
  input-amplitude clamp or FP16 dtype conversion in this public runner contract.
- `patch.diff:1252`: C++ binds the input pointer as `const __nv_bfloat16*`.
- `patch.diff:1374-1447` and `:3140-3145`: the active math instructions use BF16 operands and FP32 accumulators.
  IEEE FP16's 65504 maximum is therefore not the applicable input limit.
- `patch.diff:2110-2119`: kernel `d4` is the true accumulator multiplied by 2^-62, with the explicit stock-first
  rounding grid; this is NOT a true accumulator multiplied by 2^119. `:2386-2410` restores the global scale
  through the matching TWO62 multiplier. No accumulator-format change is proposed.
- `patch.diff:872-879`, `:1486` and `:3169-3172`: the scale decoder carries E4M3 times 2^64 and FP4 times
  2^-126. The largest scale operand is below 2^73 and the largest FP4 operand below 2^-123, both finite in
  BF16/FP32; their decoded product is below 2^-50. This accounts for the kernel's internal scaling too.
- Dtype finite maxima are read from `torch.finfo(torch.bfloat16)` and `torch.finfo(torch.float32)` in the CPU
  receipt. Every chosen power is converted to BF16 and back and required to equal itself exactly.

## Conservative arithmetic bound for these sparse synthetic vectors

These are constructed numerical stress vectors, not a claim about realistic model activations. Each active
GEMM output has one product. FP4 magnitude is at most 6, E4M3FN scale at most 448, so a decoded weight is
strictly below 2^12. Input is at most 2^19. Global scales are the specified 2^-9 or 2^-8 (including the x2 and
wrong-column faults). The synthetic effective norm gain is checked by the CPU fixture to have magnitude <2.

Consequently true GEMM1 is below 2^31, post-global gate/up below 2^23, SiLU-times-up below 2^46, true GEMM2
below 2^58, post-global output below 2^50, weighted norm input below 2^51, and its square below 2^102.
The one-product kernel accumulators are further reduced by 2^-62; the reciprocal global multiplier is at
most 2^54. These bounds leave substantial margin below BF16/FP32 finite maxima. The norm adds positive
1e-8, and positive gates avoid overflowing exp(-gate); negative up/down values do not change that argument.

The CPU fixture also checks actual intermediates for finiteness when converted to FP32. This checks dtype
and the unchanged source's arithmetic range. It does not prove Tensor Core execution, FTZ behavior, matching
CPU/GPU last bits, or a real-serving activation envelope. Those remain H200/unverified qualifications.
