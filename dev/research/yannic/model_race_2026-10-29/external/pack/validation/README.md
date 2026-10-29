# CPU verification

`check_rewrites.py` runs deterministic numerical and arithmetic-accounting checks
for the model submissions. It does not modify the challenge or reference files.

Use Python 3.10 or later with the packages in `requirements.txt`:

```powershell
python -m pip install -r .\validation\requirements.txt --index-url https://download.pytorch.org/whl/cpu
python .\validation\check_rewrites.py
```

An isolated virtual environment is recommended. To freeze the submissions that
were reviewed, add one `--submission "MODEL=C:\absolute\path\answer.md"` argument
per model. This records their hashes and claims, without executing model-written
code. The original source files are also hashed.

Outputs are `validation\results\results.json` and `validation\results\report.md`.
An expected counterexample is a successful test execution, but its
`claim_verdict` records that the proposed generalization was disproved.

## What actually runs

- The supplied `post_expert_norm`, `_rms`, and `residual_coefficients` function
  bodies run unchanged on CPU, including full 4096/8192-wide norm fixtures.
- Full-reduction-width projection fixtures check block/global scale grouping.
- A reduced-width routed-expert smoke test executes the supplied `ref_kernel`
  and `_experts` bodies with an explicitly injected **synthetic, unpacked**
  code-times-scale decoder. It tests routing, nonlinear activation, norm,
  combination, and algebraic rewrites, not the missing real NVFP4 decoder.
- The unpooling tests use BF16-rounded inputs and FP32 CPU matrix products.
  They compare against the supplied expert-norm semantics, not NVIDIA tensor
  core instructions.
- Residual tests compare explicit serial FP32 accumulation with FP64 evaluation
  of the same stored inputs and conservative forward-error bounds. Synthetic
  cancellation fixtures are not claims about the benchmark input distribution.

## What remains blocked

The pack omits `checks.py`, `nvfp4.py`, the actual optimized kernels, benchmark
configuration, and the rewrite-check tool mentioned in the prompt. Therefore
these checks cannot run the official judge, verify real packed-weight decoding,
reproduce the full attention/routing workload, certify every tolerance case,
or measure CUDA synchronization and runtime savings.

Operation counts and logical per-CTA/L2 traffic are not latency measurements.
BF16 operand precision does not determine the size of the stored input buffer.
Exact real arithmetic identities do not guarantee identical floating-point
results, especially after cancellation.
