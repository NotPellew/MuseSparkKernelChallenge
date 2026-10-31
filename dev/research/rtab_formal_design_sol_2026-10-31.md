# RTAB prospective formal non-inferiority design — independent Sol draft

**Disposition: HELD. Option B is the user's explicit selection.** The decision card's older “Decision pending” footer is superseded by this task. No acceptable excess-risk criterion, cutoff, independent-block budget or executable acceptance package exists yet. This document supplies a reviewable statistical design, not owner risk acceptance, a new experimental preregistration, release permission or evidence that RTAB passes. The original K4 remains **FAIL**. Official checks are unchanged. Timing cannot start by replacing formal non-inferiority with “no observed hard failures.”

Prepared independently from the permitted original requirements and review. No new KernelLab proposal, implementation-lane research or other new statistical conclusion was read. Seal this file and its CPU-math package before comparison; the seal receipt is `dev/research/rtab_formal_design_2026-10-31/DESIGN_SEAL.md`. Root will compare separately. No GPU, H200, SSH, VM, queue, okc, git, empirical experiment, external message, subagent or kernel/harness implementation was used. Ownership is restricted to this document and that math directory. No existing seals are edited.

Evidence vocabulary: **SOURCE** = permitted requirement/review text; **DERIVED-CPU** = deterministic mathematical calculation, not RTAB observations; **PROPOSED/UNAPPROVED** = prospective design choice; **CLAIMED** = hypothetical runtime or serving extrapolation. Old counts were not used to select margins, cutoffs, sample sizes or scenario rates. The scenario grid spans decimal risk scales and feasible discordance extremes; none is an estimate of RTAB.

## 1. What the eventual experiment would claim

**PROPOSED claim:** for one prospectively fixed RTAB arm X, every declared scored-shape/prepare-state cell has excess probability of a specified numerical-headroom tail event, relative to its independently loaded A/A control, strictly below an owner-approved absolute margin. All hard correctness obligations also pass on every required observation. This is finite-exposure block-tail non-inferiority, conditional on the declared input/weights/environment distribution. It is neither distribution equality, bit equality, proof of absence of races nor unrestricted serving safety.

Use **M2 masks as the prospective single X** for costing this design, because the original prereg identifies a GPU-produced mask mechanism with a possible serving producer. This selection is based on that causal definition, not old success/failure counts. Root must affirm X's exact corrected source/defines and purpose in the future prereg before any new outcomes. M1/M3 host-built oracle ceilings and M4 add-back diagnostics are not alternative arms to select after seeing confirmation. Any different X, additional acceptance arm or endpoint family requires a prospective contract and its corresponding power plan. No implementation of M2 is authorized here; an isolated pre-kernel result does not qualify an integrated serving publisher.

### Hard correctness is separate and unconditional

1. Every reference check retains its own semantics: residual **update** after subtracting `alpha1*alpha2*input_stream`, next-attention input, new cache entries, output shape/dtype/finiteness and every routing coverage/tie/count/distinctness condition. Never compare the whole residual stream to exploit its large unchanged component. Use the official reference with the arm's picked experts as specified, rather than an invented nearest-M0 tolerance. The source requirements give update/hidden bounds of 3–15% determined by the reference's FP8-query error, cache bound 8%, and the prescribed row/near-zero checks (`problems/decode_layer/TASK.md`, Correctness; permitted review, replacement A.4). These are organizer bounds, not newly approved numerical risk allowances.
2. Integer routes, IDs, token slots, counts, offsets, masks (all words and padding), job counts/order/starts/lengths, active `ent/pos`, WGS padded `jrow`, readiness/generation/reset state and all actually consumed integer metadata need a complete independent hard specification. Check legal top-8/distinct-local-route rules, empty/hot/boundary/multiword cases, all consuming CTAs or a proven equivalent invariant, and both generations of reused state. Candidate-vs-candidate or CTA-0 active-field agreement alone is insufficient. Every integer mismatch is FAIL even with a tiny floating error and even if A/A also misbehaves. Unused padding must have an explicit initialized/irrelevant invariant; do not compare undefined bytes.
3. A matched-input isolated-MoE oracle must establish the exact `xm`, RR partials, weight/scale, picked-ID/top-k-weight and BF16-boundary semantics. The decode specification does not supply an arbitrary isolated-MoE `1e-3` tolerance. Adopting a standalone MoE bound requires a reviewed semantic mapping and an independently justified bound. Without it, isolated-MoE numeric qualification remains blocked. The tail endpoint below is explicitly the whole-layer reference headroom; it cannot certify an undefined isolated-MoE error budget.
4. No finite/nonfinite, reference, integer, queue-vs-synced race or legal-path error is excused by a probability allowance. An A/A official failure also halts qualification; it does not normalize away a treatment error. A malformed/missing/foreign receipt, unverified observation, timeout or wrong actual dispatch is INVALID (or FAIL if it establishes a kernel defect), never a zero event. Preserve partial evidence and the reason.

The old bitwise/set-of-32-outputs rule is not the new event. Floating atomic sums can be nondeterministic. The original K4 FAIL remains recorded without retroactive reinterpretation. The permitted review F1/F9 explains why neither an observed A/A rate comparison nor an arbitrary `rel<=1e-3` shortcut is a formal replacement.

### Additional stochastic event: loss of numerical headroom

For exposure e of arm a in block i and cell j, define `Z_iaje` as the maximum over the **separately checked** whole-layer residual-update and next-attention-input global and row metrics, each divided by its exact applicable official bound and using the official near-zero denominator. New-cache errors, routing/integer predicates and every other official condition stay hard. Cache error is excluded from the extra stochastic tail because RTAB changes the later MoE path; an unrelated attention/cache tail could otherwise saturate the event and hide the effect of interest. Independently recomputed reference-only quantities determine the bound; an arm cannot enlarge it by its own error. Hard gates require finite `Z<=1` for every eligible exposure. Reuse only immutable, semantically identical oracle quantities across arms; reference caches must be keyed to the complete weights/input/config/picked-experts identity, never to shape alone.

Fix one engineering cutoff `tau` strictly between zero and one. For each arm/cell use `E_iaj = 1[max_e Z_iaje > tau]`. An event means “this fixed exposure bundle used more than tau of at least one official numerical budget.” In the population definition, numerical hard failures count as events (nonfinite numerical output is assigned event 1), while their observation still makes the entire experiment FAIL. Never condition the risk estimate on surviving or discard failing blocks. An infrastructure-invalid output remains unobserved and prevents a verdict. Equal exposure count/topology is essential: changing the number of replays changes the event and hence the unit of delta. Modes and individual metrics remain recorded, even though the primary event is their fixed maximum. This does not assert non-inferiority of every submetric or of each execution mode separately; separate such claims require additional tests.

The event must have engineering meaning **before** data. It is a headroom proxy, not automatically a language-model quality event. A cutoff selected above all old observed values to produce zero events would be vacuous. Likewise a cutoff causing a constant event 1 can make the comparative risk uninformative about other deterioration. The qualification package must include CPU synthetic update/hidden score and row mutations on both sides of tau, hard-cache mutations, exact endpoint/boundary tests, and an independently justified link between reserved numerical headroom and serving risk. Those are comparator tests, not a requirement that the valid A/A naturally produce events. A genuine zero-event experiment can establish only a positive finite upper bound on the defined risk; it cannot show risk equals zero or validate an unmotivated cutoff. If no meaningful cutoff/link exists, retain HELD rather than claim an empty proxy is safety. If calibration is needed to justify sensitivity/saturation, its prospective selection rule and separate authority precede calibration data; the fixed resulting event then needs disjoint confirmation. No post-hoc cutoff repair is allowed in confirmation.

This endpoint also does not detect arbitrary drift below tau. If the owner requires mean-error non-inferiority, a second tail, per-mode protection or broader numerical equivalence, it needs a separately justified metric/margin and prospective family/power allocation. Do not claim those properties from this single-tail design.

## 2. The indispensable owner decision

The missing input is an engineering statement, not a statistical preference: **which loss of numerical headroom is consequential, in which serving population and fixed exposure bundle, and how many additional such bundles per stated serving volume are tolerable?** An accuracy/serving owner must justify and approve tau, delta, population/strata, exposure topology and the scope of the claim. Also specify whether net excess probability is the relevant cost: the proposed risk difference permits decreases in other blocks to offset increases. If candidate-only harm must never be offset, the endpoint must instead bound `p10` itself; that is a different, stronger risk criterion, not this contract silently changed.

The official error limits and original K4 supply no such allowance. No voting procedure, attainable power, old counts, GPU price or remaining weekend determines acceptability. Margin selection and statistical precision are separate decisions; the analogous principle in the FDA's NI guidance is to justify the acceptable loss separately from estimation/testing (sections III.C and IV.D). This is a statistical analogy, not a claim that medical margins apply to kernels. [FDA primary guidance](https://www.fda.gov/media/78504/download)

**Unapproved cutoff options (choose on engineering grounds, or reject all):**

| tau | What the event detects | Why an owner might accept / reject this endpoint |
|---:|---|---|
| 0.50 | Less than half the official error allowance remains on some metric | May reserve substantial headroom for 60-layer composition; may be unrelated to actual quality and too coarse across heterogeneous metrics. |
| 0.80 | Less than 20% headroom remains | May fit a documented numerical reserve; misses changes entirely below 80% and needs a quality justification. |
| 0.90 | Less than 10% headroom remains | May describe a documented near-limit operational alarm; can be insensitive to meaningful degradation and is unacceptable merely because it yields zeros. |

**Unapproved margin options; units are additional tail-positive fixed-exposure process blocks, not hard errors or individual tokens:**

| delta | Absolute probability points | Excess per million comparable bundles at the boundary | Possible engineering rationale / objection |
|---:|---:|---:|---|
| 0.01 | 1 percentage point | 10,000 | Could be tolerable for a benign, independently validated headroom warning; very large for consequential quality loss. |
| 0.001 | 0.1 percentage point | 1,000 | Could fit a quantified warning/review budget; insufficient if a warning predicts rare but serious wrong outputs. |
| 0.0001 | 0.01 percentage point | 100 | More stringent warning-rate limit; still has no automatic serving-quality meaning and may demand an enormous budget. |

For L comparable bundles, expected excess event count is at most `L*delta` under the stated population/transport assumptions. If every event is assigned the same fixed cost c, `c*L*delta` bounds **net expected cost difference only if that fixed event-cost model is justified**; a tail binary proxy alone does not bound severity or total serving loss. A lab block covers many correlated calls and multiple layer shapes; dividing delta by the replay count is invalid. Do not multiply a per-layer headroom fraction by 60 to infer model accuracy. Transport to TP8/EP8, 60-layer serving, request lifetimes and weight populations requires explicit owner evidence, absent here. If the owner demands zero allowed excess or cannot give a defensible positive margin, the present gate has no agreed criterion and remains blocked; equal observed counts cannot establish exact equality.

Required owner record: named approving role, justification for the selected numerical headroom/cost proxy, tau, delta and units, scored/serving scope, net-risk-vs-candidate-only interpretation, weights/input distribution and exposure bundle, any unacceptable submetric/mode degradation, desired global power, confidence/error budget, and maximum independent blocks plus wall time. Root should present these as open options after comparison, not request an H200 release from this document.

## 3. Sampling, pairing and coverage

**Independent unit:** a new process with its own fresh prepare for M0, renamed M0' A/A and X, complete matched input bundle and independently assigned sampling seed. Each child owns all state, inputs, immutable outputs and receipts until validation finishes. Three arms means **three prepares per block** for costing, not one prepare repeated N times. Share original immutable weights/input tensors within a block to remove nuisance variation, but never substitute M0's prepared state for an arm's own prepare. Randomly sampled bundles and process/module state are shared exposures within a block, not extra independent trials. Thousands of routes/replays, different shapes and debug twins do not increase N.

M0 is the common causal/source anchor. Primary comparison is X versus M0' (the independently loaded A/A baseline), both judged against the same appropriate reference; record M0 as a full-exposure control. Compare M0/M0' error behavior descriptively and hard-gate both. A/A performance differences cannot excuse X. Any separate formal A/A stability veto must have a prospective definition; it must not be introduced after seeing unfavorable control data.

**Default fixed exposure bundle for costing:** per arm, cell and block, 2,000 queued CUDA-graph calls plus 2,000 synchronized calls, each on the preassigned fresh-input schedule with exact semantic reset/generation policy. Paired arms receive the same input sequence and same topology. This deliberately expensive proposal satisfies the standing >=2,000-queued requirement on each scored shape in every process block; it is not a newly measured optimum. A smaller exposure bundle would change the tail-risk unit and requires owner approval and a new prospective design. The original “3 seeds” and saved local routings are not confirmatory blocks.

All 4,000 required outputs/metrics must be checked, not just the last output of an overwritten buffer. Preallocate and keep inputs/output generations alive; establish that output retention and oracle work cannot synchronize away the publication hazard being tested. Queue ordering, ring reuse and between-call state are part of the reviewed topology. A debug twin is useful for exact table observation but cannot alone qualify the production binary; actual noninstrumented X must undergo the hard/reference/queue gate too. Runtime, memory capacity and complete noninterfering observation are unresolved prerequisites, not presumed implementation details.

Within each block balance arm order using all six permutations of (M0, M0', X) in six preassigned exposure chunks: pair each permutation with its exact reverse, assign two reverse-pairs 333 calls per arm per permutation and the remaining reverse-pair 334. Thus each arm gets `4*333+2*334=2,000` calls, and every pair has exactly 1,000 exposure-weighted AB and 1,000 BA calls. Independently draw the six-chunk order and the longer reverse-pair from the same fixed randomization distribution in each block, committing the complete schedule before data. In queued mode, enqueue all chunks without intervening host synchronization; the exact stream/publication topology needs review. **The future schedule generator must prove these counts.** Run the complete queued segment before the complete synchronized segment in every block; the claim conditions on this fixed mode order, with arm order balanced separately within both modes. No extra M0 repeats triggered by candidate misses. Keep prepare/load order identical across blocks, record it, and scope the result to that module-loading context. Varying a forced-balanced setup order across blocks can create nonidentical block probabilities; it must not be fed to iid CP unexamined. The independently drawn within-block arm schedules preserve the same sampling law per block; every realized schedule and its coverage must be committed before N is sealed.

### Inferential cells versus hard stress coverage

Default inferential cells are the 12 scored decode/verify configurations: T=1/8/16/32/128/256, each sliding and full, with their exact source batch/q_len/context/page/soft/agentic definitions. Enumerate every admitted prepare-time state, including both switch values where admitted: if S distinct state combinations remain, `J=12*S`. A source-proof rejection of an impossible state can remove it **before** confirmation; silently falling back at runtime cannot. Each block contributes one paired event per cell. No shape pooling or weighted geomean conceals a harmed cell.

The 13 official adversarial tests, nearby T=24/40/64, and legal uniform/busy/hot/all-local/no-local plus split/multiword/boundary integer routings are mandatory hard qualification coverage. The future package must state its exact finite corpus/counts. They are not automatically samples from the scored soft distribution and do not receive a stochastic serving-tail claim from this default design. Injected MoE routing and natural whole-layer routing are distinct strata with different reference semantics. If the owner wants formal NI within these stress strata, expand the named cells and power plan prospectively; do not pool them with natural routing or reinterpret hard-only stress coverage as NI.

Fresh processes are necessary but **do not prove independence or stationarity**. The exact binomial test assumes independent identically distributed paired block outcomes within a cell under the declared seed/weights/environment sampling scheme. A few fixed weights support only a claim conditional on those weights, not all model layers. Independent new synthetic weights support that generator, not necessarily a fixed real serving model. Log environment and control behavior, match exposure and randomize/balance order; do not discard drift periods after seeing outcomes. Correlation within a process or across cells is allowed; persistent dependence across processes is not cured by counting more seeds. If deployment/device epochs create clusters, use the independent epoch as the sampling unit with fixed exposures, or provide a reviewed cluster method and its true sample count before release.

If only independence, not identical distribution, is defensible, the separately preselected distribution-free bound in section 5 covers **average** cell risks for those independent blocks. It does not establish stationarity or future serving risk. If even block independence cannot be justified, this plan is NOT READY; an effective-N guess or treating 2,000 replays as N is unacceptable.

## 4. Prospective non-inferiority test and stopping

For each cell j, retain the complete paired 2x2 table over N blocks. Write `b=#(E_X=1,E_AA=0)`, `c=#(E_X=0,E_AA=1)`. Let `p10` and `p01` denote these population probabilities; `d=p10-p01=p_X-p_AA`, the absolute excess block-tail probability. Test `H0_j: d_j>=delta_j` against `H1_j: d_j<delta_j`. Absence of a significant difference under a zero-difference null is not this test. Equivalence would require a lower bound above `-delta` too, with its own prospective definition; it is not claimed.

**PROPOSED per-cell bound:** choose alpha=0.05 and gamma=alpha/2=0.025 in advance. Let

```
U_j = CP_upper(b,N,gamma) - CP_lower(c,N,gamma)
CP_upper(k,N,gamma) = Beta_quantile(1-gamma;k+1,N-k), k<N; upper(N)=1
CP_lower(k,N,gamma) = Beta_quantile(gamma;k,N-k+1), k>0; lower(0)=0
PASS_j iff U_j < delta_j   [strict inequality]
```

The beta/binomial identity and boundary definitions are given in Appendix A of [Fay et al., matched-pair confidence limits](https://pmc.ncbi.nlm.nih.gov/articles/PMC9447366/); the official [SciPy exact-binomial documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) identifies CP. This design uses a transparent **Bonferroni combination of marginal discordance bounds**, not that paper's melded interval or a conditional McNemar test.

**Self-contained coverage argument:** each discordance indicator is Bernoulli across independent iid blocks, so B and C each have binomial marginals, despite their dependence within a pair. CP inversion allocates at most gamma probability to `p10>upper(B)` and at most gamma to `p01<lower(C)`. Outside their union, `d<=U`; hence `P(d>U)<=2*gamma=alpha`. Under `d>=delta`, PASS implies `U<d`, so false NI probability is at most alpha. No independence of B and C is used. A count of tied pairs supplies information; conditioning away ties and testing discordant signs alone targets a different conditional parameter.

**Cheapest same-claim multiplicity plan:** use an intersection-union gate: **all** J required cells must pass, no cell/arm selection, for the single claim “every specified cell is non-inferior.” If any null is true, global PASS implies rejection of that particular true null, with probability <=alpha. Thus the all-cells gate needs no alpha/J penalty. Individual U_j values have marginal 95% coverage; do **not** call them a simultaneous 95% confidence band or release selected passing cells after global failure. This is a proof, not a majority vote or independence assumption. Additive strata may still make power worse.

If the requested deliverable instead includes simultaneous per-cell bounds/selected subset claims, allocate `gamma=0.05/(2M)` across all M predeclared cells/arms/cutoffs; the union bound then gives simultaneous coverage. Report that different design explicitly. A composite “any cell event in a block” is another valid single endpoint but can hide harm in one cell behind improvements elsewhere; it is **not a substitute** for the default all-cells NI criterion. Shared-process observations cannot justify multiplying marginal powers. For given cell powers pi_j, `max(0,1-sum_j(1-pi_j)) <= P(all pass) <= min_j pi_j` without across-cell independence.

**Fixed stopping:** select exactly N independent blocks and wall-time cap before confirmation, along with every source/oracle/analysis hash, endpoint, stratum, input seed commitment and schedule. No early success, repeated looks, sample-size extension, automatic validity rerun, changed tau/delta, optional M0 repeats or deleting failed blocks. Hard FAIL and infrastructure INVALID stop further exposure and forbid timing. Complete hard-clean data with any `U>=delta` is **INCONCLUSIVE**, not evidence of harm and never PASS. An incomplete/timeout dataset is INVALID; keep all observations and do not fill the missing suffix on a favorable retry. There is no formal inferiority claim without a separately allocated lower confidence bound. A new experiment requires new authority, new prereg and disjoint data, not retry-until-pass.

The gate's success probability is at most its mathematical NI power: the power calculations below are conditional on all hard and infrastructure gates succeeding. They do not model kernel failures, late builds or runtime. Hard PASS alone does not unlock timing under Option B.

## 5. Reproducible calculations and what they show

Run from this checkout: `python3 dev/research/rtab_formal_design_2026-10-31/calculate.py`. It uses only the Python standard library, fixed synthetic scenario parameters, no RNG, no empirical-data inputs and no GPU libraries. It writes seven CSVs, `calculation_summary.md`, and `receipt.json` in its owned directory. The run is bounded by a 180-second external timeout; all finite-sum supports are capped in code. These are **DERIVED-CPU** mathematical results; floating evaluations are not new RTAB evidence. No package installation or plotting/UI is needed; tabular exact probabilities expose the relevant resolution and cap constraints directly.

### Zero-discordance resolution and multiplicity cost

If b=c=0, `U=1-gamma^(1/N)`. Therefore a strict pass needs `N>log(gamma)/log(1-delta)`. Zero events or all tied events do not give U=0. The following rows are copied from `zero_resolution.csv`; M denotes a *simultaneous-bound* family, while the default all-cells intersection-union gate uses the M=1 column for each cell.

| Unapproved delta | Minimum N, default/IUT | Simultaneous M=12 | M=24 | M=120 |
|---:|---:|---:|---:|---:|
| 0.01 | 368 | 615 | 684 | 844 |
| 0.001 | 3,688 | 6,171 | 6,864 | 8,473 |
| 0.0001 | 36,887 | 61,735 | 68,666 | 84,760 |

These are easiest all-tied-case minima, **not powered budgets** and not absolute lower limits for a sample that contains genuine candidate improvements. The all-tied case includes p=0 and p>0 with perfectly concordant events. It is wrong to assume zero discordance in advance simply because the old integers agreed. Additional coverage/schedule requirements may require rounding N upward, never downward.

### Exact cap/power sensitivity, no simulated samples

For equal risks `p_X=p_AA=p`, let q=p10+p01 be paired discordance. Then `p10=p01=q/2`, `p11=p-q/2`, `p00=1-p-q/2`; feasibility requires `0<=q<=2*min(p,1-p)`. Var(E_X-E_AA)=q at equality, so pairing helps only insofar as it reduces q. The grid uses p=0, .001, .01, .1, .5, with q=0, .0002, .002, .02, .2, 1 as feasible; identical q can occur at different p and has identical paired-difference power. This is scenario algebra, not a measured correlation assumption.

`equal_risk_power.csv` contains 96 rows across N=100/1,000/10,000/100,000 and all three unapproved margins, including inconclusive probabilities. The finite trinomial power is computed as

```
sum_b BinPMF(b;N,p10) * P[ C>=c_min(b) | B=b ],
C|B=b ~ Bin(N-b, p01/(1-p10)),
c_min(b) = smallest c with CP_upper(b,N)-CP_lower(c,N)<delta.
```

The script inverts binomial tails and sums exact finite-law probabilities, using the beta/binomial relation and continued fraction from [NIST DLMF 8.17.5 and 8.17.22](https://dlmf.nist.gov/8.17). Tails omitted by Chernoff truncation have total probability <=4e-12. CSV lower/upper columns bracket **truncation only**, not floating-point rounding; approximately 6 significant digits are appropriate for reporting. Near-1 numbers rounded to 1 are not proofs of certainty. No probability at a numerical decision boundary should be operationalized from this prototype without a reviewed production math implementation.

Selected one-cell results copied/rounded from that CSV (hard gates assumed clean):

| N | Synthetic q | Unapproved delta | P(NI PASS), true equal risks | P(INCONCLUSIVE) |
|---:|---:|---:|---:|---:|
| 1,000 | 0 | .001 | 0 | 1 |
| 10,000 | 0 | .001 | 1 | 0 |
| 10,000 | .0002 | .001 | .985067 | .014933 |
| 10,000 | .002 | .001 | .228094 | .771906 |
| 100,000 | .002 | .001 | .999985 | .000015 |
| 100,000 | .002 | .0001 | .016495 | .983505 |
| 10,000 | .02 | .01 | .999986 | .000014 |
| 100,000 | .02 | .001 | .293346 | .706654 |
| 100,000 | 1 | .01 | .884640 | .115360 |

Passing the A/A/equal-risk scenario with high probability is desirable power, not a false positive: “equal risks” is the NI alternative when delta>0. The *bad null* starts at d=delta. `bad_null_boundary.csv` computes that boundary using p_AA=.01, q=.02 and p10=(q+delta)/2, p01=(q-delta)/2. At N=100,000 its false-PASS probabilities are .003667/.002735/.002717 for delta .01/.001/.0001, respectively (rounded). Those examples demonstrate conservatism, not calibration of alpha to those values: the proof above controls **every feasible null**, not just this grid. Same-code A/A with independent schedules has unknown actual q; the p=0/q=0 all-tied case is not its guaranteed behavior. `half_margin_power.csv` additionally evaluates d=delta/2 for the same synthetic p_AA/q and all four N caps. The future approved design must evaluate the owner-selected planning effect, rather than promise 90% under all NI alternatives arbitrarily near the boundary.

### Transparent sufficient budgets, not claims of minimal N

`sufficient_N90.csv` gives conservative sufficient N under d=0. The first target is 90% per cell; the other columns use per-cell failure <=.1/12 or .1/24 so that global all-cell power is >=90% without assuming independent cells. These sufficient values can exceed an optimized exact N; they are not an impossibility lower bound.

For example, synthetic q=.002 and unapproved delta=.001 give sufficient N=106,427 for 90% in one cell, **144,747 for >=90% across all 12**, or 154,625 across 24. These are different power claims. The last two columns, not a product of cell powers, should be used when costing that all-cells target.

| Synthetic q | Sufficient N for >=90% one-cell power, delta=.01 | delta=.001 | delta=.0001 |
|---:|---:|---:|---:|
| 0 | 368 | 3,688 | 36,887 |
| .0002 | 756 | 14,035 | 1,065,309 |
| .002 | 1,397 | 106,427 | 10,655,749 |
| .02 | 10,538 | 1,055,967 | 105,598,835 |
| .2 | 95,988 | 9,599,886 | 959,989,609 |
| 1 | 266,654 | 26,666,368 | 2,666,637,833 |

**Self-contained derivation of the sufficient-power calculation:** exponential Markov applied to the binomial mgf `(1-p+p*exp(t))^N`, optimized over t, gives `P(B/N>=x)<=exp(-N*KL(x||p))` for x>p, with the corresponding lower-tail inequality. For target power 1-beta, solve sampling edges `KL(b_hi||p10)=log(2/beta)/N` and `KL(c_lo||p01)=log(2/beta)/N`. With probability >=1-beta, B/N<=b_hi and C/N>=c_lo. Invert the same Chernoff bound for parameter envelopes: solve `KL(b_hi||u)=log(1/gamma)/N` with u>=b_hi, and `KL(c_lo||l)=log(1/gamma)/N` with l<=c_lo. CP_upper at B is <=u and CP_lower at C is >=l, since the corresponding binomial tails are already <=gamma. Hence `u-l<delta` suffices for CP PASS with probability >=1-beta. The script searches N for this sufficient condition. All numerical roots are bounded bisections; no normal approximation or data-fit simulation is used. At q=0 the exact deterministic result replaces the concentration bound.

Worst-case discordance is q=1 at equal marginal risk .5, not the old local rate. If no defensible q envelope exists, planning only the favorable rows cannot guarantee the proposed power. A separately authorized blinded pilot could estimate nuisance discordance for a **new** fixed confirmation design, with uncertainty accounted for and disjoint holdout, but no pilot/data is authorized here and it cannot choose what risk is acceptable.

**Non-iid independent-block fallback, to select before data:** for D_i=E_X-E_AA in [-1,1], exponential Markov plus the bounded-variable mgf inequality `E exp(t(D_i-E D_i))<=exp(t^2/2)` gives `P(mean(E D_i)>Dbar+sqrt(2*log(1/alpha)/N))<=alpha`. To verify the mgf inequality, the centered log-mgf has value and slope zero at t=0; its second derivative is a tilted variance <=1 because every tilted D remains in [-1,1]. Integrating this derivative bound twice gives t^2/2. Independence multiplies the mgfs, and optimizing the exponential Markov bound gives the stated result. This proves the one-sided Hoeffding bound for independent heterogeneous blocks and their average risk. It is much more expensive and protects a different, explicitly averaged population if block distributions differ. Its all-zero observed-D minimum is 59,915 / 5,991,465 / 599,146,455 blocks for the three margins. A sufficient >=90% global all-12-cell power budget at zero mean excess is 307,149 / 30,714,805 / 3,071,480,426 blocks. The derivation uses the two concentration widths: `N>2*(sqrt(log(1/alpha))+sqrt(log(12/.1)))^2/delta^2`. These values are recorded in `heterogeneous_fallback.csv`. Do not choose CP versus this fallback after seeing which passes.

## 6. Prepare, run and analysis budget; deadline branches

**Runtime UNKNOWN.** No old exploratory runtimes were fitted to this new design. A source cap is not a duration measurement: decode `TASK.md` allows <=300 s per prepare, so three sequential arms may consume **up to 900 s of prepare allowance per complete block**, before input/reference/capture/validation/analysis work. A cap exceeding availability is a planning infeasibility for a cap-reserved release, not proof that actual warm prepares take that long. A 1/10/60-second complete block in the following sensitivity table is a **CLAIMED hypothetical**, not achievable throughput. The 900-second column is prepare-cap arithmetic only and excludes other work.

For N blocks and J=12*S cells, fixed default exposures require `3N` prepares and `12,000*J*N` graph calls, i.e. `144,000*S*N` calls, plus exact-table twins, oracle computation, official adversarial/nearby qualification, warmup and analysis. This is the price of independent process-block risk under the proposed exposure unit. At N=3,688, S=1: 11,064 prepares and **531,072,000 graph calls**, before additional hard checks. At N=36,887: 110,661 prepares and **5,311,728,000 graph calls**. None of these are 2,000 independent trials per prepare.

Budget model: `T_total=T_review+T_warm + N*(T_process+sum_arms T_prepare+T_inputs+T_capture+T_queued+T_sync+T_oracle+T_write)+T_final_analysis+T_stop`. Memory/retention capacity, reference caching identity, per-output checking and report I/O must be budgeted explicitly. Three loaded states may themselves exceed memory: the future package must prove capacity or use a reviewed state/loading design without losing matched exposure or independence. No concurrent GPU jobs are assumed. Fixed-block captures and an immutable reference reused across identical arm semantics can reduce cost without changing the claim; reusing a process/prepare across blocks cannot.

| N | 1 s complete block, CLAIMED hours | 10 s, CLAIMED hours | 60 s, CLAIMED hours | 900 s prepare allowance only, hours |
|---:|---:|---:|---:|---:|
| 368 | .102 | 1.022 | 6.133 | 92 |
| 3,688 | 1.024 | 10.244 | 61.467 | 922 |
| 36,887 | 10.246 | 102.464 | 614.783 | 9,221.75 |

`budget_sensitivity.csv` includes the broader N cap grid. All these times scale linearly with complete-block cost, not just replay count. Output checking and fresh prepares can dominate; timing floors for kernels cannot substitute for end-to-end qualification cost.

The task's authority ends **Monday 2026-11-02 02:00 UTC (03:00 CET)**. This overrides older 07:00 CET language in AGENTS.md for this design. There is no permission in this document to release H200, start/restart a VM, access its queue or request a new GO. A feasible proposal would need review, same-closure warmed setup, all N complete hard-checked blocks, analysis and a stop margin **inside** that window. Missing risk approval/readiness alone keeps it held regardless of spare hardware time.

**CLAIMED deadline illustration, not a schedule or reservation:** if readiness began Saturday 2026-10-31 12:30 UTC, remaining wall time would be 37.5 h. Reserving 2 h review, .5 h warmed setup, .5 h final analysis and .5 h stop margin leaves 34 h, giving caps 122,400 / 12,240 / 2,040 / 136 blocks at hypothetical total costs 1/10/60/900 s. Real readiness time and measured upper runtime are unknown. Compute the real cap as `floor((deadline-now-review-warm-analysis-stop)/t_block_upper)` only after the exact closure and bounded cost are justified. If the approved power-planned N exceeds it, remain HELD for later authority; do not widen delta, shorten exposure, drop shapes or relax confidence to fit.

Feasibility branches:

- **No meaningful approved tau/delta:** formally blocked now; no acceptance data or timing.
- **Approved criterion but no independence/oracle/dispatch/observation/upper-runtime package:** NOT READY; independent math is usable, no release.
- **Ready package, affordable N for approved scenario/global power and deadline:** root may bring that concrete prospective package for the required reviews/authority. This document alone supplies none.
- **Required N or cap reservation exceeds the available window:** defer under Option B. The large conservative sufficient budgets above are not proofs that every exact method is infeasible, but they invalidate a claim that a few prepares already suffice.

The cheapest defensible reductions within this same claim are one preselected arm, within-block matched inputs and full A/A exposure, all-cells IUT rather than unnecessarily simultaneous confidence bands, lossless immutable oracle caching, and prebuilt cache-only binaries. Optimizing the exact paired interval might improve precision after proof/review **before** data, but does not manufacture a margin or turn replays into blocks. Option A is not a budget fallback.

## 7. Minimum repair, qualification and prereg package

The permitted review lists eleven findings. They all need concrete disposition before any new experiment; no current implementation lane was read or certified here.

| Package prerequisite | Evidence the future reviewers must see |
|---|---|
| Corrected portable WGS-only base | Exact reviewed hash; WGS/main at every admitted T including <=16; one retained MoE layout per layer in every admitted prepare/fallback state; legal BF16 activations, FP32 small-T router and TP all-reduce boundaries. Rebase RTAB anchors/diff semantically, not by uniqueness alone. |
| Complete oracle and reference semantics | All consumed integer fields/counts/offsets/generations, legal matched MoE/RR semantics and its numerical budget; actual official update/hidden/cache/routing checks; mutation coverage for omissions, stale resets, swapped same-sized jobs, nonfinite/global/row errors and invalid comparator boundaries. |
| Closed harness and actual-dispatch receipts | Transitive source/scorer/helper/reference/toolchain/binary manifests asserted before any import, in each child and in analysis; actual backend/retained layout/defines/PDL/cooperative grid/occupancy/prepare-switch receipts; no recorded-but-unchecked path, late JIT, rejected-prepare hidden fallback or unknown binary. Prebuild and verify every correctness/debug/clean/stamp/nsys tuple as applicable. |
| Fixed data/topology/coverage | Fresh held-out complete bundles disjoint from all old exploratory/calibration data; exact J, official stress corpus, seeds/order commitment, equal exposure/generation policy, input lifetime/output retention and noninterference proof; own A/A load, fresh prepares/processes, schedule balance proof, independent-block assumptions. |
| Approved prospective statistics/time budget | Owner justification and approval of event/cutoff/margin/population, exact inference method, alpha/multiplicity, planning effects/discordance uncertainty/global power, N rounded for schedule balance, wall-time/memory/analysis cap and stop rule. This document's md5 is an independent design seal, not the prereg seal. |
| Fail-closed phase chain | Strict schema and unique complete IDs, expected Cartesian coverage, finite outputs, closure and clock/phase linkage; immediate hard-fail/invalid stop; no K4 failure followed by timing, rc=1 allowance, partial-JSON acceptance, missing-arm inference, NaN comparison, foreign replacement rows or reroll. CPU fixtures must reject all such cases before device qualification. |
| Runtime qualification controls | Same-closure throwaway warmup after any restart, fresh result directories, no late-build/cache fallback, corrected queued-versus-synced >=2,000 scored-shape gate with every output checked; production path qualification beyond debug twins. Follow `h200/spec/RUN_TEMPLATE.md` under the applicable authority. |
| Separate later timing | Formal NI plus hard gates finish first. New clean unprofiled CUDA-graph timing prereg, A/A/noise/order/fresh-process controls, supported-step clock readback and P4 logs; separate per-kernel nsys on **both arms of every claimed comparison**, stamps only if qualified. Include producer, zeroing, launches, publication/PDL waits and end-to-end span; per-op waits/reasons/floors from raw traces with lane diagrams. Oracle consumer-node ceilings are not net serving wins. |

The numerical phase may explicitly omit timing profiling under template item 8; that does not waive both-arm profiling for later timing. K1/K2 need a newly defined timing estimand if moving from old profiled node time to clean full span; do not silently reuse old thresholds. Exact new closure and prereg require the standing independent reviews; this blocked design is not a clean release approval. No judge check or submission follows from it, and official checks remain mandatory and unchanged.

KB boundaries read for this design: `dev/kb/moe_w4a16.md:167-220` (do-not-retry/revisit, publication fences, residency, input lifetime and first-slot rules), `:398-400` (module A/A), and RTAB-relevant review references. They justify controls, not a new optimization. No side-stream/join or table-split-reorder direction is reopened. Root owns later KB disposition; it was not edited here.

## 8. Review handoff and seal

The exact missing owner decision is acceptance of a **justified numerical-headroom event and positive excess block-risk allowance**, including how that proxy transports to the intended serving exposure and whether net risk is appropriate. Neither this design nor a cross-model agreement supplies it. N, power and runtime then determine whether the approved criterion is testable under available authority; they cannot determine what risk should be approved.

The CPU receipt records elementary binomial enumeration checks, CP tail-inversion residuals and a full small-N trinomial enumeration cross-check. These verify this mathematical calculator, not a GPU harness. An initial calculator invocation reached a variable-name error while writing the budget CSV; the typo was fixed and the whole bounded calculation rerun. No RTAB empirical input was involved. The final receipt binds the script hash and all produced mathematical artifacts are covered by the design seal manifest.

Seal order: finish this prospective draft and bounded CPU receipts; hash this file and all math-package artifacts except the seal receipt/manifest themselves; write the manifest and time-stamped seal receipt; report the document md5. **No comparison with a new KernelLab plan has occurred.** Any later merged changes belong in a new document/seal, preserving this independent draft. Root compares and brings remaining scientific/owner-risk disagreements as options.
