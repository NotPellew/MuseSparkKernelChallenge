# Gate batch operator report

Written 2026-11-04 20:02:44 UTC after `date -u`.

**Launcher exit 1; DOES NOT SUPPORT THE FIX: the cause is not confirmed (a failing gate is not a one-step disagreement with the oracle, or a stock gate failure is not); go to Yannic**

**bias statistic viable: yes**

Every outcome number below is MEASURED from the cited raw receipts and copied by this script. VM GPU-minutes and cost are CALCULATED from the conservative start-request-to-observed-STOPPED interval, one GPU, and the price-gate quote. This is start 2 of 2 under the authorized 45 GPU-minute envelope; start 1 used 215 seconds. No third start is authorized; the batch is not rerun.

## VM, budget and price

| event | value |
|---|---|
| Start requested UTC | 2026-11-04T19:54:00Z |
| SSH ready UTC | 2026-11-04T19:55:03Z |
| Launcher requested UTC | 2026-11-04T19:55:15Z |
| Launcher started UTC | 2026-11-04T19:55:16Z |
| Launcher finished UTC | 2026-11-04T20:01:22Z |
| Stop requested UTC | 2026-11-04T20:01:39Z |
| STOPPED observed UTC | 2026-11-04T20:02:08Z |
| Conservative VM seconds / GPU-minutes | 488.0 / 8.133333333333333 |
| Spot USD/GPU-hour | 2.2 |
| GPU USD at gated price (other cloud charges excluded) | 0.2982222222222222222222222223 |
| Remaining of 45 GPU-minutes | 33.28333333333333 |
| Independent fuse deadline UTC | 2026-11-04 20:16:00 UTC |
| Launcher / operator exit codes | 1 / 1 |
| VM start attempts / launcher requests | 1 / 1 |

Fresh price gate: `{"limit": "strictly under 3 USD/GPU hour", "observed_utc": "2026-11-04T19:54:00Z", "pass": true, "quote": {"compute_instance": {"platform": "gpu-h200-sxm"}, "effective_time": "2026-11-04T19:31:00Z", "price": {"currency": "usd", "unit_title": "GPU hour", "value": "2.2"}, "product_title": "Preemptible NVIDIA\u00ae H200 NVLink", "region": "eu-north1", "sku_id": "sku-e00agrh84hf7fwlrgsfsv"}}`. Fuse receipt is displayed in the local system timezone CET; the recorded deadline above is UTC. Timer was armed before the single start, and disarmed only after STOPPED. The three local exclusive locks, remote service lock and launcher GPU lock retained the recovery session shape. Keeper/watchdog timers and services were inactive and both timers disabled before and after. HOLD_START was restored byte-for-byte.

## Pins, sync, secrets and execution

- `h200/results/gate_ops_20261104T190317Z/preparation_pins.log`: ALL_PINS_VERIFIED
- `h200/results/gate_ops_20261104T190317Z/local_pins.stdout`: ALL_PINS_VERIFIED
- `h200/results/gate_ops_20261104T190317Z/immediate_local_pins.stdout`: ALL_PINS_VERIFIED
- `h200/results/gate_ops_20261104T190317Z/local_prerun_pins.stdout`: ALL_PINS_VERIFIED
- `h200/results/gate_ops_20261104T190317Z/remote_pins.attempt1.stdout`: ALL_PINS_VERIFIED
- `h200/results/gate_ops_20261104T190317Z/remote_postrun_pins.attempt1.stdout`: ALL_PINS_VERIFIED
- `h200/results/gate_ops_20261104T190317Z/final_local_pins.log`: ALL_PINS_VERIFIED

All seven explicit requested MD5 pins, all 31 PINS_v3 entries, all 24 MD5SUMS_v3 entries and the base SGLang tree were checked before sync / launch. Exact SYNC_FILES inventory: `{"all_sources_world_readable_and_traversable": true, "bytes": 77554143, "files": 5635, "no_pycache": true, "only_SYNC_FILES_entries": true}`; local and remote SHA256 verification receipts are retained. No __pycache__ or Hugging Face cache was synced. The frozen serving artifacts were not modified by the operator.

Presence-only VM token audit from remote_preflight.attempt1.stdout:
```text
{"token_variable_present": false, "token_file_present": false, "presence_only": true}
```

No token was sent. Weights remained in this batch's remote scratch and were deleted by the launcher. The unchanged sealed detached.sh was started once with setsid/nohup, stdin /dev/null and stdout/stderr in its new operator directory; the host sampler ran separately. `OPERATOR_REVIEW.md` and operator_scripts.sha256 retain the pre-run source inspection.

## Transfer and sampled host memory

HF range download receipt (MEASURED):
```json
{
  "status": "complete",
  "bytes_used": 19025420288,
  "cap_bytes": 25000000000,
  "items_done": 104,
  "items_total": 104,
  "abort": null
}
```

The download speed is the fetcher's cumulative bytes / elapsed-time measure including waits and retries; this is not kernel execution timing. Payload integrity uses the pinned range fetcher's content-address checks.

Fetched final evidence: `{"bytes": 8518911, "files": 89, "verified": true}`. Final remote SHA256 inventory matched after setting aside remotely deleted incremental files: `{"actual_files": 90, "changed": [], "expected_files": 89, "incremental_only": ["fetch/fetcher.pid"], "missing": []}`. Those files remain intact under ops/incremental_only_files.

Result-fetch rsync receipts (compressed wire speed includes the SSH/rsync exchange):

| receipt | file bytes transferred | received bytes | bytes/s |
|---|---|---|---|
| fetch_raw_results_1793822117.attempt1.stdout | 5370 | 3008 | 2142.67 |
| fetch_raw_results_1793822185.attempt1.stdout | 233809 | 17002 | 11506.67 |
| fetch_raw_results_1793822252.attempt1.stdout | 41 | 717 | 528.67 |
| fetch_raw_results_1793822320.attempt1.stdout | 1015 | 1368 | 990.0 |
| fetch_raw_results_1793822387.attempt1.stdout | 0 | 678 | 288.8 |
| fetch_raw_results_1793822455.attempt1.stdout | 5211318 | 2762258 | 1105301.2 |
| fetch_raw_results_final.attempt1.stdout | 3070913 | 1687430 | 1125452.0 |

Host sampler (MEASURED every ~5 s outside the batch): `{"first_utc": "2026-11-04T19:55:16Z", "last_utc": "2026-11-04T20:01:37Z", "maximum_sample_gap_s": 6.0, "maximum_swap_used_mib": 0, "minimum_available_mib": 191474, "peak_total_minus_available_mib": 9817, "peak_used_mib": 9817, "samples": 77}`. Peak is sampled, not a continuous maximum; used excludes buff/cache as free reports it. total-minus-available is reported separately. See host_memory_samples.csv and ops/remote_operator/host_memory.log.

## Reproduction, exact zero and stock on the same inputs

| item | reproduced | mismatches |
|---|---|---|
| L1.r0 | True | [] |
| L1.r1 | True | [] |
| L1.r3 | True | [] |
| L1.r6 | True | [] |
| L2.r0 | True | [] |
| L2.r1 | True | [] |
| L2.r2 | True | [] |
| L2.r4 | True | [] |
| L2.r7 | True | [] |
| L31.r0 | True | [] |
| L31.r1 | True | [] |
| L31.r3 | True | [] |
| L31.r4 | True | [] |
| L31.r6 | True | [] |
| L31.r7 | True | [] |
| L59.r0 | True | [] |
| L59.r1 | True | [] |
| L59.r2 | True | [] |
| L59.r4 | True | [] |
| L59.r5 | True | [] |
| L59.r6 | True | [] |

| item | no local routes | M0d exact zero | stock exact zero |
|---|---|---|---|
| L1.r0 | True | True | True |
| L1.r1 | True | True | True |
| L1.r3 | True | True | True |
| L1.r6 | True | True | True |
| L2.r0 | True | True | True |
| L2.r1 | True | True | True |
| L2.r2 | True | True | True |
| L2.r4 | True | True | True |
| L2.r7 | True | True | True |
| L31.r0 | True | True | True |
| L31.r1 | True | True | True |
| L31.r3 | True | True | True |
| L31.r4 | True | True | True |
| L31.r6 | True | True | True |
| L31.r7 | True | True | True |
| L59.r0 | True | True | True |
| L59.r1 | True | True | True |
| L59.r2 | True | True | True |
| L59.r4 | True | True | True |
| L59.r5 | True | True | True |
| L59.r6 | True | True | True |

Stock A/A bit equality: `{"bit_equal": 316, "cases": 378}`. Stock gate-failure totals and one-step counterfactuals are copied in the frozen summary below. stock_same_failing_inputs.csv retains each original M0d failing case's stock module metrics and gates, dominant-step distance, and whether M0d equals stock at the dominant element. A shared one-step disagreement with this oracle does not assign kernel-side fault.

## Achieved doses, per required fixture and item

These are achieved doses against M0d's own clean output. Separation is against the oracle and the worst clean noise from both arms. K-expert nominal bands are report-only; nonzero achieved doses remain gated. K-scale16 additionally requires same_build. The CSV includes all report-only fixtures too.

| item | required defect | dose steps | dose rel | dose moved | same build |
|---|---|---|---|---|---|
| L1.r0 | Q-expert | 0.466522216796875 | 0.004307900363742678 | 0.466522216796875 | None |
| L1.r0 | K-expert | 0.70220947265625 | 0.004466449865926256 | 0.70220947265625 | None |
| L1.r0 | K-expert-neg | 0.7043838500976562 | 0.0054048886087446095 | 0.7043838500976562 | None |
| L1.r0 | K-scale16 | 5.8393402099609375 | 0.043421023036282556 | 0.9947280883789062 | True |
| L1.r0 | Q-row | 0.974609375 | 0.008157231428916098 | 0.4873046875 | None |
| L1.r0 | O-group16 | 0.5 | 0.9922913595731324 | 0.00390625 | None |
| L1.r1 | Q-expert | 0.466522216796875 | 0.003943474719023406 | 0.466522216796875 | None |
| L1.r1 | K-expert | 0.7009735107421875 | 0.0044078910359363205 | 0.7009735107421875 | None |
| L1.r1 | K-expert-neg | 0.7031021118164062 | 0.004546927308776444 | 0.7031021118164062 | None |
| L1.r1 | K-scale16 | 5.29730224609375 | 0.03955258436631272 | 0.906768798828125 | True |
| L1.r1 | Q-row | 0.974609375 | 0.010636264557883149 | 0.4873046875 | None |
| L1.r1 | O-group16 | 0.5 | 0.8521185496258653 | 0.00390625 | None |
| L1.r3 | Q-expert | 0.466522216796875 | 0.0043039031974378104 | 0.466522216796875 | None |
| L1.r3 | K-expert | 0.7029495239257812 | 0.004635037607790908 | 0.7029495239257812 | None |
| L1.r3 | K-expert-neg | 0.7005157470703125 | 0.005217693417423543 | 0.7005157470703125 | None |
| L1.r3 | K-scale16 | 9.208152770996094 | 0.036758792313999034 | 0.9644699096679688 | True |
| L1.r3 | Q-row | 0.974609375 | 0.008672724151012088 | 0.4873046875 | None |
| L1.r3 | O-group16 | 0.5 | 0.9824848213932494 | 0.00390625 | None |
| L1.r6 | Q-expert | 0.466522216796875 | 0.003853233539542639 | 0.466522216796875 | None |
| L1.r6 | K-expert | 0.70025634765625 | 0.004973432301723164 | 0.70025634765625 | None |
| L1.r6 | K-expert-neg | 0.7028884887695312 | 0.004221750179299637 | 0.7028884887695312 | None |
| L1.r6 | K-scale16 | 8.399276733398438 | 0.03520026896709231 | 0.9417266845703125 | True |
| L1.r6 | Q-row | 0.974609375 | 0.010782912765386364 | 0.4873046875 | None |
| L1.r6 | O-group16 | 0.5 | 0.9465216798511068 | 0.00390625 | None |
| L2.r0 | Q-expert | 0.466522216796875 | 0.0036572904112722763 | 0.466522216796875 | None |
| L2.r0 | K-expert | 0.7027664184570312 | 0.004538714821255411 | 0.7027664184570312 | None |
| L2.r0 | K-expert-neg | 0.7023391723632812 | 0.004518719971656229 | 0.7023391723632812 | None |
| L2.r0 | K-scale16 | 2.4032211303710938 | 0.02956772541199508 | 0.7671661376953125 | True |
| L2.r0 | Q-row | 0.974609375 | 0.003709384129988856 | 0.4873046875 | None |
| L2.r0 | O-group16 | 0.5 | 0.8915808079390798 | 0.00390625 | None |
| L2.r1 | Q-expert | 0.466522216796875 | 0.003930246613150845 | 0.466522216796875 | None |
| L2.r1 | K-expert | 0.6970367431640625 | 0.004637332268116591 | 0.6970367431640625 | None |
| L2.r1 | K-expert-neg | 0.7051315307617188 | 0.004617610734043229 | 0.7051315307617188 | None |
| L2.r1 | K-scale16 | 1.03973388671875 | 0.032390820760387073 | 0.5892562866210938 | True |
| L2.r1 | Q-row | 0.974609375 | 0.0043104248139515435 | 0.4873046875 | None |
| L2.r1 | O-group16 | 0.5 | 0.8447648128072269 | 0.00390625 | None |
| L2.r2 | Q-expert | 0.466522216796875 | 0.003993167533389112 | 0.466522216796875 | None |
| L2.r2 | K-expert | 0.7029953002929688 | 0.004591866147104175 | 0.7029953002929688 | None |
| L2.r2 | K-expert-neg | 0.696746826171875 | 0.00464070416519812 | 0.696746826171875 | None |
| L2.r2 | K-scale16 | 2.3586273193359375 | 0.04556896347541521 | 0.7296218872070312 | True |
| L2.r2 | Q-row | 0.974609375 | 0.0050103791781635635 | 0.4873046875 | None |
| L2.r2 | O-group16 | 0.5 | 0.7916350792001905 | 0.00390625 | None |
| L2.r4 | Q-expert | 0.466522216796875 | 0.0038250549628885628 | 0.466522216796875 | None |
| L2.r4 | K-expert | 0.7060775756835938 | 0.004570315719508202 | 0.7060775756835938 | None |
| L2.r4 | K-expert-neg | 0.6996612548828125 | 0.004768050734671234 | 0.6996612548828125 | None |
| L2.r4 | K-scale16 | 3.3995437622070312 | 0.04170976630194904 | 0.8749465942382812 | True |
| L2.r4 | Q-row | 0.974609375 | 0.005130308204818839 | 0.4873046875 | None |
| L2.r4 | O-group16 | 0.5 | 0.7745265012274215 | 0.00390625 | None |
| L2.r7 | Q-expert | 0.466522216796875 | 0.0036361562146334093 | 0.466522216796875 | None |
| L2.r7 | K-expert | 0.7058639526367188 | 0.004493821200102764 | 0.7058639526367188 | None |
| L2.r7 | K-expert-neg | 0.6974716186523438 | 0.004383460235886458 | 0.6974716186523438 | None |
| L2.r7 | K-scale16 | 4.876548767089844 | 0.03643995134416659 | 0.9423599243164062 | True |
| L2.r7 | Q-row | 0.974609375 | 0.0036685937038347665 | 0.4873046875 | None |
| L2.r7 | O-group16 | 0.5 | 0.8930348162202624 | 0.00390625 | None |
| L31.r0 | Q-expert | 0.466522216796875 | 0.003792058720144394 | 0.466522216796875 | None |
| L31.r0 | K-expert | 0.7018280029296875 | 0.004604533967197422 | 0.7018280029296875 | None |
| L31.r0 | K-expert-neg | 0.7073974609375 | 0.00468789816603781 | 0.7073974609375 | None |
| L31.r0 | K-scale16 | 3.3489151000976562 | 0.07115017695048485 | 0.8161163330078125 | True |
| L31.r0 | Q-row | 0.974609375 | 0.009461601122840387 | 0.4873046875 | None |
| L31.r0 | O-group16 | 0.5 | 0.7543305299557548 | 0.00390625 | None |
| L31.r1 | Q-expert | 0.466522216796875 | 0.0037932558188590515 | 0.466522216796875 | None |
| L31.r1 | K-expert | 0.6969757080078125 | 0.004560923691559692 | 0.6969757080078125 | None |
| L31.r1 | K-expert-neg | 0.7014999389648438 | 0.004539418582384369 | 0.7014999389648438 | None |
| L31.r1 | K-scale16 | 3.1795806884765625 | 0.028006598373218873 | 0.8975830078125 | True |
| L31.r1 | Q-row | 0.974609375 | 0.00806252666429319 | 0.4873046875 | None |
| L31.r1 | O-group16 | 0.5 | 0.09275075587528421 | 0.00390625 | None |
| L31.r3 | Q-expert | 0.466522216796875 | 0.003464849432230496 | 0.466522216796875 | None |
| L31.r3 | K-expert | 0.7020645141601562 | 0.004428297417314113 | 0.7020645141601562 | None |
| L31.r3 | K-expert-neg | 0.6985549926757812 | 0.004505279852257267 | 0.6985549926757812 | None |
| L31.r3 | K-scale16 | 6.7631378173828125 | 0.04164646650510507 | 0.98223876953125 | True |
| L31.r3 | Q-row | 0.974609375 | 0.009903125346231625 | 0.4873046875 | None |
| L31.r3 | O-group16 | 0.5 | 0.7492190429656413 | 0.00390625 | None |
| L31.r4 | Q-expert | 0.466522216796875 | 0.0038483951677703424 | 0.466522216796875 | None |
| L31.r4 | K-expert | 0.6983489990234375 | 0.004572838035866933 | 0.6983489990234375 | None |
| L31.r4 | K-expert-neg | 0.702392578125 | 0.004759024700565913 | 0.702392578125 | None |
| L31.r4 | K-scale16 | 4.6161651611328125 | 0.05607060094993279 | 0.9484176635742188 | True |
| L31.r4 | Q-row | 0.974609375 | 0.008973238339172322 | 0.4873046875 | None |
| L31.r4 | O-group16 | 0.5 | 0.7971084157050417 | 0.00390625 | None |
| L31.r6 | Q-expert | 0.466522216796875 | 0.0038595331253265487 | 0.466522216796875 | None |
| L31.r6 | K-expert | 0.7032318115234375 | 0.0045981213525203525 | 0.7032318115234375 | None |
| L31.r6 | K-expert-neg | 0.7017822265625 | 0.004685801246518774 | 0.7017822265625 | None |
| L31.r6 | K-scale16 | 6.2707672119140625 | 0.0817188455596144 | 0.912841796875 | True |
| L31.r6 | Q-row | 0.974609375 | 0.010109461610194742 | 0.4873046875 | None |
| L31.r6 | O-group16 | 0.5 | 0.7059472947031896 | 0.00390625 | None |
| L31.r7 | Q-expert | 0.466522216796875 | 0.003641997397159776 | 0.466522216796875 | None |
| L31.r7 | K-expert | 0.6995162963867188 | 0.004425258764370283 | 0.6995162963867188 | None |
| L31.r7 | K-expert-neg | 0.710296630859375 | 0.004666691863224448 | 0.710296630859375 | None |
| L31.r7 | K-scale16 | 4.557548522949219 | 0.032572714640053665 | 0.962890625 | True |
| L31.r7 | Q-row | 0.974609375 | 0.008759449027231591 | 0.4873046875 | None |
| L31.r7 | O-group16 | 0.5 | 0.7981292472088105 | 0.00390625 | None |
| L59.r0 | Q-expert | 0.466522216796875 | 0.0032528018655129105 | 0.466522216796875 | None |
| L59.r0 | K-expert | 0.6999282836914062 | 0.004485664772765425 | 0.6999282836914062 | None |
| L59.r0 | K-expert-neg | 0.7055587768554688 | 0.004299704500789273 | 0.7055587768554688 | None |
| L59.r0 | K-scale16 | 9.1466064453125 | 0.04348811636663951 | 1.0 | True |
| L59.r0 | Q-row | 0.974609375 | 0.01365513798568894 | 0.4873046875 | None |
| L59.r0 | O-group16 | 0.5 | 0.849811399860133 | 0.00390625 | None |
| L59.r1 | Q-expert | 0.466522216796875 | 0.0038244705267582273 | 0.466522216796875 | None |
| L59.r1 | K-expert | 0.7053909301757812 | 0.004669879168367196 | 0.7053909301757812 | None |
| L59.r1 | K-expert-neg | 0.701507568359375 | 0.004542248433492339 | 0.701507568359375 | None |
| L59.r1 | K-scale16 | 8.247817993164062 | 0.10094574325780684 | 0.920684814453125 | True |
| L59.r1 | Q-row | 0.974609375 | 0.01270066427486311 | 0.4873046875 | None |
| L59.r1 | O-group16 | 0.5 | 0.8778444147444068 | 0.00390625 | None |
| L59.r2 | Q-expert | 0.466522216796875 | 0.0035983369781062606 | 0.466522216796875 | None |
| L59.r2 | K-expert | 0.7057266235351562 | 0.004669476398119321 | 0.7057266235351562 | None |
| L59.r2 | K-expert-neg | 0.6985931396484375 | 0.004246234349996867 | 0.6985931396484375 | None |
| L59.r2 | K-scale16 | 7.730964660644531 | 0.05203061143764825 | 0.9987030029296875 | True |
| L59.r2 | Q-row | 0.974609375 | 0.013592554578627151 | 0.4873046875 | None |
| L59.r2 | O-group16 | 0.5 | 0.8547220650289242 | 0.00390625 | None |
| L59.r4 | Q-expert | 0.466522216796875 | 0.003713575648413426 | 0.466522216796875 | None |
| L59.r4 | K-expert | 0.6955413818359375 | 0.0046495465944227715 | 0.6955413818359375 | None |
| L59.r4 | K-expert-neg | 0.7081527709960938 | 0.004629977172208927 | 0.7081527709960938 | None |
| L59.r4 | K-scale16 | 6.176506042480469 | 0.04832977065725966 | 0.947662353515625 | True |
| L59.r4 | Q-row | 0.974609375 | 0.008566617047895025 | 0.4873046875 | None |
| L59.r4 | O-group16 | 0.5 | 0.502225429477773 | 0.00390625 | None |
| L59.r5 | Q-expert | 0.466522216796875 | 0.003918255866400711 | 0.466522216796875 | None |
| L59.r5 | K-expert | 0.702667236328125 | 0.004799421907660676 | 0.702667236328125 | None |
| L59.r5 | K-expert-neg | 0.703399658203125 | 0.004566957413177955 | 0.703399658203125 | None |
| L59.r5 | K-scale16 | 5.6795501708984375 | 0.08369300894992851 | 0.8531875610351562 | True |
| L59.r5 | Q-row | 0.974609375 | 0.011448974398309664 | 0.4873046875 | None |
| L59.r5 | O-group16 | 0.5 | 0.6466967243141214 | 0.00390625 | None |
| L59.r6 | Q-expert | 0.466522216796875 | 0.003949767574429624 | 0.466522216796875 | None |
| L59.r6 | K-expert | 0.7027053833007812 | 0.0047135987837125266 | 0.7027053833007812 | None |
| L59.r6 | K-expert-neg | 0.6995620727539062 | 0.004507820755925264 | 0.6995620727539062 | None |
| L59.r6 | K-scale16 | 3.7052764892578125 | 0.055292575505254245 | 0.8022003173828125 | True |
| L59.r6 | Q-row | 0.974609375 | 0.012172512742850538 | 0.4873046875 | None |
| L59.r6 | O-group16 | 0.5 | 0.8702679687509106 | 0.00390625 | None |

## Frozen summary copied verbatim by script

Source: raw_results/SUMMARY.md. This includes every F1/F2/REFUTES cause row with dominant share and M0d/stock ULP distances; C1/C2 and report-only C3; clean-arm signed bias; every required fixture's per-statistic ratio and R=4 result; and CANDIDATE bounds with BOTH margins. No threshold was changed after the data.

# Gate measurement summary (2026-11-04T20:01:21Z)

**DOES NOT SUPPORT THE FIX: the cause is not confirmed (a failing gate is not a one-step disagreement with the oracle, or a stock gate failure is not); go to Yannic**

**Bias statistic viable: yes** (PREREG_v3 3: the replacement self-test may use the signed-bias statistic only if yes)

**Signed bias of the CLEAN arms (iso1024 blocks, grid steps):** m0d: mean -0.0001383505183482143, most negative -0.0364292, most positive 0.0290919, positive share 0.28720238095238093, negative share 0.7023809523809523; stock: mean -2.051170075892858e-05, most negative -0.0359126, most positive 0.0249791, positive share 0.2976190476190476, negative share 0.6889880952380952

Rules: `serving/m0_20261104_gate/PREREG_v3.md` on top of v2 / v1 (sealed). Raw tables: `03_measure/run/items/` (per item: JSON, `_rows.csv.gz`, `_blocks.csv`).

- fetch: {'status': 'complete', 'bytes_used': 19025420288, 'cap_bytes': 25000000000, 'items_done': 104, 'items_total': 104, 'abort': None}
- cleanup receipt: {'verified': True, 'by': 'launcher', 'container': 'gate_2575_1793822118', 'container_absent': True, 'scratch': '/var/tmp/gate_weights_nRnc05', 'scratch_absent': True, 'checked_utc': '2026-11-04T20:01:21Z'}

## Cause, per failing instance (PREREG_v2 6)

- classes {'F1': 24, 'F2': 0, 'REFUTES': 1, 'NOT REPRODUCED': 0}; C1 holds: **False**

| item | case | gate | value | all one-step removed | dominant only removed | bound | share | M0d / stock dom steps | others differing | class |
|---|---|---|---|---|---|---|---|---|---|---|
| L1.r0 | T128 | row | 5.4775e-03 | 9.9289e-05 | 1.8858e-04 | 0.0052 | 0.939 | 1 / 0 | 188 | F1 |
| L1.r3 | T400 | row | 6.5727e-03 | 9.8373e-05 | 6.9677e-04 | 0.0052 | 0.873 | 1 / 0 | 1014 | F1 |
| L1.r6 | T400 | row | 6.7606e-03 | 7.4794e-05 | 2.2191e-04 | 0.0052 | 0.895 | 1 / 0 | 192 | F1 |
| L2.r0 | T400 | row | 5.9775e-03 | 1.1427e-04 | 6.6571e-04 | 0.0052 | 0.732 | 1 / 0 | 643 | F1 |
| L2.r1 | T128 | row | 5.6735e-03 | 9.8304e-05 | 3.4359e-04 | 0.0052 | 0.770 | 1 / 1 | 193 | F1 |
| L2.r1 | T256 | row | 6.6459e-03 | 7.7528e-05 | 2.6375e-04 | 0.0052 | 0.757 | 1 / 0 | 115 | F1 |
| L31.r3 | T385 | row | 6.0198e-03 | 1.5952e-04 | 4.5439e-04 | 0.0052 | 0.800 | 1 / 1 | 340 | F1 |
| L31.r3 | T400 | row | 6.5568e-03 | 3.0296e-04 | 9.5811e-04 | 0.0052 | 0.755 | 1 / 0 | 1100 | F1 |
| L31.r3 | iso32 | expert | 3.5387e-03 | 3.0212e-04 | 4.5141e-04 | 0.0028 | 0.360 | 1 / 1 | 146 | F1 |
| L31.r6 | iso32 | expert | 3.7718e-03 | 5.0904e-04 | 8.8305e-04 | 0.0028 | 0.267 | 1 / 1 | 391 | F1 |
| L59.r2 | iso32 | expert | 4.2254e-03 | 3.5638e-03 | 4.2254e-03 | 0.0028 | 0.116 | 2 / 2 | 770 | REFUTES |
| L59.r6 | T128 | row | 5.7899e-03 | 1.4084e-04 | 4.0319e-04 | 0.0052 | 0.822 | 1 / 0 | 266 | F1 |
| L2.r4 | T400 | row | 5.6711e-03 | 1.0411e-04 | 3.3998e-04 | 0.0052 | 0.820 | 1 / 0 | 190 | F1 |
| L2.r7 | T385 | row | 6.2217e-03 | 3.1658e-04 | 1.1737e-03 | 0.0052 | 0.721 | 1 / 0 | 1452 | F1 |
| L31.r1 | T32 | row | 5.2262e-03 | 3.5420e-04 | 1.3890e-03 | 0.0052 | 0.422 | 1 / 1 | 895 | F1 |
| L31.r4 | T256 | row | 6.5147e-03 | 1.1729e-04 | 4.1303e-04 | 0.0052 | 0.748 | 1 / 1 | 384 | F1 |
| L31.r4 | T400 | row | 6.0519e-03 | 1.6620e-04 | 4.4314e-04 | 0.0052 | 0.798 | 1 / 1 | 402 | F1 |
| L31.r7 | T8 | batch | 1.5706e-03 | 1.9370e-04 | 5.4063e-04 | 0.0012 | 0.444 | 1 / 1 | 443 | F1 |
| L59.r0 | T385 | row | 5.2521e-03 | 1.0446e-04 | 5.3348e-04 | 0.0052 | 0.855 | 1 / 0 | 784 | F1 |
| L59.r4 | T5 | row | 6.4339e-03 | 1.4380e-04 | 8.4414e-04 | 0.0052 | 0.741 | 1 / 0 | 1036 | F1 |
| L59.r4 | T385 | row | 6.1821e-03 | 1.1390e-04 | 3.2243e-04 | 0.0052 | 0.758 | 1 / 1 | 180 | F1 |
| L59.r4 | T400 | row | 6.4616e-03 | 7.9177e-05 | 3.6765e-04 | 0.0052 | 0.758 | 1 / 0 | 343 | F1 |
| L59.r4 | pooled | pooled | 1.7853e-03 | 1.2439e-04 | 3.9896e-04 | 0.001 | 0.741 | 1 / 0 | 1036 | F1 |
| L59.r5 | T385 | row | 5.6152e-03 | 1.8468e-04 | 4.9939e-04 | 0.0052 | 0.841 | 1 / 0 | 583 | F1 |
| L59.r5 | T400 | row | 6.2346e-03 | 2.0495e-04 | 8.3754e-04 | 0.0052 | 0.737 | 1 / 0 | 975 | F1 |

- C2 every stock gate failure removed by its one-step disagreements: **False** (12 stock failures)
- C3 (REPORT ONLY) dominant one-step flip rate M0d / stock 2.1333333333333333 (rates {'m0d': 0.0022127718424783047, 'stock': 0.0010372368011617053}; within [1/4, 4]: True)
- no-local-routes exact zero (M0d): **True** []
- module gate failures over all items and cases: {'m0d': 27, 'stock': 12}; not reproduced: []

## Separation at achieved dose (PREREG_v2 5, R = 4, two-sided bias)

| defect | unit | doses in band | statistic | weakest defect | worst noise | ratio | separates |
|---|---|---|---|---|---|---|---|
| Q-expert | block | True | bias | 0.46436726926736444 | 0.03643 | 12.7 | True |
| Q-expert | block | True | excess | 6.705676742158044e-05 | 0.0003002 | 0.223 | False |
| Q-expert | block | True | ulpmax | 3 | 6 | 0.5 | False |
| Q-expert | block | True | batch | 0.0007237792734932082 | 0.0008537 | 0.848 | False |
| Q-row | row | True | bias | 0.9481289366432012 | 1.347 | 0.704 | False |
| Q-row | row | True | excess | 0.001868766063503088 | 0.001784 | 1.05 | False |
| Q-row | row | True | ulpmax | 2 | 49 | 0.0408 | False |
| Q-row | row | True | batch | 0.0005644246747994992 | 0.0008537 | 0.661 | False |
| K-expert | block | True | bias | 0.6916403546821882 | 0.03643 | 19 | True |
| K-expert | block | True | excess | 6.073675874291627e-05 | 0.0003002 | 0.202 | False |
| K-expert | block | True | ulpmax | 3 | 6 | 0.5 | False |
| K-expert | block | True | batch | 0.0008175562809298373 | 0.0008537 | 0.958 | False |
| K-expert-neg | block | True | bias | 0.6771011495167256 | 0.03643 | 18.6 | True |
| K-expert-neg | block | True | excess | 6.583772140443973e-05 | 0.0003002 | 0.219 | False |
| K-expert-neg | block | True | ulpmax | 3 | 6 | 0.5 | False |
| K-expert-neg | block | True | batch | 0.0008061940006255977 | 0.0008537 | 0.944 | False |
| K-scale16 | block | True | bias | 0.08946105656018127 | 0.03643 | 2.46 | False |
| K-scale16 | block | True | excess | 0.02428758485528949 | 0.0003002 | 80.9 | True |
| K-scale16 | block | True | ulpmax | 27 | 6 | 4.5 | True |
| K-scale16 | block | True | batch | 0.004989239261782991 | 0.0008537 | 5.84 | True |
| O-group16 | row | True | bias | 0.41620566221932964 | 1.347 | 0.309 | False |
| O-group16 | row | True | excess | 0.09221688181361767 | 0.001784 | 51.7 | True |
| O-group16 | row | True | ulpmax | 128 | 49 | 2.61 | False |
| O-group16 | row | True | batch | 0.005849547784153641 | 0.0008537 | 6.85 | True |

- caught: {'Q-expert': True, 'Q-row': False, 'K-expert': True, 'K-expert-neg': True, 'K-scale16': True, 'O-group16': True}
- K-expert / K-expert-neg nominal band [0.5, 2] x 3.8e-3 (REPORT ONLY): {'K-expert': {'in_band': 21, 'of': 21}, 'K-expert-neg': {'in_band': 21, 'of': 21}}
- CANDIDATE bounds (sqrt rule; encode NO false-fallback budget; not deployable from this batch): {'block:bias': {'candidate_bound': 0.13006355417869633, 'worst_noise': 0.0364292, 'weakest_defect': 0.46436726926736444, 'noise_side_margin': 3.570310470136493, 'defect_side_margin': 3.570310470136492, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'row:excess': {'candidate_bound': 0.012825797621326398, 'worst_noise': 0.00178385, 'weakest_defect': 0.09221688181361767, 'noise_side_margin': 7.1899529788527055, 'defect_side_margin': 7.189952978852705, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'block:excess': {'candidate_bound': 0.0027003357246708883, 'worst_noise': 0.000300228, 'weakest_defect': 0.02428758485528949, 'noise_side_margin': 8.994283426831903, 'defect_side_margin': 8.994283426831904, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'block:ulpmax': {'candidate_bound': 12.727922061357855, 'worst_noise': 6.0, 'weakest_defect': 27, 'noise_side_margin': 2.1213203435596424, 'defect_side_margin': 2.121320343559643, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'row:batch': {'candidate_bound': 0.0022347068866202164, 'worst_noise': 0.0008537266560393401, 'weakest_defect': 0.005849547784153641, 'noise_side_margin': 2.6175906196810144, 'defect_side_margin': 2.617590619681014, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'block:batch': {'candidate_bound': 0.00206384266627623, 'worst_noise': 0.0008537266560393401, 'weakest_defect': 0.004989239261782991, 'noise_side_margin': 2.417451360662595, 'defect_side_margin': 2.417451360662595, 'status': 'CANDIDATE ONLY: not deployable from this batch'}}
- signed iso1024 block bias per arm (grid steps): {'m0d': {'blocks': 672, 'mean': -0.0001383505183482143, 'most_negative': -0.0364292, 'most_positive': 0.0290919, 'positive_share': 0.28720238095238093, 'negative_share': 0.7023809523809523}, 'stock': {'blocks': 672, 'mean': -2.051170075892858e-05, 'most_negative': -0.0359126, 'most_positive': 0.0249791, 'positive_share': 0.2976190476190476, 'negative_share': 0.6889880952380952}}



## Cleanup and abnormalities

Batch cleanup receipt: `{"by": "launcher", "checked_utc": "2026-11-04T20:01:21Z", "container": "gate_2575_1793822118", "container_absent": true, "scratch": "/var/tmp/gate_weights_nRnc05", "scratch_absent": true, "verified": true}`.

Independent operator daemon/filesystem readback: `{"container_absent_now": true, "receipt": {"by": "launcher", "checked_utc": "2026-11-04T20:01:21Z", "container": "gate_2575_1793822118", "container_absent": true, "scratch": "/var/tmp/gate_weights_nRnc05", "scratch_absent": true, "verified": true}, "scratch_absent_now": true}`.

Scratch deletion receipt:
```text
scratch_bytes_before_delete=19025420288
scratch_removed=yes
```

Remote operator cleanup after fetching: `{"operator_dir_removed": true, "path": "/home/okc/gate_ops_3VIbPD"}`.

Transport and fetch failures: `[{"elapsed_s": 8.02, "event": "ssh_ready.attempt1", "rc": 255, "utc": "2026-11-04T19:54:38Z"}, {"elapsed_s": 8.01, "event": "ssh_ready.attempt2", "rc": 255, "utc": "2026-11-04T19:54:51Z"}]`. Startup SSH failures do not imply a batch rerun. Every launch or VM failure remains a result; neither command was repeated.

Operator exception: none.

Weight leak scan: `{"exact_fixture_logic": true, "findings": [], "limitation": "Sentinel detection is a CPU-fixture control; absence on real records proves neither absence of all encodings nor future-schema safety. Deny keys and tiny-region digest checks apply to real records.", "result": "PASS", "source": "serving/m0_20261104_gate/tests/fixtures_cpu.py", "source_sha256": "9c291ce0568e957de06edaf6fca6713c7455c724c74bc871c5dc868509fa3027"}`. Presence-only local token-pattern scan found no matches in the results or ops, including decompressed records.

## What stays unanswered

These 21 failure-enriched layer/rank items, seeded self-test inputs and six named arithmetic fixtures do not establish M0d correctness, which side rounded wrongly, all arithmetic defects, the other 56 layers, real activations, full TP8/EP8 or token agreement, a 480-pair false-fallback rate, or global/deployable thresholds. Repack/map/norm/build/memory faults and shared kernel-oracle semantic errors retain their separate exact-check owners. iso1024 candidate bounds do not transfer to iso32/iso128. The independent held-out layer/rank re-probe, new self-test implementation and deployment remain outside this batch. If bias statistic viable is no, signed bias stays out of the planned design under PREREG_v3.

## Artifacts and final state

- Results: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/gate_20261104T190317Z
- Ops, receipts, sampler and source review: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/gate_ops_20261104T190317Z
- Remote batch results retained: /home/okc/MuseSparkKernelChallenge/h200/results/gate_20261104T195516Z_sdTvpp
- Raw results are unchanged copies verified against the final remote SHA256 inventory. Generated reports, CSVs and extraction live beside raw_results, never in serving/.

Final VM state: **STOPPED**; **HOLD_START_RESTORED**; CLEANUP_COMPLETE: **True**.

## Largest local result files

| bytes | file |
|---|---|
| 467259 | raw_results/03_measure/run/items/L59.r4.json |
| 375499 | raw_results/03_measure/run/items/L31.r3.json |
| 283717 | raw_results/03_measure/run/items/L31.r4.json |
| 282631 | raw_results/03_measure/run/items/L59.r5.json |
| 280602 | raw_results/03_measure/run/items/L2.r1.json |
| 232883 | raw_results/fetch/fetch_requests.jsonl |
| 190702 | raw_results/03_measure/run/items/L31.r7.json |
| 189593 | raw_results/03_measure/run/items/L2.r4.json |
| 189589 | raw_results/03_measure/run/items/L31.r6.json |
| 189480 | raw_results/03_measure/run/items/L59.r2.json |
| 189407 | raw_results/03_measure/run/items/L2.r0.json |
| 189330 | raw_results/03_measure/run/items/L59.r6.json |

No .safetensors and no file above 200,000,000 bytes. local_results_safety.json is generated after this report and includes it.


## Exact transfer and budget annex

All values below copied by this script from raw_results/fetch/fetch_state.json or operator_extract.json. MEASURED download fields; CALCULATED GPU accounting.

| field | value |
|---|---|
| HF received payload bytes | 19025420288 |
| HF elapsed seconds | 67.1 |
| HF download MB/s (decimal, cumulative) | 283.53 |
| Completed / planned ranges | 104 / 104 |
| Start 1 GPU-minutes (retained receipt) | 3.5833333333333335 |
| Start 2 GPU-minutes | 8.133333333333333 |
| Total GPU-minutes across two starts | 11.716666666666667 |
| Remaining of 45 GPU-minutes | 33.28333333333333 |
| At least 20 GPU-minutes preserved | True |

Both authorized starts are consumed. Remaining time is accounting headroom only; this session authorizes no third start. The held-out re-probe remains unperformed.

## Required-defect separation (full precision, copied)

| defect | unit | statistic | achieved dose min | achieved dose max | weakest defect | worst noise | ratio | R=4 cleared | gated dose OK | caught |
|---|---|---|---|---|---|---|---|---|---|---|
| Q-expert | block | bias | 0.466522216796875 | 0.466522216796875 | 0.46436726926736444 | 0.0364292 | 12.747116853166263 | True | True | True |
| Q-expert | block | excess | 0.466522216796875 | 0.466522216796875 | 6.705676742158044e-05 | 0.000300228 | 0.22335280993638318 | False | True | True |
| Q-expert | block | ulpmax | 0.466522216796875 | 0.466522216796875 | 3 | 6.0 | 0.5 | False | True | True |
| Q-expert | block | batch | 0.466522216796875 | 0.466522216796875 | 0.0007237792734932082 | 0.0008537266560393401 | 0.8477880693698946 | False | True | True |
| Q-row | row | bias | 0.974609375 | 0.974609375 | 0.9481289366432012 | 1.34741 | 0.7036677304185075 | False | True | False |
| Q-row | row | excess | 0.974609375 | 0.974609375 | 0.001868766063503088 | 0.00178385 | 1.0476026927729842 | False | True | False |
| Q-row | row | ulpmax | 0.974609375 | 0.974609375 | 2 | 49.0 | 0.04081632653061224 | False | True | False |
| Q-row | row | batch | 0.974609375 | 0.974609375 | 0.0005644246747994992 | 0.0008537266560393401 | 0.661130434204798 | False | True | False |
| K-expert | block | bias | 0.0044078910359363205 | 0.004973432301723164 | 0.6916403546821882 | 0.0364292 | 18.98587821533792 | True | True | True |
| K-expert | block | excess | 0.0044078910359363205 | 0.004973432301723164 | 6.073675874291627e-05 | 0.000300228 | 0.20230211287060593 | False | True | True |
| K-expert | block | ulpmax | 0.0044078910359363205 | 0.004973432301723164 | 3 | 6.0 | 0.5 | False | True | True |
| K-expert | block | batch | 0.0044078910359363205 | 0.004973432301723164 | 0.0008175562809298373 | 0.0008537266560393401 | 0.957632369970376 | False | True | True |
| K-expert-neg | block | bias | 0.004221750179299637 | 0.0054048886087446095 | 0.6771011495167256 | 0.0364292 | 18.58676966600215 | True | True | True |
| K-expert-neg | block | excess | 0.004221750179299637 | 0.0054048886087446095 | 6.583772140443973e-05 | 0.000300228 | 0.21929240911720335 | False | True | True |
| K-expert-neg | block | ulpmax | 0.004221750179299637 | 0.0054048886087446095 | 3 | 6.0 | 0.5 | False | True | True |
| K-expert-neg | block | batch | 0.004221750179299637 | 0.0054048886087446095 | 0.0008061940006255977 | 0.0008537266560393401 | 0.9443233322076895 | False | True | True |
| K-scale16 | block | bias | 0.028006598373218873 | 0.10094574325780684 | 0.08946105656018127 | 0.0364292 | 2.455751335746634 | False | True | True |
| K-scale16 | block | excess | 0.028006598373218873 | 0.10094574325780684 | 0.02428758485528949 | 0.000300228 | 80.89713436218304 | True | True | True |
| K-scale16 | block | ulpmax | 0.028006598373218873 | 0.10094574325780684 | 27 | 6.0 | 4.5 | True | True | True |
| K-scale16 | block | batch | 0.028006598373218873 | 0.10094574325780684 | 0.004989239261782991 | 0.0008537266560393401 | 5.8440710811694325 | True | True | True |
| O-group16 | row | bias | 0.09275075587528421 | 0.9922913595731324 | 0.41620566221932964 | 1.34741 | 0.3088931076801639 | False | True | True |
| O-group16 | row | excess | 0.09275075587528421 | 0.9922913595731324 | 0.09221688181361767 | 0.00178385 | 51.69542383811289 | True | True | True |
| O-group16 | row | ulpmax | 0.09275075587528421 | 0.9922913595731324 | 128 | 49.0 | 2.6122448979591835 | False | True | True |
| O-group16 | row | batch | 0.09275075587528421 | 0.9922913595731324 | 0.005849547784153641 | 0.0008537266560393401 | 6.851780652242035 | True | True | True |


## CANDIDATE bounds and both margins (copied; not deployable)

| unit:statistic | candidate | noise-side margin | defect-side margin |
|---|---|---|---|
| block:bias | 0.13006355417869633 | 3.570310470136493 | 3.570310470136492 |
| row:excess | 0.012825797621326398 | 7.1899529788527055 | 7.189952978852705 |
| block:excess | 0.0027003357246708883 | 8.994283426831903 | 8.994283426831904 |
| block:ulpmax | 12.727922061357855 | 2.1213203435596424 | 2.121320343559643 |
| row:batch | 0.0022347068866202164 | 2.6175906196810144 | 2.617590619681014 |
| block:batch | 0.00206384266627623 | 2.417451360662595 | 2.417451360662595 |



## Failed gates and abnormalities (copied by script)

Final exit 1 is a negative result, with THREE failed requirements: C1, C2, and Q-row separation. The frozen summary prints C1/C2 first by verdict precedence. Bias viability yes applies only to Q-expert, K-expert and K-expert-neg on iso1024 blocks; it does not override any failed gate. No patch, new threshold, second launcher run or further start was attempted.

REFUTES instance, full precision:
```json
[
  {
    "item": "L59.r2",
    "case": "iso32",
    "gate": "expert",
    "worst_row": 17,
    "dominant": 401,
    "share": 0.1162932936335675,
    "m0d_dom_steps": 2,
    "stock_dom_steps": 2,
    "m0d_equals_stock_at_dom": true,
    "others_differing": 770,
    "others_sig_2plus": 11,
    "value": 0.004225351556158592,
    "cf_all_one_step": 0.003563841200719129,
    "cf_dominant_only": 0.004225351556158592,
    "bound": 0.0028,
    "fails": true,
    "dominant_alone_explains": false,
    "one_step_explains": false,
    "class": "REFUTES"
  }
]
```

Unresolved stock gate failure, full precision:
```json
[
  {
    "item": "L59.r2",
    "case": "iso32",
    "gate": "expert",
    "value": 0.0042254642926181,
    "cf_value": 0.0035639481287057465,
    "bound": 0.0028,
    "cf_passes": false
  }
]
```

Stock failed the same named gate on 11 of the 25 original instances; over ALL cases it failed 12 gates. M0d failed 27 gates over all cases; the original cause inventory is 25. Additional gates on the new iso1024 inputs are retained below. No negative result assigns the fault to M0d or the oracle; the refuting dominant element is shared by stock and M0d, both two steps from the oracle.

Additional gates outside the original 25:
```json
{
  "m0d": [
    {
      "item": "L31.r0",
      "case": "iso1024",
      "gate": "row",
      "value": 0.0054281320747527504,
      "cf_value": 0.00217541396977547,
      "bound": 0.0052,
      "cf_passes": true
    },
    {
      "item": "L31.r3",
      "case": "iso1024",
      "gate": "row",
      "value": 0.005434457982489045,
      "cf_value": 0.0029133364236101564,
      "bound": 0.0052,
      "cf_passes": true
    }
  ],
  "stock": [
    {
      "item": "L31.r3",
      "case": "iso1024",
      "gate": "row",
      "value": 0.005434458818867703,
      "cf_value": 0.002913338267432622,
      "bound": 0.0052,
      "cf_passes": true
    }
  ]
}
```

Stock A/A was bit-equal on 316 of 378 cases, and differed on 62. This is an observed outcome, not a deterministic-stock claim. Detailed cases are in final_analysis.json.

All 21 items reproduced; all warm/measure stages exited 0. All six achieved-dose gates passed, including same_build for K-scale16. Q-row had valid achieved dose 0.974609375 steps but no statistic reached R=4 (best: excess 1.0476026927729842). This is a detector-separation failure at a valid dose, not an invalid fixture.

Offline summary recomputation on a private copy returned exit 1 and matched every summary field except its generated timestamp. Raw results were not changed.

The final remote inventory has 89 files / 8,518,911 bytes. The remotely deleted incremental fetch/fetcher.pid is preserved under ops/incremental_only_files/raw_results/fetch/fetcher.pid. No missing or changed expected file. Remote container and scratch were independently confirmed absent, sampler stopped, operator directory fetched then removed.

The initial permission-only Docker probe printed its standard no-driver warning because it deliberately ran without GPU access. The actual gate used the H200 GPU and all three measured stages exited 0. Startup SSH-not-ready failures were recovered; source upload and all post-readiness transport/fetch commands succeeded first attempt. No preemption occurred.

Largest finished local artifacts and extension/size/token-presence safety receipt: local_results_safety.json. VM final state STOPPED, HOLD_START restored byte-for-byte, CLEANUP_COMPLETE verified; keeper/watchdog timers remain disabled/inactive.


## Final operator handback

2026-11-04 20:05:35 UTC after date -u. All 89 fetched raw file hashes rechecked locally against the final remote SHA256 inventory: exact match. All reviewed operator/report script seals still match.

Abnormal outcomes: C1 and C2 refuted at L59.r2 iso32; Q-row valid dose but insufficient separation. Stock A/A not bit-stable in 62/378 cases; two extra M0d iso1024 gate failures; one extra stock gate failure outside the original 25, all retained. The incremental-only fetcher.pid is preserved separately. No preemption, source-sync failure, fetch failure, missing/changed final file or cleanup failure. No patch, rerun or further start.

Largest local files at handback (bytes, both results and ops):

| bytes | file |
|---|---|
| 831935 | h200/results/gate_ops_20261104T190317Z/local_sync_sha256.txt |
| 483723 | h200/results/gate_ops_20261104T190317Z/local_sync_verify.stdout |
| 483723 | h200/results/gate_ops_20261104T190317Z/immediate_local_sync_verify.stdout |
| 482565 | h200/results/gate_ops_20261104T190317Z/remote_sync_verify.attempt1.stdout |
| 467259 | h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r4.json |
| 460025 | h200/results/gate_ops_20261104T190317Z/sync_files.txt |
| 375499 | h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L31.r3.json |
| 283717 | h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L31.r4.json |
| 282631 | h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r5.json |
| 280602 | h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L2.r1.json |

Artifacts:

- Operator report / derived CSVs / safety receipts: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/gate_20261104T190317Z
- Frozen fetched raw measurements: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/gate_20261104T190317Z/raw_results
- Operator source, SESSION_DIFF.md, reviews, fuse/shutdown receipts, sampler and quarantined PID: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/gate_ops_20261104T190317Z
- Remote raw results retained at /home/okc/MuseSparkKernelChallenge/h200/results/gate_20261104T195516Z_sdTvpp; remote weight scratch, container and newly-created operator directory are absent.

**Final VM state STOPPED (fresh cloud confirmation at 20:04:36 UTC); HOLD_START restored byte-for-byte; CLEANUP_COMPLETE verified. Keeper/watchdog timers disabled and inactive. Both authorized starts consumed; no third start under this approval.**

