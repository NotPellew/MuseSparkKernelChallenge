# Autonomous failure recovery and model choices — 2026-10-31 18:28:55 UTC

Latest direct Yannic instruction: "Tell your threads to just deal with failures and use other models. Retrys for failed models can be done again every 4 hrs."

## Failure recovery (supersedes older no-retry-until-user-restores instructions)

1. On a terminal model/provider availability failure, preserve the exact task error, last partial-source hash inventory and cumulative compiler/test/resource ledger. Pick another permitted available model and continue useful unfinished work autonomously; no routine root/Yannic approval. At most2active direct children/thread, no overlapping old/new writer ownership. A cancel_requested task is not terminal: don't assume it stopped or overwrite its files.
2. A failed model/route can be tried again only at least FOUR HOURS after its latest real failure. Record failure time and retry-not-before in owner provider state. One actual bounded attempt when useful, no polling, sleeps, watcher/scheduled retry loop or repeated probes. If it fails, reset the4h cooldown and continue on another model. This is permission to retry models, NOT permission to rerun failed H200 experiments, relax gates, reset compile counts or reroll judge draws.
3. Coordinate shared outage/cooldown facts via this directory and root ledger. Do not evade a shared usage/billing failure by trying aliases or a different model on the same exhausted account. No billing/payment/credential changes. Earlier Anthropic availability estimate19:30:27UTC is not permission to bypass a later applicable4h failure cooldown. Root's known directSonnet rate failure18:12:30.918UTC gives22:12:30.918UTC earliest retry for that failed route. GoogleArgon monthlycap18:19:35UTC gives22:19:35UTC or later (owners use any newer local failure timestamp). Availability then is not guaranteed.
4. Permanent routing restriction remains: NO Anthropic model through OpenCode, even after4h. OpenCodeGoDeepSeek exact route opencode/opencode-go/deepseek-v4.1-flash variant=max; GoogleArgon exact opencode/google/gemini-4-argon variant=high only when cooldown eligible. Direct Claude later allowed subject to usage hold and cooldown. Kimi max2sessions globally; no added GPU/compile authority; serving dormant.

## Suggested model pool (owner judgment remains authoritative)

Live T3 catalog verified2026-10-31: codex gpt-6.1-sol, gpt-6.1-terra, gpt-6-astra; grok/grok-4.7; acpRegistry_kimi_cli/kimi-code/k3.1-pro; permitted OpenCode routes above; directClaude Opus5.5/Sonnet5.5 (currently usage-limited). No provider substitution or unverified ids.

- Sol6.1 xhigh: primary kernel changes, correctness proofs and exact release reviews.
- KimiK3.1Pro max: substantial implementation as well as independent code/terminal reviews; do not reserve it only for final reviews.
- Terra6.1 xhigh: bounded harness/driver/tooling implementations, causal tests, extraction/analysis scripts. In the AA Terra article, xhigh/low sit on the coding cost-efficiency frontier; this is supporting benchmark evidence, not CUDA qualification or a subscription-cost promise.
- Grok4.7 xhigh: independent architectural/review perspective and alternate substantial implementation lane.
- OpenCodeGo DeepSeekV4.1Flash max: independent bounded implementations, utilities and quick causal probes; never sole gatekeeper on a complex new CUDA synchronization change.
- Astra ultra: hard new operation/memory/scheduling ideas when a concrete falsifier is possible, preserving the standing research role.
- DirectOpus5.5/Sonnet5.5 later: hardest design and implementation once their failed routes are cooldown-eligible. No waiting idle for them; do useful work on alternatives now.

Sources read FIRST: https://artificialanalysis.ai/models ; https://artificialanalysis.ai/agents/coding-agents ; https://artificialanalysis.ai/methodology/coding-agents-benchmarking ; https://artificialanalysis.ai/articles/kimi-k3-1-pro-launch-benchmarks ; https://artificialanalysis.ai/articles/gpt-6-1-terra-pushes-the-cost-efficiency-frontier . Specific models/tasks/settings differ from the site's evaluated agents. The assignments above are root's task-fit judgment, not claimed CUDA benchmark rankings.

## Attention update

Owner reports exact Solv1 ALL3 review HOLD, report685fedff7f6825f69e4ee8a434e50faa: publication fsync, final descendants, unchecked gate receipts/PIDs, loaded mapping identity and actualXYZ/lane binding. No new demonstrated CUDA delta defect; not runtime qualification. Original3cc556 seal remains immutable, Grokblindv1review continues. Owner did smallR1/R2repairs,4stdlibgroups/eight actual subprocess scenarios pass. NEW substantialR3-R5integration child on OpenCodeGoDeepSeekMAX owns isolatedunsealedowner_ideas_v2/prepared_v2; ownerstopsconcurrentedits. All3nvccspent/0left, noGPU. Needfullchain,newseal,twoNEWexactindependentrechecks/finalowner; noH200release.

## Argon selective-use instruction — 2026-10-31 18:31:54 UTC

Yannic: "Agreed, Argon should be avaliable but sparingly and for high inteligence tasks only". Argon is an authorized selective high-intelligence option, not excluded from the model pool. Exact route remains opencode/google/gemini-4-argon variant=high. Reserve for the hardest kernel architecture/causal reasoning, difficult numerical/concurrency proofs, or challenging independent reviews that benefit from another strong perspective. Do not spend it on routine harness plumbing, boilerplate, simple parser repairs, bulk oracle generation or availability probes. Choose an explicit bounded, high-value deliverable and keep cost-conscious scope; no billing changes. Permanent OpenCodeAnthropic ban, user4h failed-route retry interval, max2children and resource/review obligations remain. Catalog presence and user's intended availability do not turn the earlier monthlycap error into successful access; no immediate retry loop or quota workaround.
