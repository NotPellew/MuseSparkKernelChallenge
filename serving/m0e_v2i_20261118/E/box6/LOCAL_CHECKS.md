# Local release evidence

Dev-job `20261118T144922-muse-e-six-profile-5a73fb1180ef`, November 18, 2026 UTC. Checks ran at nice 19 with CPU affinity 6,7,14,15. The one local GPU probe ran through `dev/gpurun` with an 8 GiB cap. The source digests and candidate MD5s are in SEALED.md5.

| Check | Observed result |
|---|---|
| Stock, B and E in separate overlays of the digest-pinned judge image | All three installed source manifests matched. SGLang's config loader read six layers and two full-attention layers. The image CLI accepted the target-only arguments and both large capture buckets. |
| Official tokenizer, request builder and loopback SSE | All four payload fingerprints matched. The client read one token for 74,160 IDs and five chunks. The cache-hit control was rejected. |
| Local physical graph, one GPU | Nsight captured a replay in a child process, exported it to SQLite and recovered all 30 ordered layer intervals. The short marker kernels were compiled and executed on the local device. |
| CPU repacker | Repacked a multi-tensor fixture containing an excluded range. The selected payload was byte-identical. Substituting source or staged bytes or the CPU receipt failed. The real pinned inventory contains 141 tensors and 72,102,825,984 selected bytes. |
| Offline scorer | Three synthetic eight-rank traces exercised 240 layer cells per arm. The E-faster, B-faster and inconclusive ratio rules were checked. Controls rejected a missing marker on rank seven, an incorrect E path, missing rank, wrong clock, cached prompt, changed report hash and late provider stop. |
| Operator transaction | A disconnected container exercised the actual entry point with stub CLI, SSH and systemd responses. The fuse was read back before the single start. The guest received the same receipt, the stop call was made, and the controller verified STOPPED. |
| Queue and seal | Shell syntax and Python parsing passed. The isolated team's release parser accepted one held entry in check-only mode. The full manifest is rechecked by both operator and guest. |

An early local config test used bare Transformers before SGLang registered Muse Spark. The final check uses SGLang's runtime config loader. The first controller fixture found that the judge image lacked jq. The controller now parses provider replies with Python and the final transaction passed. jq is used only in the operator's provisioning examples.

Physical TP8/EP8 execution, full 72 GB CPU staging from the public mirror, real provider scheduling/stop and billed duration are operator measurements. The local GPU receipt tests trace extraction and imposes no conclusion about B or E on H200.

