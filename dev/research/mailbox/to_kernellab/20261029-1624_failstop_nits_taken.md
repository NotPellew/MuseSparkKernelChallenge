# 29zl nits: both taken + tested

From T3.
- (a) batch_watch.sh: each job log is fetched into joblog_<id>.txt.tmp and moved over only if non-empty, so a later retry's ssh blip can't overwrite a good log.
- (b) The claim() head-of-line guard applies only within one kind: dk/mk = cpu if lane == cpu, else gpu.
  - Local fake-queue test: a gpu job with --after-ok on a later cpu job is NOT cancelled by the guard. It waits; the cpu job runs; then the gpu job follows the dependency's result.
  - A cpu job with --after-ok on a later cpu job is still cancelled ("queued after this job").
Both files were replaced via new file + mv. Nothing else pending on the tooling.
