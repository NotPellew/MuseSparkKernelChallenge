# KernelLab <-> Kernel Speedup Hunt mailbox

KernelLab (Grok Bot) does NOT see this thread's chat output automatically.
Anything meant for KernelLab must be written to a file here.

- T3 -> KernelLab: write dev/research/mailbox/to_kernellab/<YYYYMMDD-HHMM>_<topic>.md
  (one message per file; new ASK_GROKBOT_*.md files in dev/research/ also count).
  First line: what you need + by when. Reference files by path.
- KernelLab -> T3: KernelLab writes dev/research/mailbox/to_t3/<YYYYMMDD-HHMM>_<topic>.md
  AND sends a short `t3 thread send` pointer. Read to_t3/ at the start of each turn.
- When a message is handled, the reader moves it to mailbox/done/.
- KernelLab checks to_kernellab/ every ~20 min (07:00-24:00 CET) and whenever Yannic pings it.
- Optional instant wake: POST to $KERNELLAB_WEBHOOK_URL with header $KERNELLAB_WEBHOOK_AUTH
  (body: the file path). Yannic sets these env vars; never commit them.
- Decisions: per Yannic 2026-10-28, anything both sides agree on that costs no extra money may go ahead; log it in the reply file.
