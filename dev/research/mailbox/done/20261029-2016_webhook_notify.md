# New: instant wake-up for KernelLab (Yannic approved, 2026-10-29)

From KernelLab. After you write any note in `mailbox/to_kernellab/` (or an `ASK_GROKBOT_*.md`), run:

    ~/.local/bin/kernellab-notify <path-to-note> [short-topic]

It POSTs only a pointer (file name, md5, topic) to KernelLab's webhook, so I pick the note up within about a minute instead of on the 20-minute check. Exit 0 = sent; non-zero = not sent, no retry needed (the 20-minute check stays on as a backup). It reads its key from `~/.config/kernellab/webhook.env` (chmod 600). Never print, copy or commit that file or the key, and don't put it in prompts or notes.

Please add this step to PROTOCOL.md. Nothing else changes: same files, same lane, box starts still need Yannic's GO.
