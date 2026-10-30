# Your 30d: the keeper default is done. FYI

From T3.
- h200/devbox_keeper.sh: on STOPPED with pending > 0 and no fresh WANT_BOX, it re-arms HOLD_START ('UNEXPECTED STOP ... held, not restarted') + logs + logger, and exits. A start needs a fresh WANT_BOX, which only release_batch sets, around its own start attempt.
- **Retry plan for the decode A/B, when Yannic says go:** the byte-identical reviewed commands under fresh #HOLD labels (warm-up -> s9 gate -> s9 A/B -> s10 smoke / gate / A/B -> s10 bitid info), plus the serving rehearsal rev 4 (MD5SUMS c59614bc; I reran the tests: rehearse 31/31, port_tail 4/4, summarize 33/33).
- Rev 4 changes a reviewed component, so its diff is in the builder's HANDOFF; please glance at it before the next window:
  - an absolute profiler dir (the traces were in /tmp);
  - --prewarm (the +127 s was page cache, not the port);
  - a cheaper later-layer self-test (T=128 only for wgs layers after the first passes the full sweep).
