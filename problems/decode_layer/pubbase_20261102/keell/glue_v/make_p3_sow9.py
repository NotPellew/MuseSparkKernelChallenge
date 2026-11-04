#!/usr/bin/env python3
"""p3_sow9 = p3_sow8 (md5 0b197a54) + the two fixes for Kimi's submit review REVIEW2_kimi_p3sow8.md (T3, 2026-11-03).

L1 (Kimi B1): the line that pointed at UPSTREAM_LICENSE / UPSTREAM_NOTICE is replaced by both texts verbatim as
    comments, so the one-file public submission carries the keell0renz NOTICE (copyright line, ZhimaoL/sglang,
    Madhavan113/ParadigmKernelChallenge and the other entries) and the Apache License 2.0 text itself.
J1 (Kimi B2): V5's prepare waits for its nvcc build thread without a timeout (warm.join()), so no build/import work
    can outlive prepare(). The 230 s fallback branch is gone; a build failure still leaves the cuBLASLt plans.

No other byte changes. Exact-once replacements; the parent's md5 is asserted.
--nov6: the same fixes on p3_sow7 (md5 a9bbabcb, = p3_sow8 without V6), output cand_keell_p3_sow9n.py.
Usage: python3 -I make_p3_sow9.py [--nov6] [--check]
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
KEELL = HERE.parent
NOV6 = "--nov6" in sys.argv
PARENT = KEELL / ("cand_keell_p3_sow7.py" if NOV6 else "cand_keell_p3_sow8.py")
PARENT_MD5 = "a9bbabcb4e5469279c65ee7ebe6fa56c" if NOV6 else "0b197a54a025bcbea7cd4bf7467d3865"
OUT = KEELL / ("cand_keell_p3_sow9n.py" if NOV6 else "cand_keell_p3_sow9.py")
LIMIT = 1_000_000


def comment(text):
    return "".join(("# " + ln).rstrip() + "\n" for ln in text.splitlines())


def once(src, old, new, tag):
    n = src.count(old)
    assert n == 1, f"{tag}: expected 1 match, found {n}"
    return src.replace(old, new)


def main():
    raw = PARENT.read_bytes()
    assert hashlib.md5(raw).hexdigest() == PARENT_MD5, "parent md5 mismatch"
    src = raw.decode("utf-8")

    notice = (KEELL / "UPSTREAM_NOTICE").read_text("utf-8")
    lic = (KEELL / "UPSTREAM_LICENSE").read_text("utf-8")
    l1_old = "# Retained upstream notices below; see UPSTREAM_LICENSE and UPSTREAM_NOTICE.\n"
    l1_new = ("# Retained upstream notices below. The NOTICE file of github.com/keell0renz/muse-open-kernel-challenge\n"
              "# (commit 8e30e1be994db4310794b8d04e90d18d895deb84), verbatim:\n"
              "# ----- BEGIN upstream NOTICE -----\n" + comment(notice) + "# ----- END upstream NOTICE -----\n"
              "# The Apache License 2.0 under which that repository (and this file) is licensed, verbatim:\n"
              "# ----- BEGIN Apache License 2.0 -----\n" + comment(lic) + "# ----- END Apache License 2.0 -----\n")
    src = once(src, l1_old, l1_new, "L1")

    j1_old = (
        "    if warm is not None:\n"
        "        warm.join(timeout=max(0.0, NP5_JOIN_S - (_np5_time.time() - t0)))\n"
        "        if warm.is_alive():\n"
        "            print(f\"[np5] builds not done at {_np5_time.time() - t0:.0f}s: cuBLASLt plans stay\", flush=True)\n"
        "        else:\n"
        "            try:\n"
        "                _np5_adopt(weights, st)\n"
        "            except BaseException as ex:  # noqa: BLE001  (any failure leaves the parent's routes)\n"
        "                st[\"np5\"] = {}\n"
        "                print(f\"[np5] adopt failed: {ex!r}\"[:200], flush=True)\n"
        "                try:\n"
        "                    torch.cuda.synchronize()\n"
        "                except Exception:  # noqa: BLE001\n"
        "                    pass\n")
    j1_new = (
        "    if warm is not None:\n"
        "        warm.join()   # p3_sow9 J1: no build or import work outlives prepare()\n"
        "        try:\n"
        "            _np5_adopt(weights, st)\n"
        "        except BaseException as ex:  # noqa: BLE001  (any failure leaves the parent's routes)\n"
        "            st[\"np5\"] = {}\n"
        "            print(f\"[np5] adopt failed: {ex!r}\"[:200], flush=True)\n"
        "            try:\n"
        "                torch.cuda.synchronize()\n"
        "            except Exception:  # noqa: BLE001\n"
        "                pass\n")
    src = once(src, j1_old, j1_new, "J1")
    src = once(src, "NP5_JOIN_S = 230.0    # prepare seconds after which V5 stops waiting for its two builds (the cuBLASLt plans stay)\n",
               "NP5_JOIN_S = 230.0    # unused since p3_sow9 J1 (prepare joins the V5 build thread without a timeout)\n", "J2")
    src = once(src, "# okc: problem=muse_decode_layer\n",
               "# okc: problem=muse_decode_layer\n"
               + ("# NotPellew p3_sow9n (generator keell/glue_v/make_p3_sow9.py --nov6, 2026-11-03): parent keell/cand_keell_p3_sow7.py\n"
                  "# (md5 a9bbabcb, no V6) + L1" if NOV6 else
                  "# NotPellew p3_sow9 (generator keell/glue_v/make_p3_sow9.py, 2026-11-03): parent keell/cand_keell_p3_sow8.py\n"
                  "# (md5 0b197a54) + L1")
               + " (upstream NOTICE and Apache-2.0 text embedded below) + J1 (V5's prepare joins its build\n"
               "# thread without a timeout).\n", "H1")

    out = src.encode("utf-8")
    assert len(out) < LIMIT, f"size {len(out)} >= {LIMIT}"
    md5 = hashlib.md5(out).hexdigest()
    if "--check" in sys.argv:
        print(f"check: {md5} {len(out)} bytes (not written)")
        return
    OUT.write_bytes(out)
    print(f"wrote {OUT.name}: {md5} {len(out)} bytes")


if __name__ == "__main__":
    main()
