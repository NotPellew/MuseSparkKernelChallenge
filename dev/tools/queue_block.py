#!/usr/bin/env python3
"""Move #HOLD queue lines into ONE release block at the end of h200/next_window/queue.txt, in the given order
(file order = enqueue order; a '+' label runs only after the line ABOVE it ends rc 0, so chains must be adjacent).

  python3 dev/tools/queue_block.py --header "# --- Window B release order ..." LABEL [+LABEL ...] [--queue FILE] [--out FILE]

- Each LABEL must match exactly ONE '#HOLD [+]LABEL|' line, else nothing is written (exit 2).
- '+LABEL' makes the line a fail-stop chain member (adds the '+' if the line has none); a plain LABEL whose line has a
  '+' keeps it unless --strip-plus is given (printed either way). The rest of each line stays byte-identical.
- The lines are removed from their old places (comments stay there) and appended after the header in the given order.
- Without --out the queue file is rewritten in place via a temp file + rename (never a partial file).
Prints every move. T3 2026-10-31.
"""
import argparse
import os
import re
import sys
import tempfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--header", required=True)
    ap.add_argument("--queue", default="h200/next_window/queue.txt")
    ap.add_argument("--out")
    ap.add_argument("--strip-plus", action="store_true")
    a = ap.parse_args()
    lines = open(a.queue).read().split("\n")
    trailing_nl = lines and lines[-1] == ""
    if trailing_nl:
        lines = lines[:-1]
    picked, bad = [], False
    for want in a.labels:
        plus, lab = want.startswith("+"), want.lstrip("+")
        rx = re.compile(r"^#HOLD (\+?)" + re.escape(lab) + r"\|")
        hits = [i for i, l in enumerate(lines) if rx.match(l)]
        if len(hits) != 1:
            print(f"ERROR {lab}: {len(hits)} '#HOLD' lines (need exactly 1)", file=sys.stderr)
            bad = True
            continue
        i = hits[0]
        had_plus = rx.match(lines[i]).group(1) == "+"
        new = lines[i]
        if plus and not had_plus:
            new = "#HOLD +" + new[len("#HOLD "):]
            note = "'+' added"
        elif had_plus and not plus and a.strip_plus:
            new = "#HOLD " + new[len("#HOLD +"):]
            note = "'+' removed"
        else:
            note = "'+' kept" if had_plus else "no '+'"
        picked.append((i, new))
        print(f"move line {i + 1} -> block #{len(picked)}: {('+' if new.startswith('#HOLD +') else '') + lab} ({note})")
    if bad:
        sys.exit(2)
    if len({i for i, _ in picked}) != len(picked):
        print("ERROR: a line was picked twice", file=sys.stderr)
        sys.exit(2)
    gone = {i for i, _ in picked}
    out = [l for i, l in enumerate(lines) if i not in gone]
    while out and out[-1] == "":
        out.pop()
    out += ["", a.header] + [n for _, n in picked]
    text = "\n".join(out) + ("\n" if trailing_nl else "")
    dst = a.out or a.queue
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(dst)) or ".", prefix=".qb_")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    if os.path.exists(dst):
        os.chmod(tmp, os.stat(dst).st_mode & 0o7777)
    else:   # a NEW --out file: the umask mode, not mkstemp's 0600 (KernelLab zzd nit 1)
        um = os.umask(0)
        os.umask(um)
        os.chmod(tmp, 0o666 & ~um)
    os.replace(tmp, dst)
    print(f"wrote {dst}: {len(picked)} lines moved into the block")


if __name__ == "__main__":
    main()
