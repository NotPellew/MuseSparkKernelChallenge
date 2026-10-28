#!/usr/bin/env python3
"""Judge-nvcc 13.0 SASS of prefill moe_fused_persistent<0>.

Compiles cand_vj_base, cand_vj_hard2 (empty asm clobber), and cand_vj_hard2b
(empty macro body) with /usr/local/cuda, which is CUDA 13.0 inside okc_dev.
Nothing is launched. Writes problems/prefill_layer/rebase/sass13/report.txt.

Questions the report answers:
  (a) In 13.0's base, is any LDS of a released stage scheduled after its empty arrive?
  (b) What does hard2's empty asm volatile("" ::: "memory") change versus base
      (DEPBAR gsb0 0x1 vs 0x0, loads, instruction mix, C7513)?

A post-arrive vector LDS is a later k-block of a slot already in flight when its
address base matches a vector LDS in the previous 400 instructions at a smaller
immediate. A released-stage sink is a vector LDS after SYNCS.ARRIVE whose base
was not loaded that way (new base, same offset, or a smaller offset). Scalar LDS
after an arrive are flag polls, counted separately. The same test is run on PTX
ld.shared / ldmatrix versus mbarrier.arrive.shared.

This file does not freeze anything and does not edit the candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REBASE = ROOT / "problems" / "prefill_layer" / "rebase"
OUT = REBASE / "sass13"
FILES = {
    "base": REBASE / "cand_vj_base.py",
    "hard2": REBASE / "cand_vj_hard2.py",
    "hard2b": REBASE / "cand_vj_hard2b.py",
}
PLAN = "__global__ void moe_plan_kernel"
INST_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s*(.*?);")
LOOKBACK = 400
FORWARD = 48


def extract_cuda(py_path: Path) -> str:
    text = py_path.read_text(encoding="utf-8")
    mark = "_CUDA_SRC = r'''"
    i = text.index(mark) + len(mark)
    j = text.index(PLAN, i)
    src = text[i:j].rstrip() + "\n\n"
    if "namespace okc_moe {" not in src:
        raise SystemExit(f"{py_path.name}: namespace okc_moe missing before {PLAN}")
    if "moe_fused_persistent" not in src:
        raise SystemExit(f"{py_path.name}: moe_fused_persistent missing from the truncated TU")
    src += "template __global__ void moe_fused_persistent<0>(FusedArgs);\n}  // namespace okc_moe\n"
    return src


def check_sources(srcs: dict[str, str]) -> None:
    if "NP_READ_PROXY_FENCE" in srcs["base"]:
        raise SystemExit("base unexpectedly contains NP_READ_PROXY_FENCE")
    if 'asm volatile("" ::: "memory")' not in srcs["hard2"]:
        raise SystemExit("hard2 is missing the empty asm clobber; this job must compile that file")
    if 'asm volatile("" ::: "memory")' in srcs["hard2b"]:
        raise SystemExit("hard2b still has asm volatile(\"\" ::: \"memory\"); refusing to compile it as hard2b")
    if "#define NP_READ_PROXY_FENCE()\n" not in srcs["hard2b"]:
        raise SystemExit("hard2b 13.0 branch is not an empty #define NP_READ_PROXY_FENCE()")
    if "NP_READ_PROXY_FENCE();" not in srcs["hard2b"]:
        raise SystemExit("hard2b dropped the rel_sync call")
    fence = "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;"
    if fence not in srcs["hard2"] or fence not in srcs["hard2b"]:
        raise SystemExit("the nvcc >= 13.4 fence branch is missing")


def opcode(txt: str) -> str:
    body = re.sub(r"^@\S+\s+", "", txt.strip())
    return body.split()[0]


def mem_operand(txt: str):
    m = re.search(r"\[([^\]]+)\]", txt)
    if not m:
        return None
    addr = re.sub(r"\s+", "", m.group(1))
    imm = 0
    im = re.search(r"\+0x([0-9a-fA-F]+)$", addr)
    if im:
        imm = int(im.group(1), 16)
        addr = addr[: im.start()]
    return addr, imm


def is_vector(op: str) -> bool:
    return op.startswith("LDS.") or op.startswith("LDSM")


def is_shared_load(op: str) -> bool:
    return op == "LDS" or is_vector(op)


def parse_sass(text: str):
    inst = []
    for line in text.splitlines():
        m = INST_RE.search(line)
        if m:
            inst.append((m.group(1).lower(), m.group(2).strip(), line.rstrip()))
    return inst


def depbar_counts(inst) -> Counter:
    counts: Counter = Counter()
    for _pc, txt, _raw in inst:
        if opcode(txt).startswith("WARPGROUP.DEPBAR"):
            m = re.search(r"gsb0,\s*(0x[0-9a-fA-F]+)", txt)
            counts[m.group(1).lower() if m else "other"] += 1
    return counts


def opcode_counts(inst) -> Counter:
    return Counter(opcode(txt) for _pc, txt, _raw in inst)


def classify_arrives(inst):
    """Return (issues, notes). issues are vector loads that are not later-k continuations."""
    issues = []
    notes = []
    n = len(inst)
    for i, (pc, txt, raw) in enumerate(inst):
        op = opcode(txt)
        if not op.startswith("SYNCS.ARRIVE"):
            continue
        posts = []
        for k in range(i + 1, min(n, i + 1 + FORWARD)):
            op2 = opcode(inst[k][1])
            if op2.startswith("SYNCS.ARRIVE"):
                break
            if is_shared_load(op2):
                posts.append(k)
        if not posts:
            continue
        for k in posts:
            pc2, txt2, raw2 = inst[k]
            op2 = opcode(txt2)
            key = mem_operand(txt2)
            if key is None:
                if is_vector(op2):
                    issues.append((pc, pc2, "NO_ADDR", raw2.strip()))
                continue
            base, imm = key
            prev = None
            for j in range(i - 1, max(-1, i - 1 - LOOKBACK), -1):
                opj = opcode(inst[j][1])
                if is_vector(op2) and not is_vector(opj):
                    continue
                if not is_shared_load(opj):
                    continue
                kj = mem_operand(inst[j][1])
                if kj and kj[0] == base:
                    prev = (inst[j][0], kj[1], i - j)
                    break
            if not is_vector(op2):
                notes.append((pc, pc2, "SCALAR", imm, prev, raw2.strip()))
                continue
            if prev is None:
                tag = "NO_PRIOR_BASE"
            elif prev[1] < imm:
                tag = "LATER"
            elif prev[1] == imm:
                tag = "SAME_OFFSET"
            else:
                tag = "BACKWARD"
            rec = (pc, pc2, tag, imm, prev, raw2.strip())
            notes.append(rec)
            if tag != "LATER":
                issues.append(rec)
    return issues, notes


def consumer_window(inst, radius=14):
    """First SYNCS.ARRIVE followed by LDS.128 at +0x2400, with nearby raw lines."""
    n = len(inst)
    for i, (pc, txt, _raw) in enumerate(inst):
        if not opcode(txt).startswith("SYNCS.ARRIVE"):
            continue
        hit = None
        for k in range(i + 1, min(n, i + 1 + FORWARD)):
            if opcode(inst[k][1]).startswith("SYNCS.ARRIVE"):
                break
            if opcode(inst[k][1]).startswith("LDS.128") and "+0x2400" in inst[k][1].replace(" ", ""):
                hit = k
                break
        if hit is None:
            continue
        start = max(0, i - 3)
        # include the DEPBAR just above the arrive when it sits a few instructions back
        for j in range(i, max(-1, i - 8), -1):
            if opcode(inst[j][1]).startswith("WARPGROUP.DEPBAR"):
                start = j
                break
        end = min(n, hit + radius)
        return [inst[k][2] for k in range(start, end)]
    return []


def ptx_code(text: str):
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.split("//", 1)[0].strip()
        if s:
            out.append((i, s))
    return out


def ptx_ptr(stmt: str):
    m = re.search(r"\[(%r\d+|%rd\d+)([^\]]*)\]", stmt)
    if not m:
        return None
    off = 0
    om = re.search(r"\+(\d+)", m.group(2))
    if om:
        off = int(om.group(1))
    return m.group(1), off


def ptx_block_end(stmt: str) -> bool:
    """Stop at a branch or the next arrive. Do not stop at a join label: nvcc puts the
    consumer's later k-block loads at the label that also skips the arrive when prev < 0,
    and those loads are on the path that did arrive."""
    if stmt.startswith("mbarrier.arrive"):
        return True
    body = stmt.split(None, 1)[-1] if stmt.startswith("@") else stmt
    return body.startswith("bra")


def classify_ptx(text: str):
    code = ptx_code(text)
    issues = []
    notes = []
    fence = sum(1 for _i, s in code if "fence.proxy.async" in s)
    arrives = 0
    for n, (i, stmt) in enumerate(code):
        if not stmt.startswith("mbarrier.arrive.shared"):
            continue
        arrives += 1
        for k in range(n + 1, min(len(code), n + 40)):
            t = code[k][1]
            if ptx_block_end(t):
                break
            if "ld.shared" not in t and "ldmatrix" not in t:
                continue
            key = ptx_ptr(t)
            prev = None
            if key:
                for j in range(n - 1, max(-1, n - 250), -1):
                    tj = code[j][1]
                    if "ld.shared" not in tj and "ldmatrix" not in tj:
                        continue
                    kj = ptx_ptr(tj)
                    if kj and kj[0] == key[0]:
                        prev = (code[j][0], kj[1])
                        break
            if key is None or prev is None:
                tag = "NO_PRIOR"
            elif prev[1] < key[1]:
                tag = "LATER"
            elif prev[1] == key[1]:
                tag = "SAME_OFFSET"
            else:
                tag = "BACKWARD"
            rec = (i, code[k][0], tag, t)
            notes.append(rec)
            if tag != "LATER":
                issues.append(rec)
    return {"fence_ops": fence, "arrives": arrives, "issues": issues, "notes": notes}


def answer_a(issues, notes) -> str:
    scalar = sum(1 for rec in notes if rec[2] == "SCALAR")
    later = sum(1 for rec in notes if rec[2] == "LATER")
    if not issues:
        return (
            f"NO. Every vector LDS/LDSM after a SYNCS.ARRIVE ({later}) shares its address base "
            f"with an earlier vector load of that base at a smaller immediate (lookback {LOOKBACK}). "
            f"Those are later k-blocks of a slot already read before the arrive, not a new base for the "
            f"released stage. Scalar LDS after an arrive: {scalar}."
        )
    return (
        f"INSPECT. {len(issues)} vector shared load(s) after SYNCS.ARRIVE are not later-k continuations "
        f"of a base loaded in the previous {LOOKBACK} instructions. That is the pattern a sunk load of a "
        f"released stage would have. See VECTOR_NOT_LATER."
    )


def answer_a_ptx(ptx) -> str:
    if ptx is None:
        return "no PTX"
    later = sum(1 for rec in ptx["notes"] if rec[2] == "LATER")
    if not ptx["issues"]:
        return (
            f"NO. Every ld.shared/ldmatrix in the 40 instructions after an mbarrier.arrive.shared "
            f"({later} load(s), {ptx['arrives']} arrives) uses a pointer register already loaded before "
            f"that arrive, at a smaller byte offset. fence.proxy ops in PTX: {ptx['fence_ops']}."
        )
    return (
        f"INSPECT. {len(ptx['issues'])} ld.shared/ldmatrix after mbarrier.arrive.shared are not "
        f"later-offset uses of a pointer loaded before the arrive. fence.proxy ops in PTX: {ptx['fence_ops']}."
    )


def fmt_counter(c: Counter) -> str:
    if not c:
        return "none"
    return " ".join(f"{k}={v}" for k, v in sorted(c.items()))


def analyze_one(name: str, sass_text: str, ptx_text: str | None, log_text: str) -> dict:
    inst = parse_sass(sass_text)
    if len(inst) < 1000 or not any("moe_fused_persistent" in line for line in sass_text.splitlines()):
        raise SystemExit(f"{name}: SASS does not look like moe_fused_persistent ({len(inst)} instructions)")
    issues, notes = classify_arrives(inst)
    ops = opcode_counts(inst)
    regs = re.search(r"Used (\d+) registers", log_text)
    spills = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log_text)
    ptx = classify_ptx(ptx_text) if ptx_text else None
    return {
        "name": name,
        "inst": inst,
        "n": len(inst),
        "ops": ops,
        "depbar": depbar_counts(inst),
        "issues": issues,
        "notes": notes,
        "window": consumer_window(inst),
        "regs": int(regs.group(1)) if regs else None,
        "spill_s": int(spills.group(1)) if spills else None,
        "spill_l": int(spills.group(2)) if spills else None,
        "c7513": "C7513" in log_text,
        "answer": answer_a(issues, notes),
        "answer_ptx": answer_a_ptx(ptx),
        "ptx": ptx,
        "lds": {k: ops[k] for k in sorted(ops) if k.startswith("LDS") or k.startswith("LDSM")},
        "arrive": {k: ops[k] for k in sorted(ops) if k.startswith("SYNCS.ARRIVE")},
        "nop": ops.get("NOP", 0),
    }


def delta_line(a: Counter, b: Counter) -> str:
    keys = set(a) | set(b)
    rows = []
    for k in keys:
        d = b[k] - a[k]
        if d:
            rows.append((abs(d), d, k))
    rows.sort(reverse=True)
    if not rows:
        return "opcode counts match"
    return ", ".join(f"{k} {d:+d}" for _a, d, k in rows[:24])


def compile_one(nvcc: str, name: str, src: str) -> dict:
    work = Path("/tmp/sass13") / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "src.cu").write_text(src, encoding="utf-8")
    cmd = [
        nvcc, "-O3", "--use_fast_math", "-std=c++20",
        "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v",
        "src.cu", "-cubin", "-keep", "-o", "k.cubin",
    ]
    proc = subprocess.run(cmd, cwd=work, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = proc.stdout or ""
    (work / "build.log").write_text(log, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(log.splitlines()[-40:])
        raise SystemExit(f"{name}: nvcc exit {proc.returncode}\n{tail}")
    cubin = work / "k.cubin"
    if not cubin.is_file() or cubin.stat().st_size < 10000:
        raise SystemExit(f"{name}: cubin missing or tiny ({cubin})")
    nvdisasm = str(Path(nvcc).with_name("nvdisasm"))
    if not os.path.isfile(nvdisasm):
        nvdisasm = "nvdisasm"
    sass = subprocess.run([nvdisasm, "-c", str(cubin)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if sass.returncode != 0:
        raise SystemExit(f"{name}: nvdisasm exit {sass.returncode}\n{sass.stdout[-2000:]}")
    ptx_path = work / "src.ptx"
    ptx = ptx_path.read_text(encoding="utf-8", errors="replace") if ptx_path.is_file() else None
    blob = cubin.read_bytes()
    info = analyze_one(name, sass.stdout, ptx, log)
    info["md5"] = hashlib.md5(blob).hexdigest()
    info["bytes"] = len(blob)
    info["sass_text"] = sass.stdout
    return info


def write_variant(fh, info, sass_dir: Path | None):
    fh.write(f"## {info['name']}\n")
    fh.write(
        f"cubin md5 {info.get('md5', 'n/a')} bytes {info.get('bytes', 'n/a')} "
        f"instructions {info['n']} regs {info['regs']} spill_stores {info['spill_s']} "
        f"spill_loads {info['spill_l']} C7513 {info['c7513']}\n"
    )
    fh.write(f"DEPBAR gsb0 {fmt_counter(info['depbar'])}\n")
    fh.write(f"LDS {fmt_counter(Counter(info['lds']))}\n")
    fh.write(f"SYNCS.ARRIVE {fmt_counter(Counter(info['arrive']))} NOP {info['nop']}\n")
    fh.write(f"ANSWER_A_SASS: {info['answer']}\n")
    fh.write(f"ANSWER_A_PTX: {info['answer_ptx']}\n")
    if info["issues"]:
        fh.write("VECTOR_NOT_LATER:\n")
        for rec in info["issues"][:24]:
            fh.write(f"  arrive {rec[0]} load {rec[1]} {rec[2]} imm {rec[3]} prior {rec[4]} {rec[5][:160]}\n")
    if info["window"]:
        fh.write("consumer window (first SYNCS.ARRIVE followed by LDS.128 +0x2400):\n")
        for line in info["window"]:
            fh.write(line + "\n")
    ptx = info.get("ptx")
    if ptx and ptx["notes"]:
        fh.write("PTX ld.shared/ldmatrix after mbarrier.arrive.shared:\n")
        for src_line, ld_line, tag, stmt in ptx["notes"][:16]:
            fh.write(f"  arrive_line {src_line} ld_line {ld_line} {tag} {stmt[:160]}\n")
    fh.write("\n")
    if sass_dir is not None:
        sass_dir.mkdir(parents=True, exist_ok=True)
        (sass_dir / f"{info['name']}.sass").write_text(info["sass_text"], encoding="utf-8")


def report(nvcc_line: str, infos: list[dict], dest: Path | None) -> str:
    lines = []
    lines.append(f"MEASURED nvcc: {nvcc_line}")
    lines.append("kernel: moe_fused_persistent<0> only, sm_90a, flags -O3 --use_fast_math -std=c++20")
    lines.append("truncation: _CUDA_SRC cut before moe_plan_kernel, explicit instantiation, namespace closed")
    lines.append("not a freeze. hard2b stays unfrozen until a person reads ANSWER_A on base.")
    lines.append("")
    base = next(i for i in infos if i["name"] == "base")
    by = {i["name"]: i for i in infos}
    both_no = base["answer"].startswith("NO.") and base["answer_ptx"].startswith("NO.")
    detail = base["answer"][4:] if both_no and base["answer"].startswith("NO. ") else base["answer"]
    lines.append(
        "ANSWER_A: " + ("NO (SASS and PTX agree). " if both_no else "SEE THE PER-FILE LINES. ") + detail
    )
    lines.append("ANSWER_A_PTX: " + base["answer_ptx"])
    lines.append("")
    hard2 = by.get("hard2")
    if hard2:
        same = hard2.get("md5") == base.get("md5") and hard2.get("md5") is not None
        if same:
            btxt = "hard2 cubin md5 matches base. The empty asm changed no SASS: DEPBAR, loads, and instruction bytes are the base schedule."
        else:
            btxt = (
                f"hard2 cubin differs from base. DEPBAR base {fmt_counter(base['depbar'])} vs hard2 {fmt_counter(hard2['depbar'])}. "
                f"LDS base {fmt_counter(Counter(base['lds']))} vs hard2 {fmt_counter(Counter(hard2['lds']))}. "
                f"instructions {base['n']} vs {hard2['n']}. C7513 base {base['c7513']} hard2 {hard2['c7513']}. "
                f"regs {base['regs']} vs {hard2['regs']}. opcode delta (hard2-base): {delta_line(base['ops'], hard2['ops'])}."
            )
        lines.append("ANSWER_B: " + btxt)
    h2b = by.get("hard2b")
    if h2b:
        same = h2b.get("md5") == base.get("md5") and h2b.get("md5") is not None
        if same:
            lines.append("ANSWER_H2B: hard2b cubin md5 matches base. The empty macro body is base's machine code on this nvcc.")
        else:
            lines.append(
                "ANSWER_H2B: hard2b cubin differs from base. "
                f"instructions {base['n']} vs {h2b['n']}. DEPBAR {fmt_counter(h2b['depbar'])}. "
                f"opcode delta (hard2b-base): {delta_line(base['ops'], h2b['ops'])}."
            )
    lines.append("")
    text = "\n".join(lines) + "\n"
    if dest is None:
        buf = [text]
        for info in infos:
            # reuse write_variant into a list via a tiny wrapper
            class W:
                def write(self, s):
                    buf.append(s)
            write_variant(W(), info, None)
        return "".join(buf)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        fh.write(text)
        for info in infos:
            write_variant(fh, info, dest.parent)
    return (dest.read_text(encoding="utf-8"))


def nvcc_identity() -> tuple[str, str]:
    nvcc = "/usr/local/cuda/bin/nvcc"
    if not os.path.isfile(nvcc):
        nvcc = shutil.which("nvcc") or ""
    if not nvcc:
        raise SystemExit("nvcc not found")
    proc = subprocess.run([nvcc, "--version"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = proc.stdout or ""
    rel = next((ln.strip() for ln in out.splitlines() if "release" in ln), out.strip())
    if "release 13.0" not in rel:
        raise SystemExit(f"refusing to write a 13.0 report from this compiler: {rel} ({nvcc})")
    return nvcc, rel


def self_test() -> int:
    base_s = Path("/tmp/sass_ord/pf_base/k.sass").read_text(encoding="utf-8")
    hard_s = Path("/tmp/sass_ord/pf_h2/k.sass").read_text(encoding="utf-8")
    base_l = Path("/tmp/sass_ord/pf_base/build.log").read_text(encoding="utf-8")
    hard_l = Path("/tmp/sass_ord/pf_h2/build.log").read_text(encoding="utf-8")
    base_p = Path("/tmp/sass_ord/pf_base/src.ptx").read_text(encoding="utf-8", errors="replace")
    b = analyze_one("base", base_s, base_p, base_l)
    h = analyze_one("hard2", hard_s, None, hard_l)
    print("SELF base DEPBAR", fmt_counter(b["depbar"]), "C7513", b["c7513"])
    print("SELF hard DEPBAR", fmt_counter(h["depbar"]), "C7513", h["c7513"])
    print("SELF", b["answer"])
    print("SELF", b["answer_ptx"])
    print("SELF hard", h["answer"])
    later_stmts = [rec[3] for rec in b["ptx"]["notes"] if rec[2] == "LATER"]
    ok = (
        b["answer"].startswith("NO.")
        and b["answer_ptx"].startswith("NO.")
        and any("+9216" in s for s in later_stmts)
        and b["depbar"].get("0x1") == 12
        and b["depbar"].get("0x0") == 4
        and h["depbar"].get("0x0") == 36
        and h["depbar"].get("0x1", 0) == 0
        and h["c7513"]
        and not b["c7513"]
    )
    # extractor matches the cubin that produced this SASS
    got = extract_cuda(FILES["base"])
    old = Path("/tmp/sass_ord/pf_base/src.cu").read_text(encoding="utf-8")
    if got != old:
        print("SELF extract mismatch", len(got), len(old))
        ok = False
    srcs = {k: extract_cuda(p) for k, p in FILES.items()}
    check_sources(srcs)
    print("SELF sources ok; extract matches /tmp/sass_ord/pf_base/src.cu" if ok else "SELF FAILED")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    nvcc, rel = nvcc_identity()
    srcs = {k: extract_cuda(p) for k, p in FILES.items()}
    check_sources(srcs)
    infos = []
    for name in ("base", "hard2", "hard2b"):
        print(f"COMPILE {name}", flush=True)
        infos.append(compile_one(nvcc, name, srcs[name]))
        print(f"COMPILED {name} md5 {infos[-1]['md5']} inst {infos[-1]['n']}", flush=True)
    text = report(f"{rel} ({nvcc})", infos, OUT / "report.txt")
    sys.stdout.write(text)
    print(f"WROTE {OUT / 'report.txt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
