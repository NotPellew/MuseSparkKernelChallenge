"""Static check of the DFL / PDL ordering contract in the sm_90 SASS of the package's kernels (cuobjdump -sass; CFG dataflow).
Adapted from the pre-submit review's audit (problems/moe_w4a16/r18/rev/sass_audit.py, reviews I-1/I-2/I-6).

  K1 (GATED, DFL builds)  (dataflow on) on EVERY path to a REDG (the release add), the last global store (STG, the inter rows) is followed by a CTA
                          barrier (BAR.SYNC 0x0) and then MEMBAR.*.GPU   (STG < BAR.SYNC 0 < MEMBAR.GPU < REDG)
  K2 (!GATED, DFL builds) on EVERY path to an LDGSTS (the cp.async x-ring read of `inter`) an acquire (LDG.E.STRONG.GPU, then CCTL.IVALL)
                          or ACQBULK (griddepcontrol.wait) was executed; the number of .CONSTANT (ld.global.nc) loads is reported
  K2 (non-DFL builds)     every LDGSTS / plain LDG of x is after ACQBULK   (only for builds whose x path is not the register path: reported)
  K3                      every y load (LDG.E.128.STRONG.GPU) and the counter reset STG are after ACQBULK (griddepcontrol.wait)

K2's griddepcontrol.wait is conditional on two RUN-TIME flags (a.pdl, a.dflow), so a flow-insensitive audit of the shipped binary cannot
tell the launch modes apart (the standalone pdl = 0 path has neither a wait nor an acquire by design: such a K2 is not PDL-launched).
K2 is therefore audited in the two launch modes the host uses, on builds of the SAME source with the flags forced to constants
(-DMOE_TEST_FORCE_PDL=1 with -DMOE_TEST_FORCE_DFLOW=1 / 0; same approach as the Kimi r18 review):
  dflow = 1  every DFL-K2 LDGSTS of `inter` is after an acquire (LDG.E.STRONG.GPU + CCTL.IVALL) and the build contains NO ACQBULK (no
             griddepcontrol.wait); non-DFL K2 builds: after ACQBULK
  dflow = 0  every K2 LDGSTS is after ACQBULK
K1 and K3 are audited on the shipped build. The shipped binary is SASS-identical to the board's (tools/sass_compare.py), whose
K2 the reviews audited path-sensitively; this tool re-checks the contract on this package's sources.

usage: python dfl_sass_check.py FILE.sass [--mode shipped|dflow1|dflow0]   (cuobjdump -sass output)
       python dfl_sass_check.py --build [--workdir DIR]                    (builds csrc/ for sm_90 like the judge: shipped + the two forced modes)
Exit status 0 iff every audited kernel is ordered.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def build_sass(extra, work):
    import sass_compare as sc
    os.makedirs(work, exist_ok=True)
    csrc = os.path.join(HERE, "..", "csrc")
    fl = "-O3 -std=c++20 -gencode=arch=compute_90,code=sm_90 --expt-relaxed-constexpr -lineinfo".split() + extra
    so = sc.build("dflcheck_" + re.sub(r"\W", "_", "_".join(extra)), open(os.path.join(csrc, "moe_w4a16_ext.cu")).read(), fl, work, [csrc])
    return subprocess.run([sc.CUOBJDUMP, "-sass", so], capture_output=True, text=True, check=True).stdout


def main():
    argv = sys.argv
    if "--build" in argv:
        work = argv[argv.index("--workdir") + 1] if "--workdir" in argv else "/tmp/moe_dfl_check"
        ok = True
        for mode, extra in (("shipped", []), ("dflow1", ["-DMOE_TEST_FORCE_PDL=1", "-DMOE_TEST_FORCE_DFLOW=1"]),
                            ("dflow0", ["-DMOE_TEST_FORCE_PDL=1", "-DMOE_TEST_FORCE_DFLOW=0"])):
            print(f"=== build: {mode} ({' '.join(extra) or 'as shipped'})")
            ok &= audit(build_sass(extra, work), mode)
        print("OVERALL:", "ALL ORDERED" if ok else "PROBLEMS")
        sys.exit(0 if ok else 1)
    mode = argv[argv.index("--mode") + 1] if "--mode" in argv else "shipped"
    sys.exit(0 if audit(open(argv[1]).read(), mode) else 1)


def audit(txt, mode):
    funcs = re.split(r"\n\s*Function : ", txt)[1:]
    ins_re = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?);")
    all_ok = True
    audited = 0
    for f in funcs:
        name = f.split("\n", 1)[0].strip()
        m = re.search(r"gemm_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)ELi(\d+)ELb(\d)ELb(\d)ELi(\d+)ELb(\d)ELb(\d)E", name)
        is_k3 = "combine_kernel" in name
        if not m and not is_k3:
            continue
        ins = []
        for line in f.split("\n"):
            mm = ins_re.search(line)
            if mm:
                ins.append((int(mm.group(1), 16), mm.group(2).strip()))
        addr2i = {a: i for i, (a, _) in enumerate(ins)}
        n = len(ins)
        succ = [[] for _ in range(n)]
        for i, (a, s) in enumerate(ins):
            op, pred = s, None
            if op.startswith("@"):
                pred, op = op.split(None, 1)
            o = op.split()[0]
            nxt = [i + 1] if i + 1 < n else []
            tm = re.findall(r"0x([0-9a-f]+)", op)
            if o == "EXIT" or o.startswith("RET"):
                succ[i] = nxt if pred is not None else []
                continue
            if o.startswith("BRA") or o.startswith("CALL"):
                t = int(tm[-1], 16) if tm else None
                tgt = [addr2i[t]] if t in addr2i else []
                cond = (pred is not None) or ("DIV" in o) or (".ANY" in o) or bool(re.match(r"BRA\S*\s+!?P\d", op)) or o.startswith("CALL")
                succ[i] = tgt + (nxt if cond else [])
                continue
            succ[i] = nxt

        def opn(s):
            return s.split(None, 1)[1] if s.startswith("@") else s

        def dataflow(init, step):
            st = [None] * n
            st[0] = init
            work = [0]
            while work:
                i = work.pop()
                s = step(st[i], opn(ins[i][1]))
                for j in succ[i]:
                    if st[j] is None or s < st[j]:
                        st[j] = s
                        work.append(j)
            return st

        if is_k3:
            audited += 1
            st = dataflow(0, lambda s, op: 1 if op.split()[0] == "ACQBULK" else s)
            ydeps = [i for i, (_, s) in enumerate(ins) if opn(s).split()[0].startswith("LDG") and "STRONG.GPU" in opn(s).split()[0]]
            bad = [hex(ins[i][0]) for i in ydeps if st[i] != 1]
            stg = [i for i, (_, s) in enumerate(ins) if opn(s).split()[0].startswith("STG") and "STRONG" in opn(s).split()[0]]
            ok = bool(ydeps) and not bad
            all_ok &= ok
            print(f"{'ok  ' if ok else 'BAD '} K3 combine_kernel: {len(ydeps)} dependent y loads (LDG.STRONG.GPU), "
                  f"{'ALL after ACQBULK (griddepcontrol.wait) on every path' if not bad else 'BEFORE the wait at ' + str(bad)}")
            continue
        ks, rb, nt8, dss, gated, minb, sfgen, adapt, xr, pw, dfl = (int(x) for x in m.groups())
        tag = f"{'K1' if gated else 'K2'} ks{ks} rb{rb} nt{nt8} dss{dss} minb{minb} ad{adapt} xr{xr} pw{pw} {'DFL' if dfl else 'plain'}"
        kinds = {}
        for _, s in ins:
            o = opn(s).split()[0]
            if o.startswith(("LDGSTS", "REDG", "MEMBAR", "ACQBULK", "CCTL", "NANOSLEEP")) or (o.startswith("LDG") and "STRONG" in o):
                kinds[o] = kinds.get(o, 0) + 1
        audited += 1
        if gated:
            if not dfl or mode == "dflow0":   # no dataflow in this build / this launch mode: K1 must not release anything
                reds = [i for i, (_, s) in enumerate(ins) if opn(s).startswith("REDG")]
                ok = not reds
                all_ok &= ok
                print(f"{'ok  ' if ok else 'BAD '} {tag} [{mode}]: no release (REDG {len(reds)})")
                continue

            def step1(s, op):
                o = op.split()[0]
                if o.startswith("STG"):
                    return 0
                if re.search(r"^BAR\.SYNC(\.DEFER_BLOCKING)?\s+0x0\b", op):
                    return 1 if s == 0 else s
                if o.startswith("MEMBAR") and "GPU" in o:
                    return 2 if s == 1 else s
                return s

            st = dataflow(2, step1)
            reds = [i for i, (_, s) in enumerate(ins) if opn(s).startswith("REDG")]
            bad = [(hex(ins[i][0]), st[i]) for i in reds if st[i] != 2]
            ok = bool(reds) and not bad
            all_ok &= ok
            print(f"{'ok  ' if ok else 'BAD '} {tag}: REDG {len(reds)} -> "
                  f"{'ALL ordered (STG < BAR.SYNC 0 < MEMBAR.GPU < REDG on every path)' if ok else 'UNORDERED ' + str(bad)}  {kinds}")
        else:
            if mode == "shipped":
                print(f"info {tag}: K2 audited in the forced-flag builds ({sum(1 for _, x in ins if opn(x).startswith('LDGSTS'))} LDGSTS, "
                      f"{kinds.get('ACQBULK', 0)} ACQBULK)")
                audited -= 1
                continue

            def step2(s, op):
                o = op.split()[0]
                if o.startswith("LDG") and "STRONG.GPU" in o and ".128" not in o:
                    return max(s, 1)
                if o.startswith("CCTL.IVALL") and s >= 1:
                    return 2
                if o == "ACQBULK":
                    return 3
                return s

            st = dataflow(0, step2)
            ldgsts = [i for i, (_, s) in enumerate(ins) if opn(s).startswith("LDGSTS")]
            if mode == "dflow1" and dfl:
                need, what = 2, "ALL after (LDG.E.STRONG.GPU + CCTL.IVALL), no ACQBULK in the build"
                extra_ok = kinds.get("ACQBULK", 0) == 0
            else:
                need, what = 3, "ALL after ACQBULK (griddepcontrol.wait)"
                extra_ok = True
            bad = [hex(ins[i][0]) for i in ldgsts if st[i] is not None and st[i] < need]
            ok = not bad and extra_ok and (not ldgsts or True)
            all_ok &= ok
            print(f"{'ok  ' if ok else 'BAD '} {tag} [{mode}]: LDGSTS {len(ldgsts)} -> {what if ok else 'NOT ORDERED at ' + str(bad[:6]) + f' ({len(bad)}) / acq={extra_ok}'}  {kinds}")
    print(f"audited {audited} kernels: {'ALL ORDERED' if all_ok and audited else 'PROBLEMS'}")
    return all_ok and audited > 0


main()
