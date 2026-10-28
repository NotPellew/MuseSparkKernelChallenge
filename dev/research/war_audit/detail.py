"""Print every SYNCS.ARRIVE that has shared loads in flight (preflight inflight_at_arrive rule), with the loads."""
import importlib.util, sys, collections
spec = importlib.util.spec_from_file_location("pf", "dev/tools/preflight.py"); pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
seen = collections.Counter()
for path in sys.argv[1:]:
    for name, instrs in pf.parse_sass(open(path).read()).items():
        targets = {int(m.group(1), 16) for ins in instrs for m in [pf.BRA_RE.search(ins["text"])] if m}
        pending = []
        for ins in instrs:
            if ins["addr"] in targets: pending = []
            op = ins["op"]
            if op.startswith("MEMBAR"): pending = []
            elif pf.is_arrive(op):
                if pending:
                    key = (ins["text"], tuple(t for _, t in pending))
                    seen[key] += 1
                    if seen[key] == 1:
                        print(f"--- {path.split('/')[-2]} :: {name[:90]}")
                        for a, t in pending: print(f"    in-flight {a:#07x}  {t}")
                        print(f"    ARRIVE    {ins['addr']:#07x}  {ins['text']}")
            else:
                regs = {int(x) for x in pf._REG_RE.findall(ins["text"])}
                if pending and regs:
                    pending = [(a, t) for (a, t) in pending if not (pf._load_dests(t) & regs)]
                if pf.is_shared_load(op) and pf._load_dests(ins["text"]):
                    pending.append((ins["addr"], ins["text"]))
            if pf.is_term(op): pending = []
