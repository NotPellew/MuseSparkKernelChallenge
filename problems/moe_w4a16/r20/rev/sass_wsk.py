"""SASS ordering audit of the wsk_gemm kernels (sm_90a cuobjdump -sass), r20.  CPU only, nothing is launched.

usage: python r20/rev/sass_wsk.py <moe_wsk_*.so | build dir> [--selftest]
(the dir that r20/build_wsk90.py prints on its line starting with /tmp/moe_wsk_; --selftest breaks the SASS in memory,
never the kernels, and requires every check to notice: negative controls)

Kernels: _ZN3wsk8wsk_gemmILi<NC>ELi<KS>ELi<KPS>ELi<S>ELi<NT>ELi<RW>ELi<EP>ELi<MINB>ELi<PR>ELi<GT>EEEvNS_5WArgsE
(10 ints; v2 = r20d layout, the 8-int v1 layout is in sass_wsk_v1.py), GT 1 = K1 (gated), 0 = K2, 2 = fused K1 + K2;
RW = 64-row tiles per consumer warpgroup (1 / 2); EP 0 = the ksi == 0 consumers reduce + store (+ done barrier + release
warp), EP 1 = consumers only hand their accumulators over (STS + red_full arrive), WG0 warp 3 (wsk_epilogue) reduces,
stores and releases; PR != 0 is a lab probe (skipped).  Build the .so with r20/build_wsk90.py and pass the dir whose
cuobjdump says sm_90a (build_wsk90.py prints the newest /tmp/moe_wsk_* dir, which another job may have created, e.g. an
sm_120 local build: check `cuobjdump -lelf`).

Checks (the source is _WSK_CUDA in r20/wsk_post.py):
  A  GT 1, 2  DFL release:   every global RED is preceded, on every path, by a GPU-scope MEMBAR, and that MEMBAR by the
                             success of a try_wait on the *done* barrier (release warp: mbar_wait; fence; red; arrive dfree).
  B  GT 1, 2  consumer epilogue: the inter stores (STG.E.U16) are followed by the done-barrier arrive before the next task
                             starts (next try_wait on a full barrier) or the thread exits.  No store may follow the arrive.
  C  GT 0, 2  x-producer:    every LDGSTS (cp.async of inter rows) is preceded, on every path, by ACQBULK
                             (griddepcontrol.wait) or by an acquire load (LDG.E.STRONG.GPU followed by CCTL.IVALL).
  D  all      counts (UBLKCP, LDGSTS, HGMMA, SYNCS.*, BAR, EXIT, ...) and REG / STACK from cuobjdump -res-usage.
EP 1 kernels have A-EP / B-EP instead of A / B (C and D unchanged):
  A-EP GT 1, 2  epilogue warp: (1) every global output store (K1 STG.E.U16, K2 STG.E) is preceded on every path by the
                success of a red_full try_wait; (2) every REDG is preceded on every path by MEMBAR.ALL.GPU, that by a warp sync
                after the last output store of the task, that by the red_full try_wait (dflow = 0: REDG unreachable);
                (3) the red_empty arrive follows the last output store / partial LDS of the task through a warp sync, same
                chain.  "Warp sync" = an explicit WARPSYNC.ALL / BAR.WARP (strict).  ptxas may drop __syncwarp() when it
                proves the warp converged; then the weaker chain stores < BSYNC.RECONVERGENT < MEMBAR is checked and the
                verdict is WEAK (not PASS): the ordering then rests on in-order issue of a converged warp.
  B-EP all GT   consumers: roles are told apart by control flow (blocks from which only HGMMA / only the red_full try_wait /
                only LDGSTS / only UBLKCP is reachable = consumer / epilogue / x warps / weight warp; blocks reaching several =
                pre-split routing).  No global store (STG) in consumer code, the partial STS precede the per-thread red_full
                arrive on every path, no STS after it before the next task's full try_wait / EXIT, no REDG / MEMBAR.GPU and no
                done / dfree barrier operation in EP 1 kernels.

Method: basic-block CFG (leaders = branch targets and the instruction after a BRA / EXIT / CALL / ...), then a forward
*must* dataflow.  A state is (facts, known register / predicate values); a block's input is a *set* of states (disjunctive,
so a loop counter such as the GT 2 phase stays separated between its two iterations; subsumed states are dropped, a
register with more than 3 values or a set of more than 32 states is widened).  A fact holds at an instruction only if it
holds in every state that reaches it.  Predicated instructions generate nothing unless their guard is known true.
Edges are pruned when a guard is a known constant.  Kernel arguments are modelled as constants per configuration
(dflow = c[0x0][0x250], pdl = c[0x0][0x258]) so the runtime flags select the path that is checked.
Assumption A1 (check C reports every kernel twice, strict and with A1): the expert id is never the -1 'nothing polled yet'
sentinel of the K2 poll (`if (e != pe) poll`, pe starts at -1), so the first task of a thread always takes the poll.
GT 2 shares one LDGSTS group between its two phases; the phase counter phz (a register compared with the immediates 1 and 2,
known 0 / 1 in every state at the LDGSTS) separates them: states with phz == 0 read hidden rows and need no wait."""
import os, re, subprocess, sys
from collections import Counter, deque, namedtuple

CUOBJDUMP = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4"), "bin", "cuobjdump")
KERNEL_RE = re.compile(r"_ZN3wsk8wsk_gemmI" + "".join(r"Li(\d+)E" for _ in range(10)) + r"EEvNS_5WArgsE")
Kern = namedtuple("Kern", "nc ks kps s nt rw ep minb pr gt")
PARAM_OFFSET = {"dflow": 0x250, "pdl": 0x258}      # WArgs fields (parameter space starts at c[0x0][0x210])
CAP, WIDEN = 32, 3

# ------------------------------------------------------------------------------------------------ instructions
IMM = re.compile(r"^-?(0x[0-9a-fA-F]+|\d+)$")
REG = re.compile(r"^(!|-|~)?(U?R\d+|RZ|URZ)(\.reuse|\.\w+)*$")
PRED = re.compile(r"^(!)?(U?P\d+|PT|UPT)$")


class Ins:
    def __init__(self, addr, text):
        self.addr, self.text = addr, text
        m = re.match(r"@(!?)(U?P\d+|PT)\s+(.*)", text)
        self.guard = (m.group(1) == "!", m.group(2)) if m else None
        body = m.group(3) if m else text
        parts = body.split(None, 1)
        self.op = parts[0]
        self.mn = self.op.split(".")[0]
        self.ops, depth, cur = [], 0, ""
        for ch in (parts[1] if len(parts) > 1 else ""):
            depth += ch in "[(" ; depth -= ch in "])"
            if ch == "," and depth == 0:
                self.ops.append(cur.strip()); cur = ""
            else:
                cur += ch
        if cur.strip():
            self.ops.append(cur.strip())
        self.imm = None                   # SYNCS address immediate
        if self.mn == "SYNCS":
            for o in self.ops:
                if o.startswith("["):
                    hx = re.findall(r"\+(0x[0-9a-f]+)", o)
                    self.imm = int(hx[-1], 16) if hx else 0

    def __repr__(self):
        return f"{self.addr:#06x} {self.text}"


def parse_sass(txt):
    out = []
    for line in txt.splitlines():
        m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", line)
        if m:
            out.append(Ins(int(m.group(1), 16), m.group(2).strip()))
    return out


def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def name_of(tok):
    """'R10.64' -> 'R10', '!P0' -> 'P0', None for RZ / PT / immediates / memory operands."""
    m = re.match(r"^[!\-~]?(U?R\d+|U?P\d+|B\d+)(\.\w+)*$", tok)
    return m.group(1) if m else None


def val(tok, vals, cfg):
    """Known value of an operand (int for registers / immediates, bool for predicates) or None."""
    if IMM.match(tok):
        return s32(int(tok, 0))
    m = re.match(r"^c\[0x0\]\[(0x[0-9a-f]+)\]$", tok)
    if m:
        off = int(m.group(1), 16)
        for k, o in PARAM_OFFSET.items():
            if o == off and k in cfg:
                return cfg[k]
        return None
    m = REG.match(tok)
    if m:
        if m.group(2) in ("RZ", "URZ"):
            return 0
        v = vals.get(m.group(2))
        if v is None:
            return None
        return -v if m.group(1) == "-" else (~v if m.group(1) == "~" else v)
    m = PRED.match(tok)
    if m:
        v = True if m.group(2) in ("PT", "UPT") else vals.get(m.group(2))
        return None if v is None else (not v if m.group(1) else v)
    return None


CMP = {"LT": lambda a, b: a < b, "LE": lambda a, b: a <= b, "GT": lambda a, b: a > b, "GE": lambda a, b: a >= b,
       "EQ": lambda a, b: a == b, "NE": lambda a, b: a != b}


def comb3(kind, r, c):
    if kind == "AND":
        return False if (r is False or c is False) else (True if (r is True and c is True) else None)
    if kind == "OR":
        return True if (r is True or c is True) else (False if (r is False and c is False) else None)
    return None if (r is None or c is None) else r != c


def written(x):
    """Registers / predicates an instruction may write (over-approximation; sources are only killed by mistake)."""
    out = []
    for k, o in enumerate(x.ops[:3]):
        n = name_of(o)
        if n and (k == 0 or n[0] == "P" or n.startswith("UP")):
            out.append(n)
    if x.mn == "R2P":
        out += [f"P{i}" for i in range(8)]
    if out and out[0][0] in "RU" and out[0] not in ("UP",) and re.match(r"U?R\d+$", out[0]):
        n = int(re.search(r"\d+", out[0]).group()); pre = "UR" if out[0].startswith("UR") else "R"
        width = 1
        h = re.match(r"HGMMA\.64x(\d+)x", x.op)
        if h:
            width = int(h.group(1)) // 2
        elif ".128" in x.op:
            width = 4
        elif ".64" in x.op or "WIDE" in x.op or x.mn == "CS2R":
            width = 2
        out += [f"{pre}{n + i}" for i in range(1, width)]
    return out


def const_effect(x, vals, cfg, a1, a1_log):
    """Values the instruction writes when they are known: {name: value}."""
    o, op, mn = x.ops, x.op, x.mn
    V = lambda i: val(o[i], vals, cfg) if i < len(o) else None
    d = name_of(o[0]) if o else None
    if d is None:
        return {}
    if mn in ("MOV", "UMOV", "R2UR", "ULDC", "LDC") and ".64" not in op and len(o) == 2:
        return {d: V(1)}
    if mn == "CS2R" and len(o) == 2 and o[1] == "SRZ":
        n = int(re.search(r"\d+", d).group())
        return {d: 0, ("UR" if d.startswith("UR") else "R") + str(n + 1): 0}
    if mn in ("VIADD", "UVIADD") and len(o) == 3:
        a, b = V(1), V(2)
        return {d: s32(a + b)} if a is not None and b is not None else {}
    if mn in ("IADD3", "UIADD3") and len(o) == 4 and ".X" not in op:
        v = [V(i) for i in (1, 2, 3)]
        return {d: s32(sum(v))} if None not in v else {}
    if mn in ("IMAD", "UIMAD") and len(o) == 4 and not any(t in op.split(".") for t in ("WIDE", "HI", "X")):
        a, b, c = V(1), V(2), V(3)
        return {d: s32(a * b + c)} if None not in (a, b, c) else {}
    if mn in ("ISETP", "UISETP") and len(o) >= 5 and ".EX" not in op:
        parts = op.split(".")
        cmpn = next((p for p in parts[1:] if p in CMP), None)
        kind = next((p for p in parts[1:] if p in ("AND", "OR", "XOR")), None)
        if cmpn is None or kind is None:
            return {}
        a, b = V(2), V(3)
        c = V(4)
        r = None
        if a is not None and b is not None:
            if "U32" in parts:
                a, b = a & 0xFFFFFFFF, b & 0xFFFFFFFF
            r = CMP[cmpn](a, b)
        elif a1 and cmpn in ("EQ", "NE") and (a == -1 or b == -1) and not (a is None and b is None):
            r = cmpn == "NE"                                       # A1: expert id != the -1 sentinel
            a1_log.add(x.addr)
        out = {}
        pe = name_of(o[1])
        out[d] = comb3(kind, r, c)
        if pe:
            out[pe] = comb3(kind, None if r is None else not r, c)
        return out
    if mn in ("PLOP3", "UPLOP3") and len(o) >= 7:
        ins_ = [V(2), V(3), V(4)]
        res = {}
        for tok, lut in ((o[0], o[5]), (o[1], o[6])):
            n = name_of(tok)
            if not n:
                continue
            L = int(lut, 16)
            outs = set()
            for a in ([False, True] if ins_[0] is None else [ins_[0]]):
                for b in ([False, True] if ins_[1] is None else [ins_[1]]):
                    for c in ([False, True] if ins_[2] is None else [ins_[2]]):
                        outs.add(bool((L >> (a * 4 + b * 2 + c)) & 1))
            res[n] = outs.pop() if len(outs) == 1 else None
        return res
    return {}


# ------------------------------------------------------------------------------------------------ CFG
class CFG:
    def __init__(self, ins):
        self.ins = ins
        self.a2i = {x.addr: i for i, x in enumerate(ins)}
        n = len(ins)
        leaders = {0}
        for i, x in enumerate(ins):
            for t in self.targets(x):
                if t in self.a2i:
                    leaders.add(self.a2i[t])
            if self.ends_block(x) and i + 1 < n:
                leaders.add(i + 1)
        self.starts = sorted(leaders)
        self.blk_of = {}
        self.blocks = []                       # (first, last) instruction indices
        for b, s in enumerate(self.starts):
            e = (self.starts[b + 1] if b + 1 < len(self.starts) else n) - 1
            self.blocks.append((s, e))
            for i in range(s, e + 1):
                self.blk_of[i] = b
        self.succ = [self.successors(b) for b in range(len(self.blocks))]
        self.indirect = [x for x in ins if x.mn in ("BRX", "BRXU", "JMP", "JMX")]

    @staticmethod
    def targets(x):
        if x.mn in ("BRA", "CALL"):
            return [int(x.ops[-1], 16)] if x.ops and re.match(r"^0x[0-9a-f]+$", x.ops[-1]) else []
        if x.mn == "WARPSYNC" and len(x.ops) == 2 and re.match(r"^0x[0-9a-f]+$", x.ops[1]):
            return [int(x.ops[1], 16)]
        return []

    @staticmethod
    def ends_block(x):
        return x.mn in ("BRA", "EXIT", "CALL", "RET", "BPT", "BRX", "BRXU", "JMP") or (x.mn == "WARPSYNC" and len(x.ops) == 2)

    def successors(self, b):
        """[(block, kind)], kind in taken / fall / call."""
        first, last = self.blocks[b]
        x = self.ins[last]
        fall = [(self.blk_of[last + 1], "fall")] if last + 1 < len(self.ins) else []
        tg = [(self.blk_of[self.a2i[t]], "taken") for t in self.targets(x) if t in self.a2i]
        if x.mn == "BRA":
            plain = x.op == "BRA"
            return tg + (fall if (x.guard or not plain) else [])
        if x.mn == "EXIT":
            return fall if x.guard else []
        if x.mn in ("RET", "BPT"):
            return []
        if x.mn == "CALL":
            return [(t, "call") for t, _ in tg] + fall
        if x.mn == "WARPSYNC" and len(x.ops) == 2:
            return tg + fall
        return fall

    def callee_writes(self, entry_block):
        seen, work, w = {entry_block}, [entry_block], set()
        while work:
            b = work.pop()
            for i in range(self.blocks[b][0], self.blocks[b][1] + 1):
                w.update(written(self.ins[i]))
            for s, _ in self.succ[b]:
                if s not in seen:
                    seen.add(s); work.append(s)
        return w

    def bsync_ok(self):
        """every BSSY target is the instruction right after a BSYNC of the same barrier (so BSYNC is a plain fallthrough)."""
        bad = []
        for i, x in enumerate(self.ins):
            if x.mn == "BSSY":
                t = int(x.ops[1], 16)
                j = self.a2i.get(t)
                if j is None or j == 0 or not (self.ins[j - 1].mn == "BSYNC" and self.ins[j - 1].ops == [x.ops[0]]):
                    bad.append(x)
        return bad


# ------------------------------------------------------------------------------------------------ barrier layout
class Layout:
    """smem mbarrier array (WCfg in wsk_post.py): full[S], empty[S], rfull[2], rempty[2], done[4], dfree[4] (all 18 + 2S are
    initialised in EP 0 and EP 1 kernels alike; EP 1 never uses done / dfree)."""

    def __init__(self, nc, ks, kps, s, nt, rw=1):
        wb, xsub = rw * kps * 2304, nt * 128
        xoff = -(-nc * wb // 1024) * 1024
        stb = -(-(xoff + ks * kps * xsub) // 1024) * 1024
        self.S, self.bars0, self.nt = s, s * stb, nt
        self.nbuf, self.nd = 2, 4
        self.kinds = [("full", s), ("empty", s), ("rfull", 2), ("rempty", 2), ("done", 4), ("dfree", 4)]
        self.nbar = sum(n for _, n in self.kinds)

    def kind(self, imm):
        if imm is None or imm < self.bars0 or (imm - self.bars0) % 8:
            return None
        k = (imm - self.bars0) // 8
        for name, n in self.kinds:
            if k < n:
                return name
            k -= n
        return None


# ------------------------------------------------------------------------------------------------ dataflow
class Analysis:
    """Forward must-analysis over a CFG for one kernel and one configuration (dflow / pdl)."""

    def __init__(self, cfg, lay, config, a1=False, watch=lambda x: False, ep=False, sts=None):
        self.cfg, self.lay, self.conf, self.a1, self.ep = cfg, lay, config, a1, ep
        self.sts = sts                             # EP 1 B-EP: addresses of the consumer's partial STS (routing STS excluded)
        self.a1_log = set()
        self.collapsed = 0
        self.watch = watch
        self.obs = {}                              # addr -> list of (facts, vals) seen before the instruction
        self.IN = {}
        self.callee = {}

    # --- one instruction ------------------------------------------------------------------------------
    def step(self, x, facts, vals, record=False):
        if record and self.watch(x):
            self.obs.setdefault(x.addr, set()).add((frozenset(facts), frozenset(vals.items())))
        definite = True
        if x.guard:
            neg, p = x.guard
            g = val(("!" if neg else "") + p, vals, self.conf)
            if g is False:
                return
            definite = g is True
        kind = None
        if x.mn == "SYNCS":
            kind = self.lay.kind(x.imm)
        # facts
        op, mn = x.op, x.mn
        if self.ep:
            self.ep_facts(x, facts, kind, definite)
        if mn == "ACQBULK" and definite:
            facts.add("BULK")
        elif mn.startswith("LDG") and mn != "LDGSTS" and mn != "LDGDEPBAR" and "STRONG.GPU" in op:
            facts.discard("ACQ")
            if definite:
                facts.add("PEND")
        elif mn == "CCTL" and "IVALL" in op:
            if "PEND" in facts and definite:
                facts.add("ACQ")
            facts.discard("PEND")
        elif mn == "MEMBAR" and re.search(r"\.(GPU|SYS)\b", op):
            if definite and "WAIT:done" in facts:
                facts.add("FENCE")
            if self.ep and definite:                    # EP 1: the chain wait < (stores) < sync < MEMBAR
                if "SYNC" in facts:
                    facts.add("FENCE_S")
                if "RECONV" in facts:
                    facts.add("FENCE_R")
        elif mn in ("REDG", "RED", "ATOMG", "ATOM"):
            facts.discard("WAIT:done"); facts.discard("FENCE"); facts.discard("FENCE_S"); facts.discard("FENCE_R")
        elif mn in ("STG", "ST") and re.search(r"\bU16\b|\bS16\b", op):
            facts.discard("CLEAN")
        elif mn == "SYNCS" and ".ARRIVE" in op and kind == "done" and definite:
            facts.add("CLEAN")
        # writes: kill values, kill try_wait-predicate facts, then the known results
        w = written(x)
        new = const_effect(x, vals, self.conf, self.a1, self.a1_log)
        for n in w:
            vals.pop(n, None)
            if n[0] in "P" or n.startswith("UP"):
                for f in [f for f in facts if f.startswith(f"TW:{n}:")]:
                    facts.discard(f)
        if not definite:
            new = {}
        for n, v in new.items():
            if v is not None:
                vals[n] = v
        if mn == "SYNCS" and "TRYWAIT" in op and definite and x.ops:
            p = name_of(x.ops[0])
            if p:
                facts.add(f"TW:{p}:{kind}")

    def ep_facts(self, x, facts, kind, definite):
        """EP 1 epilogue-warp facts.  SYNC / RECONV: a warp sync (explicit) / a reconvergence (BSYNC) after the red_full
        wait with no global output store since (SYNC_L / RECONV_L: and no LDS since either); a store / LDS that may execute
        kills them.  The wait edge (run_block) sets all four for the next task (nothing is pending yet); only a real sync
        instruction restores SYNC, only a BSYNC restores RECONV."""
        mn, op = x.mn, x.op
        if (mn == "WARPSYNC" and "COLLECTIVE" not in op and len(x.ops) <= 1) or (mn == "BAR" and "WARP" in op) \
                or (mn == "BAR" and "SYNC" in op and x.ops and x.ops[0] != "0x0"):   # named barrier (r20: bar.sync 1, 32)
            if definite and "WAIT:rfull" in facts:
                facts.update(("SYNC", "SYNC_L"))
        elif mn == "BSYNC":
            if definite and "WAIT:rfull" in facts:
                facts.update(("RECONV", "RECONV_L"))
        elif mn in ("STG", "ST"):
            facts.difference_update(("SYNC", "RECONV", "SYNC_L", "RECONV_L"))
        elif mn == "LDS":
            facts.difference_update(("SYNC_L", "RECONV_L"))
        elif mn == "STS" and (self.sts is None or x.addr in self.sts):   # consumer partials (B-EP)
            if definite:
                facts.add("STSEEN")
            facts.discard("CLEAN_P")
        elif mn == "SYNCS" and ".ARRIVE" in op and kind == "rfull":
            if definite and "STSEEN" in facts:
                facts.add("CLEAN_P")
            if definite:
                facts.discard("STSEEN")
        elif mn == "SYNCS" and ".ARRIVE" in op and kind == "rempty":
            facts.discard("WAIT:rfull")                 # the buffer is released: later reads / stores need a new wait

    # --- block + edges ----------------------------------------------------------------------------------
    def run_block(self, b, state, record=False):
        facts, vals = set(state[0]), dict(state[1])
        first, last = self.cfg.blocks[b]
        for i in range(first, last + 1):
            self.step(self.cfg.ins[i], facts, vals, record)
        x = self.cfg.ins[last]
        out = []
        for s, kind in self.cfg.succ[b]:
            f2, v2 = set(facts), dict(vals)
            ok = True
            if kind == "call":
                pass
            elif x.mn == "CALL" and kind == "fall":
                for n in self.callee.setdefault(last, self.callee_for(x)):
                    v2.pop(n, None)
            elif x.mn == "BRA" and x.op == "BRA" and x.guard:
                neg, p = x.guard
                pv = val(p, vals, self.conf)
                gv = None if pv is None else (pv != neg)
                taken = kind == "taken"
                if (taken and gv is False) or (not taken and gv is True):
                    ok = False
                else:
                    pred_true = (not neg) if taken else neg      # truth of predicate p on this edge
                    if pred_true:
                        for f in [f for f in f2 if f.startswith(f"TW:{p}:")]:
                            k = f.split(":")[2]
                            f2.add(f"WAIT:{k}")
                            if k == "done":
                                f2.discard("FENCE")
                            if k == "rfull":                 # a new task: nothing stored / read yet, so nothing is pending
                                f2.difference_update(("FENCE_S", "FENCE_R"))
                                f2.update(("SYNC", "SYNC_L", "RECONV", "RECONV_L"))
            elif x.mn == "EXIT" and x.guard:
                neg, p = x.guard
                pv = val(p, vals, self.conf)
                if pv is not None and (pv != neg) is True:
                    ok = False
            if ok:
                out.append((s, (frozenset(f2), frozenset(v2.items()))))
        return out

    def callee_for(self, x):
        t = self.cfg.blk_of[self.cfg.a2i[int(x.ops[-1], 16)]]
        return self.cfg.callee_writes(t)

    # --- state sets ---------------------------------------------------------------------------------------
    @staticmethod
    def le(a, b):
        """a is at least as general as b (a's facts / values are subsets)."""
        return a[0] <= b[0] and a[1] <= b[1]

    def add(self, b, states):
        cur = self.IN.setdefault(b, [])
        changed = False
        for t in states:
            if any(self.le(s, t) for s in cur):
                continue
            cur[:] = [s for s in cur if not self.le(t, s)] + [t]
            changed = True
        if not changed:
            return False
        names = Counter()
        for n in {n for s in cur for n, _ in s[1]}:
            if len({v for s in cur for k, v in s[1] if k == n}) > WIDEN:
                names[n] = 1
        if names:
            cur[:] = [(s[0], frozenset(kv for kv in s[1] if kv[0] not in names)) for s in cur]
            self.dedupe(b)
        if len(cur) > CAP:
            self.collapsed += 1
            m = cur[0]
            for s in cur[1:]:
                m = (m[0] & s[0], m[1] & s[1])
            cur[:] = [m]
        return True

    def dedupe(self, b):
        """antichain: drop duplicates and states subsumed by a more general one."""
        keep = []
        for t in self.IN[b]:
            if t not in keep and not any(s != t and self.le(s, t) for s in self.IN[b]):
                keep.append(t)
        self.IN[b] = keep

    def solve(self, entry):
        self.add(0, [entry])
        work = deque([0]); queued = {0}
        while work:
            b = work.popleft(); queued.discard(b)
            for st in list(self.IN[b]):
                for s, ns in self.run_block(b, st):
                    if self.add(s, [ns]) and s not in queued:
                        work.append(s); queued.add(s)
        for b in sorted(self.IN):                   # final pass: record the states before the watched instructions
            for st in self.IN[b]:
                self.run_block(b, st, record=True)
        return self


def reachable(an):
    return {i for b in an.IN for i in range(an.cfg.blocks[b][0], an.cfg.blocks[b][1] + 1)}


# ------------------------------------------------------------------------------------------------ the checks
def hx(addrs):
    return "[" + ", ".join(f"{a:#x}" for a in addrs) + "]"


def has(states, fact):
    return all(fact in f for f, _ in states)


def run_cfg(cfg, lay, conf, watch, a1=False, ep=False, sts=None):
    an = Analysis(cfg, lay, conf, a1=a1, watch=watch, ep=ep, sts=sts)
    return an.solve((frozenset({"CLEAN", "CLEAN_P"} if ep else {"CLEAN"}), frozenset()))


def is_red(x):
    return x.mn in ("REDG", "RED", "ATOMG", "ATOM")


def is_inter_store(x):
    return x.mn in ("STG", "ST") and bool(re.search(r"\bU16\b|\bS16\b", x.op))


def check_A(cfg, lay, ins, out):
    reds = [x for x in ins if is_red(x)]
    out(f"  reds: {[repr(x) for x in reds]}")
    mems = [x for x in ins if x.mn == "MEMBAR"]
    out(f"  MEMBAR: {[f'{x.addr:#x} {x.op}' for x in mems]}")
    if not reds:
        out("  (A) FAIL: no RED in a DFL kernel")
        return "FAIL(no RED)"
    verdict = []
    for dflow in (1, 0):
        an = run_cfg(cfg, lay, {"dflow": dflow, "pdl": 0}, lambda x: is_red(x))
        bad, unreached, ok = [], [], []
        for r in reds:
            st = an.obs.get(r.addr)
            if not st:
                unreached.append(r.addr); continue
            (ok if all("FENCE" in f and "WAIT:done" in f for f, _ in st) else bad).append(r.addr)
        if dflow == 1:
            out(f"  dflow=1: RED ordered (try_wait done success < MEMBAR.GPU < RED on every path) at {hx(ok)}; "
                f"unordered {hx(bad)}; unreached {hx(unreached)}")
            verdict.append("PASS" if ok and not bad else "FAIL" + hx(bad))
        else:
            out(f"  dflow=0: RED reachable at {hx(ok + bad)} (expected none: the release warp exits when dflow == 0)")
            verdict.append("PASS" if not (ok + bad) else "FAIL(RED reachable with dflow=0)")
    # the fence sequence as compiled
    seq = []
    for i, x in enumerate(ins):
        if x.mn == "MEMBAR" and ".GPU" in x.op:
            seq = [f"{y.addr:#x} {y.text}" for y in ins[i - 1:i + 5]]
            break
    out("  fence.acq_rel.gpu + red.relaxed.gpu compiled to: " + " | ".join(seq))
    return "PASS" if all(v == "PASS" for v in verdict) else "FAIL: " + "; ".join(verdict)


def check_B(cfg, lay, ins, out):
    stores = [x for x in ins if is_inter_store(x)]
    arrives = [x for x in ins if x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "done"]
    unclass = [x for x in ins if x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) is None]
    out(f"  16-bit global stores (STG.E.U16): {len(stores)} {hx([x.addr for x in stores])}")
    nvar = {8: 1, 16: 2, 32: 3, 64: 4}.get(lay.nt, 0)
    out(f"  done-barrier arrives: {len(arrives)} {hx([x.addr for x in arrives])} (expected {nvar}: one per NTC variant of the K1 "
        f"epilogue, NT{lay.nt}); other arrives with register-only barrier address: {len(unclass)} (the x warps' full[] arrives)")
    if not stores or not arrives:
        out("  (B) UNSURE: no inter store or no classified done arrive")
        return "UNSURE(no store/arrive found)"
    boundary = lambda x: x.mn == "EXIT" or (x.mn == "SYNCS" and "TRYWAIT" in x.op and lay.kind(x.imm) == "full")
    an = run_cfg(cfg, lay, {"dflow": 1, "pdl": 0}, boundary)
    bad, nb = [], 0
    for a, st in sorted(an.obs.items()):
        nb += 1
        if not has(st, "CLEAN"):
            bad.append(a)
    out(f"  dflow=1: {nb} task boundaries (full-barrier try_wait / EXIT) checked; a store without a later done arrive "
        f"(or a store after the arrive) reaches {hx(bad)}")
    # structural cross check: stores that can follow a done arrive before the next boundary
    after = []
    for ar in arrives:
        seen, work = set(), [cfg.blk_of[cfg.a2i[ar.addr]]]
        first = True
        while work:
            b = work.pop()
            lo, hi = cfg.blocks[b]
            start = cfg.a2i[ar.addr] + 1 if first else lo
            first = False
            stop = False
            for i in range(start, hi + 1):
                y = ins[i]
                if boundary(y):
                    stop = True; break
                if is_inter_store(y):
                    after.append((ar.addr, y.addr))
            if not stop:
                for s, _ in cfg.succ[b]:
                    if s not in seen:
                        seen.add(s); work.append(s)
    out(f"  stores reachable after a done arrive before the next boundary: {after if after else 'none'}")
    ok = not bad and not after
    return "PASS" if ok else f"FAIL: unreleased/late stores at {hx(bad)} {after}"



# ------------------------------------------------------------------------------------------------ EP 1 checks
def is_out_store(x):
    """global output store (K1 STG.E.U16, K2 STG.E); shared stores are STS."""
    return x.mn in ("STG", "ST")


def is_warp_sync(x):
    return ((x.mn == "WARPSYNC" and "COLLECTIVE" not in x.op and len(x.ops) <= 1) or (x.mn == "BAR" and "WARP" in x.op)
            or (x.mn == "BAR" and "SYNC" in x.op and bool(x.ops) and x.ops[0] != "0x0"))   # named barrier (bar.sync 1, 32)


def role_regions(cfg, lay):
    """block -> 'C' consumer / 'E' epilogue / 'X' x warps / 'W' weight warp / 'pre' (reaches several roles) / '-' (reaches none).
    The anchors: HGMMA (C), red_full try_wait (E), LDGSTS (X), UBLKCP (W); a block's role is the set of anchors reachable from it."""
    bit = {"C": 1, "E": 2, "X": 4, "W": 8}
    own = []
    for first, last in cfg.blocks:
        m = 0
        for i in range(first, last + 1):
            x = cfg.ins[i]
            if x.mn == "HGMMA":
                m |= bit["C"]
            elif x.mn == "SYNCS" and "TRYWAIT" in x.op and lay.kind(x.imm) == "rfull":
                m |= bit["E"]
            elif x.mn == "LDGSTS":
                m |= bit["X"]
            elif x.mn == "UBLKCP":
                m |= bit["W"]
        own.append(m)
    reach = list(own)
    changed = True
    while changed:
        changed = False
        for b in range(len(reach) - 1, -1, -1):
            m = reach[b]
            for s_, _ in cfg.succ[b]:
                m |= reach[s_]
            if m != reach[b]:
                reach[b], changed = m, True
    inv = {v: k for k, v in bit.items()}
    return [inv.get(m, "-" if m == 0 else "pre") for m in reach]


def check_A_EP(cfg, lay, ins, out, gt):
    reds = [x for x in ins if is_red(x)]
    gpu = [x for x in ins if x.mn == "MEMBAR" and ".GPU" in x.op]
    stores = [x for x in ins if is_out_store(x)]
    reg = role_regions(cfg, lay)
    in_epi = lambda x: reg[cfg.blk_of[cfg.a2i[x.addr]]] == "E"
    syncs = [x for x in ins if is_warp_sync(x) and in_epi(x)]
    other_syncs = sum(1 for x in ins if is_warp_sync(x) and not in_epi(x))
    rempty = [x for x in ins if x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "rempty"]
    rfw = [x for x in ins if x.mn == "SYNCS" and "TRYWAIT" in x.op and lay.kind(x.imm) == "rfull"]
    out(f"  REDG {hx([x.addr for x in reds])}, MEMBAR.GPU {hx([x.addr for x in gpu])}, output stores (STG) {len(stores)} "
        f"({sum(1 for x in stores if is_inter_store(x))} 16-bit); explicit warp syncs (WARPSYNC / BAR.WARP) in the epilogue code: "
        f"{hx([x.addr for x in syncs]) if syncs else 'NONE'} (elsewhere: {other_syncs}, routing / x warps); BSYNC in the epilogue code "
        f"{sum(1 for x in ins if x.mn == 'BSYNC' and in_epi(x))}")
    out(f"  red_full try_waits {hx([x.addr for x in rfw])}; red_empty arrives {hx([x.addr for x in rempty])}")
    if gt == 0:
        if reds or gpu:
            return "FAIL(REDG / MEMBAR.GPU in a K2 kernel)"
        out("  K2 (GT 0): no release expected; no REDG, no MEMBAR.GPU found")
        return "PASS(no release expected, none found)"
    if not reds or not gpu:
        out("  FAIL: no REDG / MEMBAR.GPU in a DFL kernel")
        return "FAIL(no RED / no MEMBAR)"
    if not rfw:
        return "FAIL(no red_full try_wait in the epilogue)"
    if not stores or not rempty:
        return "UNSURE(no output store / red_empty arrive found)"
    rempty_set = set(map(id, rempty))
    watch = lambda x: is_red(x) or is_out_store(x) or id(x) in rempty_set
    cls_of = lambda st, s_, r_: ("S" if all(s_ in f for f, _ in st) else
                                 ("R" if all(s_ in f or r_ in f for f, _ in st) else "-"))
    sites, bad = [], []                      # sites: (what, addr, 'S' explicit sync / 'R' reconvergence only / '-' none)
    for dflow in (1, 0):
        an = run_cfg(cfg, lay, {"dflow": dflow, "pdl": 0}, watch, ep=True)
        red_c = {r.addr: cls_of(an.obs[r.addr], "FENCE_S", "FENCE_R") for r in reds if r.addr in an.obs}
        st_reach = [x.addr for x in stores if x.addr in an.obs]
        st_bad = [a for a in st_reach if not all("WAIT:rfull" in f for f, _ in an.obs[a])]
        em_c = {x.addr: cls_of(an.obs[x.addr], "SYNC_L", "RECONV_L") for x in rempty if x.addr in an.obs}
        em_c = {a: ("-" if not all("WAIT:rfull" in f for f, _ in an.obs[a]) else c) for a, c in em_c.items()}
        grp = lambda d, c: hx([a for a, v in d.items() if v == c])
        if dflow == 1:
            out(f"  dflow=1: REDG after MEMBAR.GPU after a warp sync (after the last output store) after the red_full wait: "
                f"explicit sync {grp(red_c, 'S')}; only via BSYNC reconvergence {grp(red_c, 'R')}; unordered {grp(red_c, '-')}; "
                f"unreached {hx([r.addr for r in reds if r.addr not in red_c])}")
            sites += [("REDG", a, c) for a, c in red_c.items()]
            bad += [a for a, c in red_c.items() if c == "-"] + ([] if red_c else ["no REDG reachable with dflow=1"])
        else:
            out(f"  dflow=0: REDG reachable at {hx(list(red_c))} (expected none: `if (G1 && rel)`, rel = dflow != 0)")
            bad += ["REDG reachable with dflow=0"] if red_c else []
        out(f"  dflow={dflow}: {len(st_reach)} reachable output stores, all after a red_full try_wait success: "
            f"{'yes' if not st_bad else 'NO ' + hx(st_bad)}")
        out(f"  dflow={dflow}: red_empty arrives {len(em_c)} reachable, each after the last LDS / output store of the task: through an "
            f"explicit sync {grp(em_c, 'S')}, through BSYNC reconvergence only {grp(em_c, 'R')}, neither {grp(em_c, '-')}")
        sites += [("red_empty arrive", a, c) for a, c in em_c.items()]
        bad += st_bad + [a for a, c in em_c.items() if c == "-"] + ([] if em_c else ["no red_empty arrive reachable"])
    # the sequence as compiled, from the last output store before the first MEMBAR.GPU
    m = ins.index(gpu[0])
    j = max((i for i in range(m) if is_out_store(ins[i])), default=None)
    k = max((i for i in range(m) if (is_warp_sync(ins[i]) and in_epi(ins[i])) or ins[i].mn == "BSYNC"), default=None)
    out(f"  as compiled (linear order before the first MEMBAR.GPU {gpu[0].addr:#x}): last output store "
        f"{ins[j] if j is not None else None}; last warp sync / BSYNC {ins[k] if k is not None else None}")
    out("  sequence: " + " | ".join(f"{y.addr:#x} {y.text}" for y in ins[m - 1:m + 8]))
    if bad:
        return "FAIL: " + " ".join(hx([a]) if isinstance(a, int) else a for a in sorted(set(bad), key=str))
    weak = sorted({(w, a) for w, a, c in sites if c == "R"})
    if not weak:
        return "PASS"
    return (f"WEAK: {len(weak)} of {len(set((w, a) for w, a, _ in sites))} ordering sites rest on BSYNC reconvergence only "
            f"(explicit warp syncs in the epilogue code: {len(syncs) if syncs else 'none'}" +
            (": ptxas elided __syncwarp, the warp is provably converged there" if not syncs else "") +
            "); stores < BSYNC.RECONVERGENT < MEMBAR.GPU < REDG and stores / LDS < BSYNC < red_empty arrive hold on every path, so the "
            "order rests on in-order issue of a reconverged warp: " + ", ".join(f"{w} {a:#x}" for w, a in weak))


def check_B_EP(cfg, lay, ins, out, gt):
    reg = role_regions(cfg, lay)
    role_of = lambda x: reg[cfg.blk_of[cfg.a2i[x.addr]]]
    roles = Counter(reg[cfg.blk_of[i]] for i in range(len(ins)))
    out(f"  roles by control flow (instructions): consumer(C, reaches HGMMA only) {roles['C']}, epilogue(E, red_full wait only) "
        f"{roles['E']}, x warps(X) {roles['X']}, weight warp(W) {roles['W']}, pre-split {roles['pre']}, reaching no anchor {roles['-']}")
    by = {r: [x for x in ins if role_of(x) == r] for r in ("C", "E", "X", "W", "pre", "-")}
    count = lambda r, f: sum(1 for x in by[r] if f(x))
    stg = lambda x: x.mn in ("STG", "ST")
    out("  STG by role: " + ", ".join(f"{r} {count(r, stg)}" for r in by) + "   STS by role: " +
        ", ".join(f"{r} {count(r, lambda x: x.mn == 'STS')}" for r in by) + "   LDS by role: " +
        ", ".join(f"{r} {count(r, lambda x: x.mn == 'LDS')}" for r in by))
    out(f"  consumer code: HGMMA {count('C', lambda x: x.mn == 'HGMMA')}, REDG {count('C', is_red)}, MEMBAR.GPU "
        f"{count('C', lambda x: x.mn == 'MEMBAR' and '.GPU' in x.op)}, STG {count('C', stg)}; epilogue code: STG.E.U16 "
        f"{count('E', is_inter_store)}, STG.E (32-bit) {count('E', lambda x: stg(x) and not is_inter_store(x))}, REDG {count('E', is_red)}")
    # no done / dfree barrier operations at all
    dd = [x for x in ins if x.mn == "SYNCS" and ("ARRIVE" in x.op or "TRYWAIT" in x.op) and lay.kind(x.imm) in ("done", "dfree")]
    out(f"  done / dfree barrier operations (arrive / try_wait): {len(dd)} {hx([x.addr for x in dd])} (expected none in EP 1)")
    rw_ = [x for x in by["C"] if x.mn == "SYNCS" and "TRYWAIT" in x.op and lay.kind(x.imm) == "rempty"]
    out(f"  consumer red_empty try_waits (buffer reuse, taken only when use > 0, a runtime condition): {len(rw_)} {hx([x.addr for x in rw_])}")
    arr = [x for x in ins if x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "rfull"]
    out(f"  red_full arrives: {len(arr)} {hx([x.addr for x in arr])}, roles {sorted(set(role_of(x) for x in arr))}, "
        f"guarded (lane-conditional by predicate): {hx([x.addr for x in arr if x.guard])}  (red_full init count = every consumer "
        f"thread, KS x RG x 128, so every consumer thread must arrive)")
    nvar = {8: 1, 16: 2, 32: 3, 64: 4}.get(lay.nt, 0) * (2 if gt == 2 else 1)
    out(f"  (expected {nvar} consumer arrives if one per NTC variant x phase and not merged)")
    stsC = [x for x in by["C"] if x.mn == "STS"]
    if not arr or not stsC:
        out("  (B-EP) UNSURE: no consumer STS or no red_full arrive found")
        return "UNSURE(no STS / arrive found)"
    watch = lambda x: (x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "rfull") or x.mn == "EXIT" or \
        (x.mn == "SYNCS" and "TRYWAIT" in x.op and lay.kind(x.imm) == "full")
    an = run_cfg(cfg, lay, {"dflow": 1, "pdl": 0}, watch, ep=True, sts={x.addr for x in stsC})
    no_sts, late, nb = [], [], 0
    for a, st in sorted(an.obs.items()):
        x = ins[cfg.a2i[a]]
        if x.mn == "SYNCS" and ".ARRIVE" in x.op:
            if not has(st, "STSEEN"):
                no_sts.append(a)
        else:
            nb += 1
            if role_of(x) in ("C", "pre", "-") and not has(st, "CLEAN_P"):
                late.append(a)
    out(f"  partial STS before every red_full arrive on every path (an arrive without a preceding STS since the previous arrive): "
        f"{hx(no_sts) if no_sts else 'none'}")
    out(f"  {nb} task boundaries (full-barrier try_wait / EXIT) checked; an STS after the last arrive (or without arrive) reaches "
        f"{hx(late) if late else 'none'}")
    after = []                                   # structural cross check as in B: STS reachable after an arrive before the boundary
    boundary = lambda y: y.mn == "EXIT" or (y.mn == "SYNCS" and "TRYWAIT" in y.op and lay.kind(y.imm) == "full")
    for ar in arr:
        seen, work, first = set(), [cfg.blk_of[cfg.a2i[ar.addr]]], True
        while work:
            b = work.pop()
            lo, hi = cfg.blocks[b]
            start = cfg.a2i[ar.addr] + 1 if first else lo
            first, stop = False, False
            for i in range(start, hi + 1):
                if boundary(ins[i]):
                    stop = True; break
                if ins[i].mn == "STS":
                    after.append((ar.addr, ins[i].addr))
            if not stop:
                for s_, _ in cfg.succ[b]:
                    if s_ not in seen:
                        seen.add(s_); work.append(s_)
    out(f"  STS reachable after a red_full arrive before the next boundary: {after if after else 'none'}")
    problems = []
    if count("C", stg) or count("X", stg) or count("W", stg):
        problems.append(f"STG in consumer / x / weight code C {hx([x.addr for x in by['C'] if stg(x)])} X {count('X', stg)} W {count('W', stg)}")
    if count("C", is_red) or count("C", lambda x: x.mn == 'MEMBAR' and '.GPU' in x.op):
        problems.append("REDG / MEMBAR.GPU in consumer code")
    if dd:
        problems.append(f"done / dfree barrier operations {hx([x.addr for x in dd])}")
    if any(role_of(x) != "C" for x in arr) or any(x.guard for x in arr):
        problems.append(f"red_full arrive outside the consumer region or lane-guarded {hx([x.addr for x in arr if role_of(x) != 'C' or x.guard])}")
    if no_sts or late or after:
        problems.append(f"STS order: arrive without STS {hx(no_sts)}, late STS {hx(late)} {after}")
    if problems:
        return "FAIL: " + "; ".join(problems)
    other = count("pre", stg) + count("-", stg)
    if other or not count("E", stg):
        return f"UNSURE: STG outside any role {other}, epilogue STG {count('E', stg)}"
    return "PASS"


def phase_candidates(ins):
    """GT 2 phase counter 'phz' (for phz < 2: k2 = phz == 1): registers compared against both the immediate 1 and 2."""
    seen = {"0x1": set(), "0x2": set()}
    for x in ins:
        if x.mn == "ISETP" and len(x.ops) >= 4 and x.ops[3] in seen and name_of(x.ops[2]):
            seen[x.ops[3]].add(name_of(x.ops[2]))
    return sorted(seen["0x1"] & seen["0x2"])


def pick_phase_reg(cands, states):
    """the candidate that is a known 0 / 1 in every state at the LDGSTS and takes both values (unique, else None)."""
    ok = []
    for r in cands:
        vs = [dict(v).get(r) for _, v in states]
        if vs and None not in vs and set(vs) == {0, 1}:
            ok.append(r)
    return ok[0] if len(ok) == 1 else None


def check_C(cfg, lay, ins, out, gt):
    """returns {config label: (verdict, detail)}."""
    lds = [x for x in ins if x.mn == "LDGSTS"]
    acq = [x for x in ins if x.mn.startswith("LDG") and "STRONG.GPU" in x.op]
    cc = [x for x in ins if x.mn == "CCTL"]
    bulk = [x for x in ins if x.mn == "ACQBULK"]
    out(f"  LDGSTS {len(lds)} (addresses {hx([x.addr for x in lds])}), ACQBULK {hx([x.addr for x in bulk])}, "
        f"LDG.E.STRONG.GPU {hx([x.addr for x in acq])}, CCTL.IVALL {hx([x.addr for x in cc])}")
    out("  ld.acquire.gpu compiled to LDG.E.STRONG.GPU + CCTL.IVALL (the loop-exit path: the polling LDG.E.STRONG.GPU, then "
        "CCTL.IVALL, the final acquire's own load folded away); ld.relaxed.gpu = LDG.E.STRONG.GPU alone; "
        "griddepcontrol.wait = ACQBULK")
    sync = lambda f: "ACQ" in f or "BULK" in f
    cands = phase_candidates(ins) if gt == 2 else []
    if gt == 2:
        out(f"  GT 2: both phases share one LDGSTS group (single phz loop); phase counter candidates (registers compared with "
            f"the immediates 1 and 2): {cands}")
    configs = [("dflow=1", {"dflow": 1, "pdl": 0}),
               ("dflow=0 pdl=1", {"dflow": 0, "pdl": 1}),
               ("dflow=0 pdl=0", {"dflow": 0, "pdl": 0})]
    if gt == 2:
        configs = configs[:1]                 # wsk_fused always passes dflow = 1, pdl = 0
    result = {}
    for label, conf in configs:
        rec = {}
        for a1 in (False, True):
            an = run_cfg(cfg, lay, conf, lambda x: x.mn == "LDGSTS", a1=a1)
            nl = sum(1 for x in lds if x.addr in an.obs)
            phz = pick_phase_reg(cands, [st for x in lds for st in an.obs.get(x.addr, [])]) if gt == 2 else None
            bad, excused = {}, set()
            for x in lds:
                for st in an.obs.get(x.addr, []):
                    if sync(st[0]):
                        continue
                    if phz and dict(st[1]).get(phz) == 0:             # phz == 0: K1 phase (hidden rows), no wait needed
                        excused.add(x.addr)
                    else:
                        bad.setdefault(x.addr, []).append(st)
            rec[a1] = bad
            tag = "A1    " if a1 else "strict"
            extra = (f"; A1 used at {[f'{x.addr:#x} {x.text}' for x in ins if x.addr in an.a1_log]}" if a1 and an.a1_log else "") + \
                    (f"; excused: states with {phz} == 0 (phz, K1 phase = hidden rows) lack a sync at {hx(sorted(excused))}"
                     if excused else "") + \
                    (f"; state sets widened {an.collapsed}x" if an.collapsed else "")
            if not bad:
                out(f"  [{label}] {tag}: all {nl} reachable LDGSTS have ACQBULK / acquire on every path{extra}")
            else:
                out(f"  [{label}] {tag}: {len(bad)} of {nl} LDGSTS reachable without a sync on some path: {hx(sorted(bad))}{extra}")
        if not rec[False]:
            v = "PASS"
        elif not rec[True]:
            v = "PASS (assuming A1: the expert id is never the -1 'nothing polled yet' sentinel, so the first task always polls)"
        elif label == "dflow=0 pdl=0":
            v = ("no wait by design: plain (non-PDL) launch, K2 starts after K1 completes in stream order; "
                 f"LDGSTS without sync at {hx(sorted(rec[True]))}")
        else:
            v = f"FAIL/UNSURE: LDGSTS without sync at {hx(sorted(rec[True]))}"
        result[label] = v
    return result


# ------------------------------------------------------------------------------------------------ driver
def sass_of(so, mangled):
    return subprocess.run([CUOBJDUMP, "-sass", "-fun", mangled, so], capture_output=True, text=True, check=True).stdout


def res_usage(so):
    cur, res = "", {}
    for line in subprocess.run([CUOBJDUMP, "-res-usage", so], capture_output=True, text=True, check=True).stdout.splitlines():
        if "Function" in line:
            cur = line.split("Function")[1].strip().rstrip(":")
        elif "REG" in line and cur:
            res[cur] = dict(kv.split(":", 1) for kv in line.split() if ":" in kv)
    return res


def counts(ins, lay):
    c = Counter()
    for x in ins:
        c[x.mn] += 1
        if x.mn == "SYNCS":
            sub = "EXCH" if ".EXCH" in x.op else ("TRYWAIT" if "TRYWAIT" in x.op else ("ARRIVE" if ".ARRIVE" in x.op else x.op))
            c["SYNCS." + sub] += 1
            if sub in ("ARRIVE", "TRYWAIT"):
                c[f"SYNCS.{sub}[{lay.kind(x.imm) or '?'}]"] += 1
    return c


def audit(ins, gt, lay, out, ep=0, with_c=True):
    """checks A / B / C of one kernel (EP 1: A-EP / B-EP / C) -> (A verdict, B verdict, {C config: verdict})."""
    cfg = CFG(ins)
    an = run_cfg(cfg, lay, {"dflow": 1, "pdl": 0}, lambda x: False)
    unr = [ins[i] for i in range(len(ins)) if i not in reachable(an) and ins[i].mn not in ("NOP", "BRA", "BPT")]
    out(f"    CFG: {len(cfg.blocks)} basic blocks; with dflow=1 every instruction is reachable except padding and "
        f"{[f'{x.addr:#x} {x.op}' for x in unr] if unr else 'nothing else'}; up to {max(len(v) for v in an.IN.values())} "
        f"states per block, {an.collapsed} widenings")
    warn = []
    if cfg.indirect:
        warn.append(f"indirect branches {hx([x.addr for x in cfg.indirect])}")
    bs = cfg.bsync_ok()
    if bs:
        warn.append(f"BSSY targets not right after a BSYNC: {hx([x.addr for x in bs])}")
    if warn:
        out("    CFG WARNING: " + "; ".join(warn))
    va = vb = "n/a"
    vc = {}
    if ep:
        out("(A-EP) epilogue warp: output stores < warp sync < red_empty arrive; MEMBAR.GPU + REDG after the sync")
        va = check_A_EP(cfg, lay, ins, out, gt)
        out(f"  => (A-EP) {va}")
        out("(B-EP) consumers: partial STS < per-thread red_full arrive; no global store in consumer code")
        vb = check_B_EP(cfg, lay, ins, out, gt)
        out(f"  => (B-EP) {vb}")
    elif gt in (1, 2):
        out("(A) DFL release (release warp)")
        va = check_A(cfg, lay, ins, out)
        out(f"  => (A) {va}")
        out("(B) consumer epilogue: inter stores before the done arrive")
        vb = check_B(cfg, lay, ins, out)
        out(f"  => (B) {vb}")
    if gt in (0, 2) and with_c:
        out("(C) x-producer: LDGSTS of inter rows after ACQBULK / acquire")
        vc = check_C(cfg, lay, ins, out, gt)
        for label, v in vc.items():
            out(f"  => (C) [{label}] {v}")
    return va, vb, vc


def kernels(so):
    ru = res_usage(so)
    for mangled in ru:
        m = KERNEL_RE.fullmatch(mangled)
        if m:
            yield mangled, ru[mangled], Kern(*(int(v) for v in m.groups()))


def report(so):
    ks = list(kernels(so))
    arch = subprocess.run([CUOBJDUMP, "-lelf", so], capture_output=True, text=True).stdout
    arch = re.search(r"sm_\d+a?", arch)
    print(f"# wsk SASS ordering audit of {so}  ({arch.group() if arch else 'arch ?'})\n# cuobjdump: {CUOBJDUMP}\n# {len(ks)} wsk_gemm kernels "
          f"({sum(1 for _, _, k in ks if k.pr != 0)} probes skipped (PR != 0), {sum(1 for _, _, k in ks if k.pr == 0 and k.ep)} EP 1)\n")
    if arch and arch.group() != "sm_90a":
        print(f"# WARNING: {arch.group()} build, not sm_90a (no HGMMA): the audit is meaningless here\n")
    summary = []
    for mangled, r, k in ks:
        nc, ks_, kps, s, nt, rw, ep, minb, pr, gt = k
        if pr != 0:
            continue
        ins = parse_sass(sass_of(so, mangled))
        lay = Layout(nc, ks_, kps, s, nt, rw)
        tag = (f"GT{gt} ({'K1' if gt == 1 else 'K2' if gt == 0 else 'fused K1+K2'}) NC{nc} KS{ks_} KPS{kps} S{s} NT{nt} RW{rw} EP{ep} "
               f"MINB{minb}")
        lines = []
        out = lines.append
        out(f"=== {tag}  [{mangled}]")
        c = counts(ins, lay)
        inits = sorted(x.imm for x in ins if x.mn == "SYNCS" and ".EXCH" in x.op)
        layout_ok = inits == [lay.bars0 + 8 * k for k in range(lay.nbar)]
        out(f"(D) REG {r['REG']} STACK {r['STACK']} SHARED {r['SHARED']} LOCAL {r['LOCAL']}; {len(ins)} instructions")
        out(f"    UBLKCP {c['UBLKCP']}  LDGSTS {c['LDGSTS']}  HGMMA {c['HGMMA']}  BAR {c['BAR']}  EXIT {c['EXIT']}  "
            f"ACQBULK {c['ACQBULK']}  MEMBAR {c['MEMBAR']}  CCTL {c['CCTL']}  REDG {c['REDG']}  "
            f"STG.E.U16 {sum(1 for x in ins if is_inter_store(x))}  STG(all) {c['STG'] + c['ST']}  STS {c['STS']}  LDS {c['LDS']}  "
            f"WARPSYNC {c['WARPSYNC']}  BSYNC {c['BSYNC']}  STL/LDL {c['STL'] + c['LDL']}  BPT.TRAP {c['BPT']}")
        out("    SYNCS: " + "  ".join(f"{k} {v}" for k, v in sorted(c.items()) if k.startswith("SYNCS")))
        out(f"    barrier array at smem +{lay.bars0:#x} ({lay.nbar} barriers: full/empty {lay.S} each, rfull/rempty 2, done/dfree 4); "
            f"init layout vs SYNCS.EXCH immediates: {'MATCH' if layout_ok else 'MISMATCH ' + hx(inits)}")
        if not layout_ok:
            out("    WARNING: barrier layout mismatch, barrier classification unreliable")
        va, vb, vc = audit(ins, gt, lay, out, ep)
        print("\n".join(lines) + "\n")
        summary.append((tag, ep, va, vb, vc))
    print("=" * 100 + "\nSUMMARY (A / B / C per kernel; EP 1 kernels: A-EP / B-EP / C)")
    for tag, ep, va, vb, vc in summary:
        print(f"{tag}\n    {'A-EP' if ep else 'A'}: {va}\n    {'B-EP' if ep else 'B'}: {vb}")
        if not vc:
            print("    C: n/a")
        for label, v in vc.items():
            print(f"    C [{label}]: {v}")
    print(NOTES)


NOTES = """
NOTES (what this audit does and does not establish)
 * A / B / C are per-thread path properties of the SASS.  They are proven for all paths of the CFG with the runtime flags
   (dflow, pdl) fixed per configuration; nothing here executes on a GPU.
 * C, A1: the poll in wsk_produce_x runs only `if (e != pe)`; pe starts at -1.  The dataflow cannot know e != -1, so the strict
   run reports the first-task shortcut path; A1 (expert id never the sentinel) closes it.  Later tasks inherit the acquire of
   the earlier poll: that the shortcut compares the *same expert* (e == pe) is source-level logic that SASS cannot confirm.
 * C, GT 2: one LDGSTS group serves both phases; phz == 0 states (hidden rows) are excused, phz == 1 states must hold an acquire.
 * B: the done arrive is a plain mbarrier.arrive (release.cta, SYNCS.ARRIVE) with no MEMBAR between the inter stores and it;
   the gpu-scope visibility of the other warps' stores comes from the release warp's acquire (try_wait) + MEMBAR.ALL.GPU
   (PTX cumulativity).  Valid in the PTX memory model; the SASS audit only orders the instructions.
 * Barrier kinds come from the immediate of the SYNCS address (S * STB + 8 * index, layout cross-checked against the
   SYNCS.EXCH inits).  Arrives whose address is register-only are the x warps' full[] arrives, not done arrives (done-arrive
   count == number of NTC variants of the K1 epilogue, cross-checked in B).
 * EP 1, A-EP: the source has __syncwarp() between the epilogue warp's buffer reads / output stores and lane 0's red_empty arrive,
   MEMBAR (fence.acq_rel.gpu) and REDG.  ptxas drops it when it proves the warp converged (the stores sit in `if (idx < cn)`
   regions closed by BSYNC.RECONVERGENT, the lane-0 section starts after them).  The verdict is then WEAK, not PASS: the audit
   proves stores / LDS < BSYNC < arrive / MEMBAR.GPU < REDG on every path, which is the order in which the warp issues them; that
   MEMBAR.ALL.GPU issued by lane 0 covers the other lanes' STG of the same warp is the hardware's per-warp membar behaviour
   (not provable from SASS), and the PTX-level justification (syncwarp -> fence by lane 0) is gone.
 * EP 1, B-EP: the roles are inferred from control flow (see the docstring), the red_full arrive count is per thread (unguarded
   SYNCS.ARRIVE ...A1T0), the consumer STS are those in blocks that reach HGMMA only (the routing prologue's STS are excluded).
"""


# ------------------------------------------------------------------------------------------------ self test
def mutate(ins, pick, new="NOP"):
    return [Ins(x.addr, new) if pick(x) else x for x in ins]


def selftest(so):
    """negative controls: break the SASS in memory (never the kernels) and require the audit to notice."""
    ep0, ep1 = {}, {}
    for mangled, _, k in kernels(so):
        if k.pr == 0:
            if k.ep:
                ep1.setdefault((k.gt, k.rw), (mangled, k))
            else:
                ep0.setdefault(k.gt, (mangled, k))
    null = lambda *_: None
    n_bad = 0

    def expect(name, ok):
        nonlocal n_bad
        n_bad += not ok
        print(f"  {'OK  ' if ok else 'MISS'} {name}")

    def lay_of(k):
        return Layout(k.nc, k.ks, k.kps, k.s, k.nt, k.rw)

    print("--- EP 0 kernels (the r19-style done barrier + release warp)")
    base = {}
    for gt, (mangled, k) in sorted(ep0.items()):
        ins = parse_sass(sass_of(so, mangled))
        lay = lay_of(k)
        base[gt] = (ins, lay)
        va, vb, vc = audit(ins, gt, lay, null, 0)
        print(f"GT{gt} {tuple(k)}: unmutated A={va[:4]} B={vb[:4]} C={[v[:4] for v in vc.values()]}")
    isdone = lambda lay: (lambda x: x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "done")
    for gt in (1, 2):
        if gt not in base:
            continue
        ins, lay = base[gt]
        gpu = lambda x: x.mn == "MEMBAR" and ".GPU" in x.op
        va, _, _ = audit(mutate(ins, gpu), gt, lay, null, 0)
        expect(f"EP0 GT{gt}: MEMBAR.ALL.GPU removed -> A FAILs", va.startswith("FAIL"))
        wd = lambda x: x.mn == "SYNCS" and "TRYWAIT" in x.op and lay.kind(x.imm) == "done"
        va, _, _ = audit(mutate(ins, wd), gt, lay, null, 0)
        expect(f"EP0 GT{gt}: done try_wait removed -> A FAILs", va.startswith("FAIL"))
        _, vb, _ = audit(mutate(ins, isdone(lay)), gt, lay, null, 0)
        expect(f"EP0 GT{gt}: all done arrives removed -> B not PASS ({vb[:6]})", not vb.startswith("PASS"))
        first = next(i for i, x in enumerate(ins) if isdone(lay)(x))
        _, vb, _ = audit([Ins(x.addr, "NOP") if i == first else x for i, x in enumerate(ins)], gt, lay, null, 0)
        expect(f"EP0 GT{gt}: the first done arrive removed -> B FAILs", vb.startswith("FAIL"))
        mut = list(ins)
        mut[first + 1] = Ins(ins[first + 1].addr, "STG.E.U16 desc[UR12][R10.64], R13")
        _, vb, _ = audit(mut, gt, lay, null, 0)
        expect(f"EP0 GT{gt}: an STG.E.U16 right after the first done arrive -> B FAILs", vb.startswith("FAIL"))
    for gt in (0, 2):
        if gt not in base:
            continue
        ins, lay = base[gt]
        rel = next((x.addr for x in ins if x.mn == "MEMBAR" and ".GPU" in x.op), -1)
        cc = lambda x: x.mn == "CCTL" and x.addr > rel     # keep the release warp's CCTL (GT 2), drop the acquires
        _, _, vc = audit(mutate(ins, cc), gt, lay, null, 0)
        expect(f"EP0 GT{gt}: acquire CCTL.IVALL removed -> C (dflow=1) not PASS", not vc["dflow=1"].startswith("PASS"))
        if gt == 0:
            _, _, vc = audit(mutate(ins, lambda x: x.mn == "ACQBULK"), gt, lay, null, 0)
            expect("EP0 GT0: ACQBULK removed -> C (dflow=0 pdl=1) not PASS", not vc["dflow=0 pdl=1"].startswith("PASS"))
        strong = lambda x: x.mn.startswith("LDG") and "STRONG.GPU" in x.op
        _, _, vc = audit(mutate(ins, strong), gt, lay, null, 0)
        expect(f"EP0 GT{gt}: strong (poll / acquire) loads removed -> C (dflow=1) not PASS", not vc["dflow=1"].startswith("PASS"))

    print("--- EP 1 kernels (epilogue warp; consumers hand partials over through red_full)")
    for (gt, _), (mangled, k) in sorted(ep1.items()):
        ins = parse_sass(sass_of(so, mangled))
        lay = lay_of(k)
        L = f"EP1 GT{gt} {tuple(k)[:7]}"
        AB = lambda m: audit(m, gt, lay, null, 1, with_c=False)
        va, vb, vc = audit(ins, gt, lay, null, 1)
        print(f"{L}: unmutated A-EP={va[:60]} B-EP={vb[:30]} C={[v[:4] for v in vc.values()]}")
        expect(f"{L}: unmutated A-EP is PASS or WEAK, B-EP is PASS", (va.startswith("PASS") or va.startswith("WEAK")) and vb.startswith("PASS"))
        # A-EP
        va, _, _ = AB(mutate(ins, lambda x: x.mn == "MEMBAR" and ".GPU" in x.op))
        expect(f"{L}: MEMBAR.ALL.GPU removed -> A-EP FAILs", va.startswith("FAIL"))
        va, _, _ = AB(mutate(ins, lambda x: is_warp_sync(x) or x.mn == "BSYNC"))
        expect(f"{L}: warp sync(s) removed (WARPSYNC / BAR.WARP and the BSYNC reconvergences that stand in for an elided "
               f"__syncwarp) -> A-EP FAILs", va.startswith("FAIL"))
        isrf = lambda x: x.mn == "SYNCS" and "TRYWAIT" in x.op and lay.kind(x.imm) == "rfull"
        va, _, _ = AB(mutate(ins, isrf))
        expect(f"{L}: all red_full try_waits removed -> A-EP FAILs", va.startswith("FAIL"))
        g0 = next(x.addr for x in ins if x.mn == "MEMBAR" and ".GPU" in x.op)
        va, _, _ = AB(mutate(ins, lambda x: isrf(x) and x.addr < g0))
        expect(f"{L}: the K1-phase red_full try_waits (before the fence) removed -> A-EP FAILs", va.startswith("FAIL"))
        m = next(i for i, x in enumerate(ins) if x.mn == "MEMBAR" and ".GPU" in x.op)
        blk = CFG(ins)
        reg = role_regions(blk, lay)
        role = lambda i: reg[blk.blk_of[i]]
        syncs = [i for i in range(m) if is_warp_sync(ins[i]) and role(i) == "E"]
        bs = [i for i in range(m) if ins[i].mn == "BSYNC" and role(i) == "E"]
        # positive control for the strict chain: every reconvergence in the epilogue code stands in as an explicit WARPSYNC.ALL
        allsync = [Ins(x.addr, "WARPSYNC.ALL") if (x.mn == "BSYNC" and role(i) == "E") else x for i, x in enumerate(ins)]
        va, _, _ = AB(allsync)
        expect(f"{L}: [positive control] every epilogue BSYNC replaced by WARPSYNC.ALL -> A-EP PASS ({va[:4]})", va == "PASS")
        last = (syncs or bs)[-1]                          # the last warp sync / reconvergence before the fence
        mut = list(allsync)
        mut[last] = Ins(ins[last].addr, "NOP")
        va, _, _ = AB(mut)
        expect(f"{L}: ... and the (last) warp sync before the fence removed -> A-EP FAILs", va.startswith("FAIL"))
        mut = list(allsync)
        mut[m - 1] = Ins(ins[m - 1].addr, "STG.E.U16 desc[UR14][R6.64], R5")
        va, _, _ = AB(mut)
        expect(f"{L}: ... and an output store between the warp sync and the fence -> A-EP FAILs", va.startswith("FAIL"))
        if syncs:                                         # explicit warp sync in the SASS itself: remove it
            mut = list(ins)
            mut[syncs[-1]] = Ins(ins[syncs[-1]].addr, "NOP")
            va, _, _ = AB(mut)
            expect(f"{L}: the last explicit warp sync before the fence removed -> A-EP not PASS ({va[:4]})", not va.startswith("PASS"))
        mut = list(ins)
        mut[m - 1] = Ins(ins[m - 1].addr, "STG.E.U16 desc[UR14][R6.64], R5")
        va, _, _ = AB(mut)
        expect(f"{L}: an output store after the last reconvergence, right before the fence -> A-EP FAILs", va.startswith("FAIL"))
        rem = [i for i, x in enumerate(ins) if x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "rempty"]
        va, _, _ = AB(mutate(ins, lambda x: x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "rempty"))
        expect(f"{L}: all red_empty arrives removed -> A-EP not PASS/WEAK ({va[:4]})", not (va.startswith("PASS") or va.startswith("WEAK")))
        mut = list(ins)                                   # a partial LDS after the last reconvergence, right before the arrive
        pj = max(i for i in range(rem[0]) if not CFG.ends_block(ins[i]) and ins[i].mn not in ("BSSY", "BSYNC", "SYNCS"))
        mut[pj] = Ins(ins[pj].addr, "LDS R0, [R1]")
        va, _, _ = AB(mut)
        expect(f"{L}: an LDS (buffer read) right before the first red_empty arrive -> A-EP FAILs", va.startswith("FAIL"))
        # B-EP
        arr = [i for i, x in enumerate(ins) if x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "rfull"]
        _, vb, _ = AB(mutate(ins, lambda x: x.mn == "SYNCS" and ".ARRIVE" in x.op and lay.kind(x.imm) == "rfull"))
        expect(f"{L}: all red_full arrives removed -> B-EP not PASS ({vb[:6]})", not vb.startswith("PASS"))
        _, vb, _ = AB([Ins(x.addr, "NOP") if i == arr[0] else x for i, x in enumerate(ins)])
        expect(f"{L}: the first red_full arrive removed -> B-EP FAILs", vb.startswith("FAIL"))
        nxt = next(i for i in range(arr[0] + 1, len(ins)) if not CFG.ends_block(ins[i]) and ins[i].mn not in ("BSSY", "BSYNC"))
        mut = list(ins)
        mut[nxt] = Ins(ins[nxt].addr, "STS [R4], R5")
        _, vb, _ = AB(mut)
        expect(f"{L}: an STS right after the first red_full arrive -> B-EP FAILs", vb.startswith("FAIL"))
        _, vb, _ = AB([Ins(x.addr, "NOP") if (x.mn == "STS" and role(i) == "C") else x for i, x in enumerate(ins)])
        expect(f"{L}: all consumer partial STS removed -> B-EP not PASS ({vb[:6]})", not vb.startswith("PASS"))
        sts0 = next(i for i, x in enumerate(ins) if x.mn == "STS" and role(i) == "C")
        mut = list(ins)
        mut[sts0] = Ins(ins[sts0].addr, "STG.E.U16 desc[UR14][R6.64], R5")
        _, vb, _ = AB(mut)
        expect(f"{L}: a global store (STG) in consumer code -> B-EP FAILs", vb.startswith("FAIL"))
        mut = list(ins)
        mut[nxt] = Ins(ins[nxt].addr, f"SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR5+{lay.bars0 + 8 * (2 * lay.S + 4):#x}], RZ")
        _, vb, _ = AB(mut)
        expect(f"{L}: a done-barrier arrive in an EP 1 kernel -> B-EP FAILs", vb.startswith("FAIL"))
        if gt in (0, 2):
            rel = next((x.addr for x in ins if x.mn == "MEMBAR" and ".GPU" in x.op), -1)
            _, _, vc = audit(mutate(ins, lambda x: x.mn == "CCTL" and x.addr > rel), gt, lay, null, 1)
            expect(f"{L}: acquire CCTL.IVALL removed -> C (dflow=1) not PASS", not vc["dflow=1"].startswith("PASS"))
    if not ep1:
        print("  (no EP 1 kernel in this build: EP 1 controls not run)")
    print(f"selftest: {'all negative controls detected' if not n_bad else str(n_bad) + ' NOT DETECTED'}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    so = args[0]
    if os.path.isdir(so):
        so = next(os.path.join(so, f) for f in sorted(os.listdir(so)) if f.endswith(".so"))
    if "--selftest" in sys.argv:
        selftest(so)
    else:
        report(so)


if __name__ == "__main__":
    main()
