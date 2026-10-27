import collections
import pathlib
import re

P = pathlib.Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/r19fc_audit/mkw_inline.sass")
text = P.read_text()
sections = re.split(r"\n\s*//--------------------- \.text\.", text)[1:]
ins_re = re.compile(r"/\*([0-9a-f]+)\*/\s+(.*?);")
file_re = re.compile(r'//## File "[^"]+", line (\d+)(?: inlined at "[^"]+", line (\d+))?')
summary = []
for sec in sections:
    name = sec.split("\n", 1)[0].strip()
    if "mkw_gemmILi2ELi1ELi128ELi8E" not in name:
        continue
    gated = "ELb1E" in name
    ins = []
    annotations = []
    for line in sec.splitlines():
        fm = file_re.search(line)
        if fm:
            annotations.append((int(fm.group(1)), int(fm.group(2)) if fm.group(2) else None))
        im = ins_re.search(line)
        if im:
            ins.append({"addr": int(im.group(1), 16), "text": im.group(2).strip(), "ann": annotations})
            annotations = []
    for i in ins:
        chain = [a for a in i["ann"] if a[0] == 22]
        i["copy"] = None
        i["context"] = None
        if chain and re.match(r"(?:@!?P\d+\s+)?LDGSTS", i["text"]):
            origin = chain[0][1]
            i["copy"] = "x" if origin == 310 else "w" if origin in (317, 318) else "?"
            for a in i["ann"]:
                if a[0] == origin and a[1] is not None:
                    i["context"] = a[1]
                    break
        i["wait"] = next((a[1] for a in i["ann"] if a[0] == 19 and a[1] in (333, 483)), None)
    copies = collections.Counter((i["copy"], i["context"]) for i in ins if i["copy"])
    assert "?" not in {c[0] for c in copies}
    waits = [i for i in ins if i["wait"] == 333 and i["text"] == "ACQBULK"]
    assert len(waits) == 4, (name, len(waits))
    x_first = [i for i in ins if i["copy"] == "x" and i["context"] == 336]
    w_first = [i for i in ins if i["copy"] == "w" and i["context"] == 330]
    nx = nw = 0
    for n, wait in enumerate(waits):
        lo, hi = wait["addr"], waits[n + 1]["addr"] if n + 1 < len(waits) else 1 << 60
        xs = [i for i in x_first if lo < i["addr"] < hi]
        ws = [i for i in w_first if i["addr"] < lo and (n == 0 or i["addr"] > waits[n - 1]["addr"])]
        assert xs and ws
        nx += len(xs)
        nw += len(ws)
    assert nx == len(x_first) and nw == len(w_first)
    exits = [i for i in ins if re.match(r"(?:@!?P\d+\s+)?EXIT\b", i["text"])]
    exit_waits = [i for i in ins if i["wait"] == 483]
    assert len(exits) == 2 and len(exit_waits) == 1
    assert exits[0]["text"].startswith("@!P0") and exit_waits[0]["addr"] < exits[1]["addr"]
    dep = [i for i in ins if i["text"].startswith("DEPBAR.LE SB0, 0x5")]
    for i in dep:
        following = [j for j in ins if i["addr"] < j["addr"] < i["addr"] + 0x100]
        fence = next((j for j in following if j["text"].startswith("FENCE.VIEW.ASYNC.S")), None)
        bar = next((j for j in following if j["text"].startswith("BAR.SYNC") and "0x0" in j["text"]), None)
        assert fence and bar and fence["addr"] < bar["addr"], hex(i["addr"])
        later = [j for j in ins if j["addr"] > bar["addr"]]
        read = next((j for j in later if j["text"].startswith(("LDS", "HGMMA"))), None)
        assert read and not any(j["text"].startswith(("LDS", "HGMMA")) and j["addr"] < bar["addr"] for j in following if j["addr"] > fence["addr"])
    assert len(dep) == 8, len(dep)
    assert any(i["text"].startswith("PREEXIT") for i in ins[:20])
    assert not any(re.match(r"(?:@!?P\d+\s+)?MBAR", i["text"]) for i in ins)
    wg1 = sum(i["text"].startswith("WARPGROUP.DEPBAR.LE") and "0x1" in i["text"] for i in ins)
    wg0 = sum(i["text"].startswith("WARPGROUP.DEPBAR.LE") and "0x0" in i["text"] for i in ins)
    summary.append((name, len(ins), copies, len(dep), wg1, wg0))

for name, n, copies, dep, wg1, wg0 in summary:
    kind = "K1" if "ELb1E" in name else "K2"
    print(f"{kind}: {n} instructions; copies={dict(copies)}; 4/4 wfirst prologues have weights<ACQBULK<x; "
          f"2 exits with pdlx ACQBULK; {dep} cp_wait/fence/barrier sites; wgmma wait1={wg1} wait0={wg0}; no mbarrier", flush=True)
assert len(summary) == 2
print("ALL OK", flush=True)
