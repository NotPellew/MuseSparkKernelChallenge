import csv, sys, re, collections
f = sys.argv[1]
rows = []
with open(f) as fh:
    r = csv.reader(fh)
    first = next(r)
    hdr = next(r)
    for row in r:
        if len(row) < 5: continue
        rows.append(dict(zip(hdr, row)))
print(len(rows), "instructions")
def num(x):
    try: return float(x.replace(',', ''))
    except: return 0.0
tot_exec = sum(num(x["Instructions Executed"]) for x in rows)
tot_samp = sum(num(x["Warp Stall Sampling (All Samples)"]) for x in rows)
print("total warp instr executed", tot_exec, "samples", tot_samp)
# write a compact listing
with open("sass_list.txt", "w") as out:
    for i, x in enumerate(rows):
        out.write(f"{i:5d} {x['Address'][-5:]} ex={int(num(x['Instructions Executed'])):>9d} smp={int(num(x['Warp Stall Sampling (All Samples)'])):>6d} {x['Source'].strip()}\n")
