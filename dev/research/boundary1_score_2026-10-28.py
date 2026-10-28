import math
# MEASURED net us (sliding, full) from verify_math_2026-10-28.out.txt
t={'d1':(77.04,83.52),'d16':(134.50,217.92),'d32':(159.47,313.16),'v1':(117.82,122.43),'v16':(256.20,342.69),'v32':(317.68,490.45)}
def score(delta):  # delta: load -> us saved per call (both variants)
    s=0
    for k,(a,b) in t.items():
        d=delta.get(k,0.0); s+=math.log((46*a+16*b)/(46*(a-d)+16*(b-d)))
    return (math.exp(s/6)-1)*100
print("consistency: removal ablation lo/hi (T<=32 2.0/3.7, v16 6.6/~, v32 ~/12.2)")
print(" lo", round(score({'d1':2.0,'d16':2.0,'d32':2.0,'v1':2.0,'v16':6.6,'v32':6.6}),2),
      " hi", round(score({'d1':3.7,'d16':3.7,'d32':3.7,'v1':3.7,'v16':12.2,'v32':12.2}),2), " claimed +2.74")
for d in (0.5,1.0,1.5,2.0,2.5,3.0,3.7):
    print(f"T<=32 uniform save {d} us -> score {score({k:d for k in ('d1','d16','d32','v1')}):+.2f} %")
for k in ('d1','d16','d32','v1'):
    print(k,"1us ->",f"{score({k:1.0}):+.3f} %")
print("--- design A (slice publish), _boundary1 kept at T=32 (d32 = 0)")
for lab,d in (("low",{'d1':-0.2,'v1':-0.2,'d16':-1.0}),("central",{'d1':1.5,'v1':1.5,'d16':1.0}),("high",{'d1':3.4,'v1':3.4,'d16':3.4})):
    print(lab,d,f"{score(d):+.2f} %")
print("--- design A forced at T=32 too, central d32 -0.5, low -4.3")
print(f"{score({'d1':1.5,'v1':1.5,'d16':1.0,'d32':-0.5}):+.2f}", f"{score({'d1':-0.2,'v1':-0.2,'d16':-1.0,'d32':-4.3}):+.2f}")
print("--- design B (recompute h in consumers, no grid acquire), T<=16")
for lab,d in (("low",{'d1':0.5,'v1':0.3,'d16':-0.5}),("central",{'d1':2.0,'v1':1.8,'d16':1.2}),("high",{'d1':3.2,'v1':3.2,'d16':2.8})):
    print(lab,d,f"{score(d):+.2f} %")
print("cap T<=16 only (removal 2.0/3.7):",f"{score({'d1':2.0,'v1':2.0,'d16':2.0}):+.2f}",f"{score({'d1':3.7,'v1':3.7,'d16':3.7}):+.2f}")
