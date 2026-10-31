import torch,glob,hashlib,collections
P='h200/results/s10_skew/cases/pt/'
cases=['S8','S9','U9','S16','U16','S16F']; sides=['s10on','s10off','s10def','s9on','s9off','s8d','s8doff']
for cs in cases:
    print('==',cs)
    allfp=collections.OrderedDict()
    for s in sides:
        try: d=torch.load(P+f'{s}__{cs}.pt',map_location='cpu',weights_only=False)
        except Exception as e: print(s,'missing',e); continue
        calls=[('e',c) for c in d['eager']]+[('g',c) for c in d.get('graph',[])]
        fps=[]
        for kind,c in calls:
            h=hashlib.md5()
            for k in ('hidden','stream'): h.update(c[k].contiguous().view(torch.uint8).numpy().tobytes())
            o=h.hexdigest()[:6]
            r=hashlib.md5(c['rids'].contiguous().numpy().tobytes()+c['rwts'].contiguous().view(torch.int32).numpy().tobytes()).hexdigest()[:6]
            # per-token router row distinctness within call
            rows=set(c['rids'][t].numpy().tobytes()+c['rwts'][t].contiguous().view(torch.int32).numpy().tobytes() for t in range(c['rids'].shape[0]))
            fps.append(f"{kind}:{o}/r{r}/u{len(rows)}")
        print(f"  {s:7s}",' '.join(fps))
