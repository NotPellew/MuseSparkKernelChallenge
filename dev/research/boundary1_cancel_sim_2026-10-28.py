import numpy as np
rng=np.random.default_rng(1); N=8192; P=256; f=np.float32
def run(scale_s,keep,eps=1e-5):
    al=(1+0.1*rng.standard_normal(N)); be=(0.5+0.1*rng.standard_normal(N))
    s=(scale_s*rng.standard_normal(N)).astype(f).astype(np.float64)
    a=rng.standard_normal(N).astype(f).astype(np.float64)        # o-proj output (fp32 here)
    r=1/np.sqrt(np.mean(a*a)+1e-8)
    # choose alpha so alpha*s cancels beta*a*r up to 'keep': alpha = (-(1-keep) beta a r + keep*noise)/s
    al=(-(1-keep)*be*a*r+keep*scale_s*rng.standard_normal(N))/s
    s1=al*s+be*a*r
    ref=1/np.sqrt(np.mean(s1*s1)+eps)
    A=(al*s).astype(f); B=(be*a).astype(f); a32=a.astype(f)
    sm=lambda X: np.sum(X.reshape(P,-1),axis=1,dtype=f).sum(dtype=f)
    q0,q1,q2,q3=sm(a32*a32),sm(A*A),sm(A*B),sm(B*B)
    r32=f(1)/np.sqrt(q0/f(N)+f(1e-8))
    v=(q1+f(2)*r32*q2+r32*r32*q3)/f(N)
    r1=f(1)/np.sqrt(max(v,f(0))+f(eps))
    # direct fp32 path (what _boundary1 does): s1 in fp32 then sum of squares
    s1d=(A+B*r32); vd=sm(s1d*s1d)/f(N); r1d=f(1)/np.sqrt(vd+f(eps))
    return np.mean(s1*s1), abs(float(r1)-ref)/ref, abs(float(r1d)-ref)/ref
for sc in (1.0,30.0):
  for keep in (1,1e-1,1e-2,3e-3,1e-3):
    w=[run(sc,keep) for _ in range(10)]
    print(f"s~{sc:4} cancel keep {keep:6}: mean s1^2 {np.mean([x[0] for x in w]):.1e}  4-sum rel err {max(x[1] for x in w):.1e}  direct fp32 {max(x[2] for x in w):.1e}")
