"""Small checks quoted in the text: PAPR with and without the pilot; basis residual inside the window."""
import numpy as np, json; from otfs import *; import leakage as L; from leakage import *
rng=np.random.default_rng(1); o={"with":[],"without":[],"alldata":[]}; pk=[]
for i in range(200):
    d,*_=qam(rng,(M,N)); x=np.zeros((M,N),complex); x[DATA_ROWS]=d[DATA_ROWS]; xp=x.copy(); xp[LP,KP]=np.sqrt(EP)
    for k,z in (("with",xp),("without",x),("alldata",d)):
        p=np.abs(modulate(z))**2; o[k].append(p.max()/p.mean())
R={k:[float(10*np.log10(np.mean(v))),float(10*np.log10(np.quantile(v,.99)))] for k,v in o.items()}
R["pilot_sample_over_Es_db"]=float(10*np.log10(EP/N))
A,U,_,_,cd,ck=L.basis(3); d=np.linspace(-.5,.5,41); w=np.ones(41); w[[0,-1]]=.5; w/=w.sum(); res={}
for m in range(41):
    e=0
    for ia,a in enumerate(d):
        T=delay_atom(m+a)[:,0]; c=cd(a)[0]; K=ck(d)
        for j,b in enumerate(d):
            S=sum(c[i]*K[j,q]*np.outer(A[i,:,m],U[q]) for i,q in L.PAIRS); e+=w[ia]*w[j]*np.sum(np.abs(np.outer(T,doppler_atom_t(b)[:,0])-S)**2)
    res[m]=10*np.log10(e)
R["resid_cells_db"]=[min(res.values()),max(res.values())]
json.dump(R,open("results/extra.json","w")); print(R)
