"""Numerical check of the propositions; writes results/theory.json."""
import numpy as np, json
from leakage import *; import leakage as L; from baselines import *; from baselines import _normal; from otfs import *
A,U,wf,w,cd,ck=L.basis(5); out={}
lam=wf[:6]; mu=w[:6]
print('lam',lam); out['lam_delay']=lam.tolist(); out['lam_dopp']=mu.tolist()
# captured energy by index sets, uniform offsets
sets={'Q=1':[(0,0)],'Q=3':PAIRS[:3],'Q=6':PAIRS,'Q=9':[(i,j) for i in range(3) for j in range(3)]}
d=np.linspace(-.5,.5,81)
Dm=np.stack([delay_atom(20+x)[:,0] for x in d]); Km=np.stack([doppler_atom_t(x)[:,0] for x in d])
wt=np.ones(81);wt[[0,-1]]=.5;wt/=wt.sum()
for n,ps in sets.items():
    cap=sum(lam[i]*mu[j] for i,j in ps)
    Cd,Ck=cd(d),ck(d)
    e=np.empty((81,81)); Pj=[np.outer(A[i,:,20],U[j]).ravel() for i,j in ps]; Pj=np.array(Pj).T
    for a in range(81):
        T=(Dm[a][:,None,None]*Km.T[None]).reshape(-1,81)
        S=Pj@np.array([Cd[a,i]*Ck[:,j] for i,j in ps])
        e[a]=np.sum(np.abs(T-S)**2,0)
    out[n]=dict(theory_mean=10*np.log10(1-cap),num_mean=10*np.log10(wt@e@wt),sup=10*np.log10(e.max())); print(n,out[n])
# best shift-tied single kernel vs offset
out['single']=dict(d=d.tolist(),Q1=(10*np.log10(np.maximum(1-np.outer(np.abs(Dm@A[0,:,20])**2,np.abs(Km@U[0])**2).diagonal(),1e-9))).tolist())
# Prop CRB: trace of response bound = 2P s2 irrespective of geometry
rng=np.random.default_rng(0)
for P,sep in ((2,1.),(2,.3),(2,.1),(6,None)):
    l=np.array([10.2,10.2+sep]) if sep else rng.uniform(0,39,P); k=np.array([1.3,1.3]) if sep else rng.uniform(-10,10,P)
    g=(rng.normal(size=P)+1j*rng.normal(size=P))/np.sqrt(2)
    D,D1,B,B1=da(l),da(l,1),db(k),db(k,1)
    J=np.concatenate([np.stack([np.outer(X[:,p],Y[:,p]).ravel()*c[p] for p in range(P)],1) for X,Y,c in ((D,B,np.ones(P)),(D,B,1j*np.ones(P)),(D1,B,g),(D,B1,g))],1)
    Jr=np.vstack([J.real,J.imag]); s2=1e-3
    F=Jr.T@Jr*2/s2; tr=np.trace(Jr@np.linalg.solve(F,Jr.T)); print('P',P,'sep',sep,'trace/(2P s2)=',tr/(2*P*s2),'cond',np.linalg.cond(F))
e=[]
for i in range(60):
    ch=draw_generic(rng); yp=to_slow(make_frame(rng,ch,False)[0])
    g=ch[0]*np.exp(2j*np.pi*ch[2]*(LP+ch[1])/MN)*np.exp(1j*np.pi*ch[2]*(N-1)/N)
    e.append(np.sum(abs(resp(g,ch[1],ch[2])-yp)**2)/np.sum(abs(yp)**2))
out['chain_db']=10*np.log10(np.mean(e)); out['chain_max_db']=10*np.log10(np.max(e)); print(out['chain_db'],out['chain_max_db'])
json.dump(out,open('results/theory.json','w'))
