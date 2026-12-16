"""Validation only: are clips of untrained words pulled towards trained words? usage: k state.pt"""
import sys,json,os,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'tools'); from ftlib import *
torch.cuda.set_per_process_memory_fraction(5/(torch.cuda.get_device_properties(0).total_memory/2**30))
k,st=int(sys.argv[1]),sys.argv[2]; sp=json.load(open('split.json',encoding='utf-8')); tw={x['word'] for x in sp['train']}; V=sp['val']; pool=ThreadPoolExecutor(8)
def get(it):
    g=geom(it[1]) if os.path.exists(it[1]) else None
    return frames(it[0],g,it[2]) if g else None
def enc(E,its):
    o=[]
    for a in range(0,len(its),64):
        for x in pool.map(get,its[a:a+64]): o.append(E.clip(x).cpu().numpy() if x is not None else np.full(768,np.nan,np.float32))
    return np.stack(o)
n2=lambda e:e/np.linalg.norm(e,axis=1,keepdims=True); dw=np.array([i for _,i in DK]); t=np.array([WI[x['word']] for x in V]); T=np.array([x['word'] in tw for x in VOC]); seen=T[t]
print('dictionary words trained',T.sum(),'untrained',(~T).sum())
def rk(w,m=None):
    g=w[np.arange(len(t)),t]; return ((w>=g[:,None])&(m if m is not None else True)).sum(1)
def go(E,n):
    s=n2(enc(E,[item_moc(x['key']) for x in V]))@n2(enc(E,[item_dict(v) for v,_ in DK])).T; w=np.full((len(V),len(VOC)),-9.); np.maximum.at(w.T,dw,s.T); r=rk(w); p=w.argmax(1)
    for nm,q in(('trained',seen),('untrained',~seen)):
        e=q&(r>1); print(f'{n} {nm}: n {q.sum()} top1-wrong {e.sum()}; wrong answer is a trained word {100*T[p[e]].mean():.1f}%; share of trained words among top-10 wrong candidates {100*np.mean([T[[c for c in np.argsort(-w[i])[:10] if c!=t[i]]].mean() for i in np.where(q)[0]]):.1f}%')
    for lam in(0,.01,.02,.03,.05,.08): r=rk(w-lam*T); f=lambda q:'/'.join(f'{100*(r[q]<=j).mean():.1f}' for j in(1,5,10)); print(f'  {n} penalty {lam}: trained {f(seen)} untrained {f(~seen)} all {f(seen|True)}')
E=Enc(k); go(E,'original'); E.load(torch.load(st,weights_only=True)); go(E,'tuned')
