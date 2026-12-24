"""Compare scoring rules on stored embeddings. usage: embdir folds(e.g. 01234)
Every number is pooled over held-out people; formal-test signers are absent from the queries."""
import sys,json,re,os,collections,numpy as np
D,FO=sys.argv[1],sys.argv[2]; J=lambda p:json.load(open(p,encoding='utf-8')); VOC=J('vocab1000.json'); W=[x['word'] for x in VOC]; WI={w:i for i,w in enumerate(W)}
N=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True); load=lambda f,n:(lambda z:(z['e'],z['k']))(np.load(f'{D}/{f}_{n}.npz'))
def cmax(S,lab,n):
    o=np.full((n,len(S)),-9.,np.float32); np.maximum.at(o,lab,S.T); return o.T
R=collections.defaultdict(list); M=collections.defaultdict(list)
def rank(s,y): g=s[np.arange(len(y)),y]; return (s>=g[:,None]).sum(1)
for f in FO:
    s=J(f'cv/fold{f}.json'); T={x['key']:x for x in s['test']+s['train']}; tw={x['word'] for x in s['train']}
    q,qk=load(f,'q'); c,ck=load(f,'ccu'); t,tk=load(f,'tr'); ci={k:i for i,k in enumerate(ck)}; di=[ci[v] for x in VOC for v in x['videos']]; dl=np.array([i for i,x in enumerate(VOC) for _ in x['videos']])
    ok=np.isfinite(q).all((1,2)); q,qk=q[ok],qk[ok]; y=np.array([WI[T[k]['word']] for k in qk]); ok=np.isfinite(t).all((1,2)); t,tk=N(t[ok,0]),tk[ok]; tl=np.array([WI[T[k]['word']] for k in tk])
    q0,qf=N(q[:,0]),N(q[:,1]); d0,df=N(c[di,0]),N(c[di,1]); A={}
    A['現行']=s0=cmax(q0@d0.T,dl,1000)
    A['鏡像平均']=sm=cmax((N(q0+qf))@N(d0+df).T,dl,1000)
    A['鏡像取大']=cmax(np.maximum(q0@d0.T,q0@df.T),dl,1000)
    qm=N(q0+qf); st=qm@t.T   # training clips as extra examples
    pm=np.zeros((1000,768)); np.add.at(pm,tl,t); cnt=np.bincount(tl,minlength=1000)
    for b in (1.,2.,4.):     # word centre: dictionary video counts as b clips
        dv=N(d0+df); dp=N(b*dv+pm[dl]); A[f'詞中心 b={b:g}']=cmax(qm@dp.T,dl,1000)
    k1=cmax(st,tl,1000)
    for a in (.0,.05,.1): A[f'最近範例 -{a:g}']=np.maximum(sm,k1-a)
    dp=N(2*N(d0+df)+pm[dl]); sp=cmax(qm@dp.T,dl,1000)
    A['中心+現行']=.5*sp+.5*sm
    for n,z in A.items(): R[n].append(rank(z,y))
    M['seen'].append(np.array([W[i] in tw for i in y])); M['w'].append(y); M['s'].append(np.array([int(T[k]['signer']) for k in qk]))
M={k:np.concatenate(v) for k,v in M.items()}; sn=M['seen']; print('clips',len(sn),'signers',len(set(M['s'])),'words',len(set(M['w'])),'untrained clips',(~sn).sum())
P=lambda r:'/'.join(f'{100*(r<=j).mean():.1f}' for j in(1,5,10)); print(f"{'':16s} 全部 | 訓練過 | 沒訓練過 | 每詞平均 Top1/10")
for n,v in R.items():
    r=np.concatenate(v); pw=[[(r[M['w']==w]<=j).mean() for j in(1,10)] for w in set(M['w'])]; a=100*np.mean(pw,0); print(f'{n:14s} {P(r)} | {P(r[sn])} | {P(r[~sn])} | {a[0]:.1f}/{a[1]:.1f}')
