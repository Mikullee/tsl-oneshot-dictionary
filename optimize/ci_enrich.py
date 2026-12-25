"""Is the gain from extra examples real? Signer/word bootstrap, gain by number of examples, and extra scoring ideas. usage: embdir folds"""
import sys,json,collections,numpy as np
D,FO=sys.argv[1],sys.argv[2]; J=lambda p:json.load(open(p,encoding='utf-8')); VOC=J('vocab1000.json'); WI={x['word']:i for i,x in enumerate(VOC)}; N=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
def g(f,n): z=np.load(f'{D}/{f}_{n}.npz'); e,k=z['e'],z['k']; ok=np.isfinite(e).all((1,2)); return e[ok],k[ok]
def cmax(S,l,n=1000): o=np.full((n,len(S)),-9.,np.float32); np.maximum.at(o,l,S.T); return o.T
R=collections.defaultdict(list); M=collections.defaultdict(list); mir=lambda e:N(N(e[:,0])+N(e[:,1])); bq,bk=g('base','q'); bi={k:i for i,k in enumerate(bk)}; bq=mir(bq); bc,_=g('base','ccu'); bc=mir(bc)
for f in FO:
    s=J(f'cv/fold{f}.json'); T={x['key']:x for x in s['test']+s['train']}; q,qk=g(f,'q'); q0=N(q[:,0]); q=mir(q); c,ck=g(f,'ccu'); c0=N(c[:,0]); c=mir(c); t,tk=g(f,'tr'); t=N(t[:,0]); ci={k:i for i,k in enumerate(ck)}; di=[ci[v] for x in VOC for v in x['videos']]; dl=np.array([i for i,x in enumerate(VOC) for _ in x['videos']])
    y=np.array([WI[T[k]['word']] for k in qk]); tl=np.array([WI[T[k]['word']] for k in tk]); ts=np.array([T[k]['signer'] for k in tk]); r=lambda S:(S>=S[np.arange(len(y)),y][:,None]).sum(1); cnt=np.bincount(tl,minlength=1000)
    pm=np.zeros((1000,768)); np.add.at(pm,tl,t); d=c[di]; A={'now':cmax(q0@c0[di].T,dl)}; A['cen2']=C=cmax(q@N(2*d+pm[dl]).T,dl)
    # each person counts once
    ps=np.zeros((1000,768)); u=collections.defaultdict(list); [u[a,b].append(i) for i,(a,b) in enumerate(zip(tl,ts))]; [ps.__setitem__(a,ps[a]+N(t[i].mean(0))) for (a,b),i in u.items()]; A['person-centre']=cmax(q@N(1*d+ps[dl]).T,dl)
    kn=cmax(q@t.T,tl); kn=np.where(kn<-1,-9,kn); A['cen2+knn']=np.where(kn>-1,.6*C+.4*kn,C)
    bs=cmax(bq[[bi[k] for k in qk]]@bc[di].T,dl); A['cen2+base.2']=C+.2*bs
    m=np.sort(C,0)[-15:].mean(0); A['cen2-hub.3']=C-.3*m
    P=np.exp(C/.05); P/=P.sum(1,keepdims=True); A['cen2+prior']=C+.01*np.log(cnt+1)
    for b in(.02,.04): A[f'cen2+bonus{b}']=C+b*(cnt==0)
    for n,z in A.items(): R[n].append(r(z))
    M['y'].append(y); M['c'].append(cnt[y]); M['s'].append(np.array([T[k]['signer'] for k in qk]))
M={k:np.concatenate(v) for k,v in M.items()}; R={k:np.concatenate(v) for k,v in R.items()}; se=M['c']>0; rg=np.random.default_rng(0)
for n,r in R.items(): f=lambda k:'/'.join(f'{100*(r[k]<=j).mean():.1f}' for j in(1,5,10)); print(f'{n:16s} all {f(se|True)} trained {f(se)} untrained {f(~se)}')
a,b=R['now'],R['cen2']
for j in(1,5,10):
    x=(b<=j)*1.-(a<=j)
    for nm in('s','y'): u,i=np.unique(M[nm],return_inverse=True); n=np.bincount(i); d=np.bincount(i,x); k=rg.integers(0,len(u),(3000,len(u))); print(f'top{j} change {100*x.mean():+.1f} CI by',{'s':'person','y':'word'}[nm],np.round(np.percentile(100*d[k].sum(1)/n[k].sum(1),[2.5,97.5]),1),'improved',int((d>0).sum()),'worse',int((d<0).sum()))
for lo,hi in((0,0),(1,2),(3,5),(6,10),(11,99)): k=(M['c']>=lo)&(M['c']<=hi); print(f'examples {lo}-{hi}: n={k.sum()} top1 {100*(a[k]<=1).mean():.1f}->{100*(b[k]<=1).mean():.1f} top10 {100*(a[k]<=10).mean():.1f}->{100*(b[k]<=10).mean():.1f}')
