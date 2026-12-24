"""Accuracy when the dictionary grows. usage: embdir folds
V1000 -> all CCU words -> plus corpus-only words (examples come only from training people). Synonym pairs listed by CCU count as correct in the 'syn' line."""
import sys,json,re,os,collections,numpy as np
D,FO=sys.argv[1],sys.argv[2]; J=lambda p:json.load(open(p,encoding='utf-8')); bn=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip()
V1=J('vocab1000.json'); W1={x['word'] for x in V1}; fam=collections.defaultdict(set); [fam[bn(n)].add(x['key']) for x in J('ccu_videos.json') for n in x['names']]; own={x['word']:set(x['videos']) for x in V1}
syn=collections.defaultdict(set); [syn[w].update(s) for s in J('ccu_groups.json') for w in s]; X={x['key']:x for x in J('mocx/list.json')}
N=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True); load=lambda f,n:(lambda z:(z['e'],z['k']))(np.load(f'{D}/{f}_{n}.npz')); R=collections.defaultdict(list)
def cmax(S,lab,n): o=np.full((n,len(S)),-9.,np.float32); np.maximum.at(o,lab,S.T); return o.T
for f in FO:
    s=J(f'cv/fold{f}.json'); T={x['key']:x for x in s['test']+s['train']}; T.update(X); g=lambda n:(lambda e,k:(lambda ok:(e[ok],k[ok]))(np.isfinite(e).all((1,2))))(*load(f,n))
    q,qk=g('q'); x,xk=g('qx'); c,ck=g('ccu'); t,tk=g('tr'); u,uk=g('trx'); mir=lambda e:N(N(e[:,0])+N(e[:,1])); q,x,c=mir(q),mir(x),mir(c); t,u=N(t[:,0]),N(u[:,0])
    tw=[T[k]['word'] for k in tk]; uw=[T[k]['word'] for k in uk]; cu=collections.defaultdict(set); [cu[w].add(T[k]['signer']) for w,k in zip(uw,uk)]
    corp={w for w in cu if len(cu[w])>=2 and w not in fam}; ci={k:i for i,k in enumerate(ck)}
    for name,ws in {'1000':sorted(W1),'中正全部':sorted(W1|set(fam)),'1000+語料詞':sorted(W1|corp),'全部':sorted(W1|set(fam)|corp)}.items():
        id={w:i for i,w in enumerate(ws)}; pv=[(ci[k],id[w]) for w in ws for k in (own.get(w) or fam.get(w,())) if k in ci]; vi=np.array([a for a,_ in pv]); vl=np.array([b for _,b in pv])
        ex=[(i,id[w],t) for i,w in enumerate(tw) if w in id]; ey=[(i,id[w],u) for i,w in enumerate(uw) if w in id]; ev=np.concatenate([t[[a for a,_,_ in ex]]]+([u[[a for a,_,_ in ey]]] if ey else [])); el=np.array([b for _,b,_ in ex+ey])
        cen=np.zeros((len(ws),768)); np.add.at(cen,el,ev); has=np.array(sorted(set(el)-set(vl)),int); P0=c[vi]; P1=np.concatenate([N(2*c[vi]+cen[vl]),N(cen[has])]) ; L1=np.concatenate([vl,has]); P0=np.concatenate([P0,N(cen[has])])
        for m,P in (('一支示範',P0),('加範例',P1)):
            for tag,Q,K in (('原1000詞考題',q,qk),('新詞考題',x,xk)):
                k=np.array([T[z]['word'] in id for z in K]); 
                if tag=='新詞考題': k&=np.array([T[z]['word'] not in W1 for z in K])
                if not k.any(): continue
                S=cmax(Q[k]@P.T,L1,len(ws)); y=np.array([id[T[z]['word']] for z in K[k]]); r=(S>=S[np.arange(len(y)),y][:,None]).sum(1); r2=r.copy()
                for i,w in enumerate(ws[j] for j in y):
                    a=[id[z] for z in syn[w] if z in id]
                    if a: v=max(S[i,a].max(),S[i,y[i]]); r2[i]=(S[i]>=v).sum()
                R[tag,m,name].append((r,r2,len(ws),len({T[z]['word'] for z in K[k]})))
P=lambda r:'/'.join(f'{100*(r<=j).mean():.1f}' for j in(1,5,10))
for (a,m,n),v in sorted(R.items()): r=np.concatenate([z[0] for z in v]); print(f'{a} {m} 字典={n}({v[0][2]}詞) n={len(r)} 詞~{v[0][3]}: {P(r)}  同義詞算對 {P(np.concatenate([z[1] for z in v]))}')
