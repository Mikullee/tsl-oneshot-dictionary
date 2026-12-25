"""Rescore the grown dictionary with merged entries. usage: embdir folds"""
import sys,json,re,os,collections,numpy as np
D,FO=sys.argv[1:3]; H=os.path.dirname(os.path.abspath(__file__)); J=lambda p:json.load(open(p,encoding='utf-8')); bn=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip(); N=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True); mir=lambda e:N(N(e[:,0])+N(e[:,1]))
G={'A':[],'B':[]}; c=None
for l in open(H+'/merge_groups.txt',encoding='utf-8'):
    l=l.strip()
    if not l or l[0]=='#': continue
    if l in('[A]','[B]'): c=l[1]; continue
    G[c].append([w.replace('LINE_(','LINE (') for w in l.split()])
def uf(gs):
    p={}
    def f(x):
        p.setdefault(x,x)
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    for g in gs: [p.__setitem__(f(w),f(g[0])) for w in g[1:]]
    return f
pl=lambda w: re.sub(r'\++$','',w); odd=lambda w: '+' in pl(w) or bool(re.search(r'[()（）「 ]',w))
own={x['word']:x['videos'] for x in J('vocab1000.json')}; fam=collections.defaultdict(set); [fam[bn(n)].add(x['key']) for x in J('ccu_videos.json') for n in x['names']]; MX={x['key']:x for x in J('mocx/list.json')}; allw=set(own)|set(fam)|{x['word'] for x in MX.values()}
known=[w for g in G['A']+G['B'] for w in g]; print('names not found:',[w for w in known if w not in allw]); ccu=[g for g in J('ccu_groups.json')]
plus=[[w,pl(w)] for w in allw if pl(w)!=w and pl(w) in allw]; M={'不合併':lambda w:w,'A 同義':uf(plus+G['A']),'A+B 同義與同動作':uf(plus+G['A']+G['B'])}
def g(f,n): z=np.load(f'{D}/{f}_{n}.npz'); e,k=z['e'],z['k']; ok=np.isfinite(e).all((1,2)); return e[ok],k[ok]
R=collections.defaultdict(list); sz=collections.defaultdict(list); sgn=collections.defaultdict(list)
for f in FO:
    s=J(f'cv/fold{f}.json'); T={x['key']:x for x in s['test']+s['train']}; T.update(MX); c,ck=g(f,'ccu'); c=mir(c); ci={k:i for i,k in enumerate(ck)}; t,tk=g(f,'tr'); u,uk=g(f,'trx'); e=N(np.concatenate([t,u])[:,0]); K=[*tk,*uk]; ew=[T[k]['word'] for k in K]; sg=collections.defaultdict(set); [sg[w].add(T[k]['signer']) for w,k in zip(ew,K)]; q,qk=g(f,'q'); q=mir(q); x,xk=g(f,'qx'); x=mir(x)
    corp={w for w in sg if len(sg[w])>1 and w not in fam and not odd(w)}
    for vn,V in(('1,000',set(own)),('+語料詞',set(own)|corp),('+中正',set(own)|set(fam)),('全部',set(own)|set(fam)|corp)):
        ws=sorted(V); id={w:i for i,w in enumerate(ws)}; pv=[(ci[k],id[w]) for w in ws for k in(own.get(w) or fam.get(w,())) if k in ci]; vi,vl=np.array(pv).T; m=[i for i,w in enumerate(ew) if w in id]; el=np.array([id[ew[i]] for i in m]); cen=np.zeros((len(ws),768)); np.add.at(cen,el,e[m]); n=np.bincount(el,minlength=len(ws)); has=np.array(sorted(set(el)-set(vl)),int); lab=np.concatenate([vl,has]); P=N(np.concatenate([2*c[vi]+cen[vl],cen[has]])); bo=.04*(n[lab]==0)
        for mn,mf in M.items():
            gs=sorted({mf(w) for w in ws}); gi={w:i for i,w in enumerate(gs)}; gl=np.array([gi[mf(ws[i])] for i in lab]); sz[vn,mn].append(len(gs))
            for qn,Q,QK in(('原考題',q,qk),('新詞考題',x,xk)):
                k=np.array([(mf(T[z]['word']) in gi or T[z]['word'] in id) and (qn=='原考題' or(T[z]['word'] not in own and T[z]['word'] in V)) for z in QK])
                if not k.any(): continue
                S=np.full((len(gs),k.sum()),-9.,np.float32); np.maximum.at(S,gl,(Q[k]@P.T+bo).T); y=np.array([gi[mf(T[z]['word'])] for z in QK[k]]); R[qn,vn,mn].append((S>=S[y,np.arange(len(y))]).sum(0))
for (qn,vn,mn),v in sorted(R.items()): r=np.concatenate(v); print(f'{qn} | {vn:6s} | {mn:14s} | 詞條 {int(np.mean(sz[vn,mn]))} | n={len(r)} | '+' / '.join(f'{100*(r<=j).mean():.1f}' for j in(1,5,10)))
