"""Five signer-disjoint folds; people who often talk to each other go in the same fold. -> cv/fold*.json"""
import json,os,random,collections
L=json.load(open('mocw/list.json',encoding='utf-8')); src=open('tools/split1000.py',encoding='utf-8').read(); import numpy as np; exec(src[src.index('def qc'):src.index('for x in L: x[')])
for x in L: x['qc']=qc(x); x['dur']=x['end']-x['start']
S=sorted({x['signer'] for x in L},key=int); n=collections.Counter(x['signer'] for x in L); P=collections.Counter()
for x in L:
    if len(set(x['unit_signers']))>1: P[tuple(sorted(set(x['unit_signers'])))]+=1
def cost(f): z=[0]*5; [z.__setitem__(f[s],z[f[s]]+n[s]) for s in S]; return sum(v for (a,b),v in P.items() if f[a]!=f[b])+.5*sum(abs(a-len(L)/5) for a in z)
r=random.Random(20261216); best=None
for t in range(60):
    o=S[:]; r.shuffle(o); f={s:i//5 for i,s in enumerate(o)}; c=cost(f)
    for _ in range(4000):
        a,b=r.sample(S,2)
        if f[a]==f[b]: continue
        f[a],f[b]=f[b],f[a]; d=cost(f)
        if d<=c: c=d
        else: f[a],f[b]=f[b],f[a]
    if best is None or c<best[0]: best=(c,dict(f))
f=best[1]; os.makedirs('cv',exist_ok=True); W=set()
for k in range(5):
    q=random.Random(k); E={s for s in S if f[s]==k}; te=[x for x in L if x['signer'] in E and x['dur']>=.3]; tr=[x for x in L if not set(x['unit_signers'])&E and x['qc']=='ok']; q.shuffle(te); q.shuffle(tr); c=collections.Counter(); t2=[]
    for x in te:
        c[x['word'],x['signer']]+=1
        if c[x['word'],x['signer']]<=3: t2.append(x)
    by=collections.defaultdict(lambda:collections.defaultdict(list)); [by[x['word']][x['signer']].append(x) for x in tr]; T=[]
    for d in by.values():
        o=[]
        while len(o)<20 and any(d.values()):
            for v in d.values():
                if v and len(o)<20: o.append(v.pop())
        T+=o
    assert not {s for x in T for s in x['unit_signers']}&E; assert not {x['unit'] for x in T}&{x['unit'] for x in t2}
    tw={x['word'] for x in T}; W|={x['word'] for x in t2}; print('fold',k,sorted(E,key=int),'train',len(T),'words',len(tw),'| test',len(t2),'words',len({x['word'] for x in t2}),'clips of untrained words',sum(x['word'] not in tw for x in t2))
    json.dump({'train':T,'test':t2,'eval_signers':sorted(E)},open(f'cv/fold{k}.json','w',encoding='utf-8'),ensure_ascii=False)
print('words tested overall',len(W),'cross-fold dialogue clips',sum(v for (a,b),v in P.items() if f[a]!=f[b]))
