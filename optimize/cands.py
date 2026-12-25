"""Merge candidates from sign similarity only (no test answers): neighbours of every corpus-only word, plus look-alike names."""
import sys,json,re,os,collections,numpy as np
D=sys.argv[1]; J=lambda p:json.load(open(p,encoding='utf-8')); bn=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip(); N=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True); mir=lambda e:N(N(e[:,0])+N(e[:,1]))
own={x['word']:x['videos'] for x in J('vocab1000.json')}; fam=collections.defaultdict(set); [fam[bn(n)].add(x['key']) for x in J('ccu_videos.json') for n in x['names']]; MX={x['key']:x for x in J('mocx/list.json')}; ALL=None; Wd=None
def g(f,n): z=np.load(f'{D}/{f}_{n}.npz'); e,k=z['e'],z['k']; ok=np.isfinite(e).all((1,2)); return e[ok],k[ok]
sg=collections.defaultdict(set); n=collections.Counter()
for x in MX.values():
    if x['end']-x['start']>=.3: sg[x['word']].add(x['signer']); n[x['word']]+=1
corp=[w for w in sg if len(sg[w])>1 and w not in fam]; ws=sorted(set(own)|set(fam))+sorted(corp,key=lambda w:-n[w]); id={w:i for i,w in enumerate(ws)}; Q=np.zeros((len(ws),len(ws)),np.float32); cnt=0
for f in '01234':
    s=J(f'cv/fold{f}.json'); T={x['key']:x for x in s['train']}; T.update(MX); c,ck=g(f,'ccu'); c=mir(c); ci={k:i for i,k in enumerate(ck)}; t,tk=g(f,'tr'); u,uk=g(f,'trx'); C=np.zeros((len(ws),768)); 
    for w in ws:
        for k in(own.get(w) or fam.get(w,())): 
            if k in ci: C[id[w]]+=2*c[ci[k]]
    for v,k in zip(N(np.concatenate([t,u])[:,0]),[*tk,*uk]):
        if T[k]['word'] in id: C[id[T[k]['word']]]+=v
    l=np.linalg.norm(C,axis=1,keepdims=True); C=C/np.maximum(l,1e-6); Q+=C@C.T/5
np.fill_diagonal(Q,-1); print(len(ws),len(corp))
for w in corp:
    o=np.argsort(-Q[id[w]])[:5]; s=[f'{ws[j]}{int(100*Q[id[w],j])}' for j in o if Q[id[w],j]>.45]; b=re.sub(r'\++$','',w); s+=['='+b] if b!=w and b in id else []
    if s: print(f"{w}{n[w]}:{' '.join(s)}",end=' ; ')
