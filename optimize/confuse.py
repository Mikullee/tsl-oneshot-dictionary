import sys,json,re,collections,numpy as np
D=sys.argv[1]; J=lambda p:json.load(open(p,encoding='utf-8')); bn=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip(); N=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True); mir=lambda e:N(N(e[:,0])+N(e[:,1]))
V1=J('vocab1000.json'); own={x['word']:x['videos'] for x in V1}; fam=collections.defaultdict(set); [fam[bn(n)].add(x['key']) for x in J('ccu_videos.json') for n in x['names']]; MX={x['key']:x for x in J('mocx/list.json')}; C=collections.Counter(); A=collections.Counter(); tot=0; ne=[]; sz=[]
def g(f,n): z=np.load(f'{D}/{f}_{n}.npz'); e,k=z['e'],z['k']; ok=np.isfinite(e).all((1,2)); return e[ok],k[ok]
for f in '01234':
    s=J(f'cv/fold{f}.json'); T={x['key']:x for x in s['test']+s['train']}; T.update(MX); c,ck=g(f,'ccu'); c=mir(c); ci={k:i for i,k in enumerate(ck)}; q,qk=g(f,'q'); q=mir(q); t,tk=g(f,'tr'); u,uk=g(f,'trx'); e=N(np.concatenate([t,u])[:,0]); K=[*tk,*uk]; ew=[T[k]['word'] for k in K]; sg=collections.defaultdict(set); [sg[w].add(T[k]['signer']) for w,k in zip(ew,K)]
    corp={w for w in sg if len(sg[w])>1 and w not in fam}; ws=sorted(set(own)|set(fam)|corp); id={w:i for i,w in enumerate(ws)}; pv=[(ci[k],id[w]) for w in ws for k in(own.get(w) or fam.get(w,())) if k in ci]; vi,vl=np.array(pv).T; m=[i for i,w in enumerate(ew) if w in id]; el=np.array([id[ew[i]] for i in m]); cen=np.zeros((len(ws),768)); np.add.at(cen,el,e[m]); has=np.array(sorted(set(el)-set(vl)),int); lab=np.concatenate([vl,has]); P=N(np.concatenate([2*c[vi]+cen[vl],cen[has]])); S=np.full((len(ws),len(q)),-9.,np.float32); np.maximum.at(S,lab,(q@P.T).T); p=S.argmax(0)
    n1=collections.Counter(w for w in ew if w in own); ne.append(len(n1)); sz.append((len(corp),np.median(list(n1.values())),sum(w in fam and w not in own for w in set(ew))))
    old=np.array([id[w] for w in own]); p0=old[S[old].argmax(0)]
    for k,a,b in zip(qk,p,p0):
        w=T[k]['word']; tot+=1
        if ws[b]==w and ws[a]!=w: C[w,ws[a]]+=1; A['語料詞' if ws[a] in corp else '中正其他']+=1
print('words among 1000 with extra examples per fold',ne,'| corpus-only, median clips, other CCU words with examples',sz); print('clips',tot,'right before, wrong now',sum(A.values()),dict(A)); print(' '.join(f'{a}→{b}{n}' for (a,b),n in C.most_common(70)))
