"""Same held-out clips, several checkpoints of one fold. usage: embdir fold tag...   Rows: 1000 words / all 3,632 words; one-shot and with extra examples."""
import sys,json,re,os,collections,numpy as np
D,F=sys.argv[1:3]; J=lambda p:json.load(open(p,encoding='utf-8')); bn=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip(); N=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True); mir=lambda e:N(N(e[:,0])+N(e[:,1]))
V1=J('vocab1000.json'); own={x['word']:x['videos'] for x in V1}; fam=collections.defaultdict(set); [fam[bn(n)].add(x['key']) for x in J('ccu_videos.json') for n in x['names']]; s=J(f'cv/fold{F}.json'); T={x['key']:x for x in s['test']+s['train']}; T.update({x['key']:x for x in J('mocx/list.json')})
def g(f,n): z=np.load(f'{D}/{f}_{n}.npz'); e,k=z['e'],z['k']; ok=np.isfinite(e).all((1,2)); return e[ok],k[ok]
def cmax(S,l,n): o=np.full((n,len(S)),-9.,np.float32); np.maximum.at(o,l,S.T); return o.T
P=lambda r:'/'.join(f'{100*(r<=j).mean():.1f}' for j in(1,5,10)); tw={x['word'] for x in s['train']}
for tag in sys.argv[3:]:
    c,ck=g(tag,'ccu'); c=mir(c); ci={k:i for i,k in enumerate(ck)}; q,qk=g(tag,'q'); q=mir(q); x,xk=g(tag,'qx'); x=mir(x); t,tk=g(tag,'tr'); u,uk=g(tag,'trx'); e=N(np.concatenate([t,u])[:,0]); ew=[T[k]['word'] for k in [*tk,*uk]]; sg=collections.defaultdict(set); [sg[w].add(T[k]['signer']) for w,k in zip(ew,[*tk,*uk])]; out=[tag]
    for nm,ws in(('1000',sorted(own)),('3.6k',sorted(set(own)|set(fam)|{w for w in sg if len(sg[w])>1 and w not in fam}))):
        id={w:i for i,w in enumerate(ws)}; pv=[(ci[k],id[w]) for w in ws for k in(own.get(w) or fam.get(w,())) if k in ci]; vi,vl=np.array(pv).T; m=[i for i,w in enumerate(ew) if w in id]; el=np.array([id[ew[i]] for i in m]); cen=np.zeros((len(ws),768)); np.add.at(cen,el,e[m]); n=np.bincount(el,minlength=len(ws)); has=np.array(sorted(set(el)-set(vl)),int); lab=np.concatenate([vl,has])
        for how,PR,b in(('1shot',np.concatenate([c[vi],N(cen[has])]) if len(has) else c[vi],0),('+ex',N(np.concatenate([2*c[vi]+cen[vl],cen[has]])),.04)):
            for qn,Q,K in(('old',q,qk),('new',x,xk)):
                k=np.array([T[z]['word'] in id and (qn=='old' or T[z]['word'] not in own) for z in K]); 
                if not k.any(): continue
                S=cmax(Q[k]@PR.T,lab,len(ws))+b*(n==0); y=np.array([id[T[z]['word']] for z in K[k]]); r=(S>=S[np.arange(len(y)),y][:,None]).sum(1); un=np.array([T[z]['word'] not in tw for z in K[k]]); out.append(f'{nm} {how} {qn} {P(r)}'+(f' (untrained {P(r[un])})' if nm=='1000' else ''))
    print('\n   '.join(out),flush=True)
