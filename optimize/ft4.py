"""Fine-tuning, second generation. Run from ~/oneshot-tsl (read only). usage: name fold outdir key=value...  (crops.py must have run once)
vs ft3: whole CCU dictionary as targets/negatives, all clips of the training people, word-balanced sampling, synonyms ignored instead of repelled,
optional deeper training with layer-wise lr decay, EMA weights, optional new backgrounds / shirt colours (bg, cl = share of clips). No evaluation here: embed_multi.py does it.
The frozen part runs as a compiled half-precision copy and the trainable part is compiled too, so every batch must hold exactly mb clips."""
import sys,os,json,time,math,re,random,copy,collections,threading,queue,numpy as np
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; import torch,cv2
from concurrent.futures import ThreadPoolExecutor
sys.path[:0]=['tools',os.path.dirname(os.path.abspath(__file__))]; from ftlib import *; import fastattn; fastattn.patch(); from crops import Crops,SZ,MG; from scene import Scene,is_green
name,fold,O=sys.argv[1:4]; A=dict(k=8,lr=1.5e-4,ld=1.,steps=1200,T=.1,xw=.5,bal=.5,cap=60,full=1,neg=32,gb=3.3,seed=0,ema=.99,B=24,mb=4,bg=0.,cl=0.,view=''); [A.__setitem__(a,type(A[a])(b)) for a,b in(z.split('=') for z in sys.argv[4:])]; print(A,flush=True)
k,T,B,MB=A['k'],A['T'],A['B'],A['mb']; torch.cuda.set_per_process_memory_fraction(A['gb']/(torch.cuda.get_device_properties(0).total_memory/2**30)); torch.manual_seed(A['seed']); R=random.Random(A['seed']); N=lambda x:torch.nn.functional.normalize(x.float(),dim=-1)
J=lambda p:json.load(open(p,encoding='utf-8')); bn=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip(); sp=J(f'cv/fold{fold}.json'); ev=set(sp['eval_signers'])
# dictionary: every CCU video with the words it shows
V1={v:x['word'] for x in VOC for v in x['videos']}; DV=[]; 
for x in J('ccu_videos.json'):
    if os.path.exists(f"dw/ccu/{x['key']}.npz") and (A['full'] or x['key'] in V1): DV.append((x['key'],{bn(n) for n in x['names']}|({V1[x['key']]} if x['key'] in V1 else set())))
w2d=collections.defaultdict(list); [w2d[w].append(j) for j,(_,s) in enumerate(DV) for w in s]; syn=collections.defaultdict(set); [syn[w].update(s) for s in J('ccu_groups.json') for w in s]
same={w:set(d) for w,d in w2d.items()}; near={w:{j for z in syn[w] for j in w2d.get(z,())}|{j for i in d for z in DV[i][1] for j in w2d[z]} for w,d in list(w2d.items())}
# clips of training people only
def keep(L,sub): return [dict(x,sub=sub) for x in L if not set(x['unit_signers'])&ev and x['end']-x['start']>=.2+.1*(sub=='mocx') and os.path.exists(f"dw/{sub}/{x['key']}.npz")]
q=J('mocw/list.json'); R.shuffle(q); c=collections.Counter(); L=[]
for x in keep(q,'mocw')+keep(J('mocx/list.json'),'mocx'):
    c[x['word']]+=1
    if c[x['word']]<=A['cap']: L.append(x)
assert not {s for x in L for s in x['unit_signers']}&ev; CR={n:Crops(f'{O}/prep',n+(A['view'] and '_'+A['view'])) for n in('ccu','mocw','mocx')}; get=lambda n,k: CR[n][k] if k in CR[n] else None
def aug(p,seed):
    r=random.Random(seed); o,a,b=p; a=max(0,a+r.randint(-2,2)); b=max(b+r.randint(-2,2),a+3); fr=o[a:b] or o; n=len(fr); m=max(3,round(n*r.uniform(.75,1.35))); ix=np.linspace(0,n-1,m).round().astype(int)
    s=224/SZ*MG/r.uniform(.88,1.15); M=cv2.getRotationMatrix2D((SZ/2,SZ/2),r.uniform(-6,6),s); M[:,2]+=112-SZ/2+np.array([r.uniform(-.06,.06),r.uniform(-.06,.06)])*224; ga,be,fl=r.uniform(.75,1.25),r.uniform(-18,18),r.random()<.3; d={}; f=cv2.imdecode(fr[ix[0]],1) if A['bg'] or A['cl'] else None; sc=Scene(r,is_green(f),f,A['bg'],A['cl']) if f is not None else lambda f:f
    for i in set(ix.tolist()): f=cv2.warpAffine(sc(cv2.imdecode(fr[i],1)),M.astype(np.float32),(224,224),borderValue=(114,)*3); f=cv2.convertScaleAbs(np.maximum(f.astype(np.float32)*ga+be,0))[:,:,::-1]; d[i]=f[:,::-1] if fl else f
    return to32(np.stack([d[i] for i in ix]),r)
t0=time.time(); PD=[get('ccu',v) for v,_ in DV]; PC=[get(x['sub'],x['key']) for x in L]; assert all(PD)
main=[i for i,x in enumerate(L) if PC[i] and x['word'] in w2d]; n=collections.Counter(L[i]['word'] for i in main); wt=np.array([n[L[i]['word']]**-A['bal'] for i in main]); wt/=wt.sum(); bx=collections.defaultdict(lambda:collections.defaultdict(list))
for i,x in enumerate(L):
    if PC[i] and x['word'] not in w2d: bx[x['word']][x['signer']].append(i)
bx={w:d for w,d in bx.items() if len(d)>1}; xw=sorted(bx); print(f'dict {len(DV)} clips {len(main)} words {len(n)} pair-words {len(xw)} prepared {time.time()-t0:.0f}s',flush=True)
e=np.load(f'{O}/emb/{fold}_ccu.npz'); em={a:v[0]/np.linalg.norm(v[0]) for a,v in zip(e['k'],e['e'])}; Z=np.stack([em[v] for v,_ in DV]); NN=np.argsort(-Z@Z.T,1)[:,1:31]
E=Enc(k); nf=16-k; FM=copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed,*E.m.blocks[:nf]])).half(); CT=E.m.cls_token.detach().half(); E.m.blocks[:nf].cpu(); RS=None
def front_(x):
    y,r=FM[0](x.half()); y=torch.cat((CT.expand(len(y),-1,-1),y),1)
    for b in FM[1:]: y,r=b(y,r)
    return y,r
def tail_(x):
    r=RS; x=x.float()
    for b in E.m.blocks[nf:]: x,r=b(x,r)
    return E.m.norm3(x)[:,0]
with torch.no_grad(): RS=tuple(int(v) for v in front_(torch.zeros(1,3,32,224,224).cuda())[1])
front,tail=torch.compile(lambda x:front_(x)[0]),torch.compile(tail_)
P=[{'params':list(m.parameters()),'lr':A['lr']*A['ld']**(len(E.mods)-1-i)} for i,m in enumerate(E.mods)]; PP=E.params(); opt=torch.optim.AdamW(P,A['lr'],weight_decay=.05); S=A['steps']; sc=torch.amp.GradScaler('cuda',init_scale=1024); Q=queue.Queue(6); pool2=ThreadPoolExecutor(8); em=[p.detach().clone() for p in PP]
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/max(1,.1*S))*.5*(1+math.cos(math.pi*min(1,s/S)))); rn=np.random.default_rng(A['seed'])
def prod():
    for s in range(S):
        b=[main[i] for i in rn.choice(len(main),B,replace=False,p=wt)]; pj=[R.choice(w2d[L[i]['word']]) if len(w2d[L[i]['word']])>3 else None for i in b]; pj=sorted({j for i,o in zip(b,pj) for j in ([o] if o is not None else w2d[L[i]['word']])}); u=set(pj); h=[int(NN[j][R.randrange(30)]) for j in pj]; R.shuffle(h); u|=set(h[:A['neg']//2])
        while len(u)<len(pj)+A['neg'] or (B+len(u)+24*(A['xw']>0))%MB: u.add(R.randrange(len(DV)))
        dj=sorted(u); ws=[L[i]['word'] for i in b]; ps=[PC[i] for i in b]+[PD[j] for j in dj]; pos=np.array([[j in same[w] for j in dj] for w in ws]); ig=np.array([[j in near[w] and j not in same[w] for j in dj] for w in ws])
        if A['xw']:
            for w in R.sample(xw,12):
                for g in R.sample(sorted(bx[w]),2): ps.append(PC[R.choice(bx[w][g])]); ws.append(w)
        Q.put((ws,pos,ig,len(dj),np.stack(list(pool2.map(lambda t:aug(*t),[(p,f"{A['seed']}_{s}_{c}") for c,p in enumerate(ps)])))))
    Q.put(None)
def guard():
    try: prod()
    except BaseException as x: print('PRODUCER FAILED',repr(x),flush=True); os._exit(1)
threading.Thread(target=guard,daemon=True).start(); ls=[]; st=0; ids={}
while (it:=Q.get()) is not None:
    ws,pos,ig,nd,X=it; y=torch.tensor([ids.setdefault(w,len(ids)) for w in ws]).cuda(); pos=torch.from_numpy(pos).cuda(); ig=torch.from_numpy(ig).cuda(); fr=[]
    assert len(X)%MB==0
    with torch.no_grad():
        for i in range(0,len(X),MB): fr.append(front(E.pre(X[i:i+MB])).clone())
        with torch.autocast('cuda',dtype=torch.float16): Zt=torch.cat([tail(f) for f in fr]).float()
    Zt=Zt.requires_grad_(True); q=N(torch.cat([Zt[:B],Zt[B+nd:]])); d=N(Zt[B:B+nd]); s=(q[:B]@d.T/T).masked_fill(ig,-1e4); loss=(torch.logsumexp(s,1)-torch.logsumexp(s.masked_fill(~pos,-1e4),1)).mean(); l2=torch.zeros(())
    if A['xw']:
        s=q@q.T/T; sm=y[:,None]==y[None]; pp=sm&~torch.eye(len(y),dtype=torch.bool).cuda(); ng=torch.logsumexp(s.masked_fill(sm,-1e4),1,keepdim=True); l2=(torch.logaddexp(s,ng)-s)[pp].mean(); loss=loss+A['xw']*l2
    loss.backward(); g=Zt.grad; i=0
    for f in fr:
        with torch.autocast('cuda',dtype=torch.float16): o=tail(f)
        sc.scale((o.float()*g[i:i+MB]).sum()).backward(); i+=MB
    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(PP,1.); sc.step(opt); sc.update(); opt.zero_grad(); sched.step(); st+=1; m=min(A['ema'],st/(st+10)); torch._foreach_lerp_(em,[p.detach() for p in PP],1-m); ls.append((float(loss.detach()),float(l2))); assert math.isfinite(ls[-1][0]); del fr,Zt,q,d,s
    if st%50==0 or st in(5,15): print(f'step {st} loss {np.mean([a for a,_ in ls[-50:]]):.3f} pair {np.mean([b for _,b in ls[-50:]]):.3f} t {time.time()-t0:.0f}s peak {torch.cuda.max_memory_reserved()/2**30:.2f}GB',flush=True)
sd=E.state(); torch.save(sd,f'{O}/ft/{name}_last.pt'); nm=[n for n,p in E.m.named_parameters() if p.requires_grad]; byid={id(p):e for p,e in zip(PP,em)}; torch.save({n:byid[id(p)].cpu() for n,p in E.m.named_parameters() if p.requires_grad},f'{O}/ft/{name}_ema.pt'); print('FINISHED',name,flush=True)
