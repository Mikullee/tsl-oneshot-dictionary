"""Live-augmentation fine-tuning. usage: name split.json key=value...
k blocks, lr, ep, T, xw: weight of same-word clip-to-clip InfoNCE (with words outside the dictionary), dc: subtract per-domain means, evalon: val|test|none
Dictionary side always encoded with the current weights (no stale bank)."""
import sys,os,json,time,math,random,collections,threading,queue,numpy as np
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; import torch,cv2
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'model'); from ftlib import *
name,spf=sys.argv[1:3]; A=dict(k=2,lr=3e-5,ep=5,T=.1,xw=0.,dc=0,evalon='val',gb=5.,seed=0,frac=1.); [A.__setitem__(a,type(A[a])(b)) for a,b in(z.split('=') for z in sys.argv[3:])]; print(A,flush=True)
k=A['k']; T=A['T']; torch.cuda.set_per_process_memory_fraction(A['gb']/(torch.cuda.get_device_properties(0).total_memory/2**30)); torch.manual_seed(A['seed']); R=random.Random(A['seed']); N=lambda x:torch.nn.functional.normalize(x.float(),dim=-1)
sp=json.load(open(spf,encoding='utf-8')); TR=sp['train']; XT=[]
if A['xw']:
    ev=set(sp['eval_signers']) if 'eval_signers' in sp else {x['signer'] for t in('val','test') for x in sp[t]}
    XT=[x for x in json.load(open('mocx/list.json',encoding='utf-8')) if not set(x['unit_signers'])&ev and x['end']-x['start']>=.3 and os.path.exists(f"dw/mocx/{x['key']}.npz")]
    s=collections.defaultdict(set); [s[x['word']].add(x['signer']) for x in XT]; XT=[x for x in XT if len(s[x['word']])>1]; print('extra clips',len(XT),'words',len({x['word'] for x in XT}),flush=True)
itx=lambda x:(f"mocx/vid/{x['key']}.mp4",f"dw/mocx/{x['key']}.npz",1)
DI=[item_dict(v) for v,_ in DK]; pool=ThreadPoolExecutor(8); SZ=304; MG=1.36
def pre(it):   # person-normalised crop with margin, JPEG in RAM
    if not os.path.exists(it[1]): return None
    g=geom(it[1])
    if g is None: return None
    cx,cy,S,a,b=g; S*=MG; r=SZ/S; M=np.float32([[r,0,SZ/2-r*cx],[0,r,SZ/2-r*cy]]); a0=max(0,a-2); c=cv2.VideoCapture(it[0]); o=[]; j=0
    while c.grab():
        if j%it[2]==0 and a0<=j//it[2]<b+2:
            f=c.retrieve()[1]; f=cv2.GaussianBlur(f,(0,0),.5/r) if r<.6 else f; o.append(cv2.imencode('.jpg',cv2.warpAffine(f,M,(SZ,SZ),borderValue=(114,)*3),[1,92])[1])
        j+=1
    return (o,a-a0,b-a0) if o else None
def aug(p,seed):
    r=random.Random(seed); o,a,b=p; a=max(0,a+r.randint(-2,2)); b=max(b+r.randint(-2,2),a+3); fr=o[a:b] or o; n=len(fr); m=max(3,round(n*r.uniform(.75,1.35))); ix=np.linspace(0,n-1,m).round().astype(int)
    s=224/SZ*MG/r.uniform(.88,1.15); M=cv2.getRotationMatrix2D((SZ/2,SZ/2),r.uniform(-6,6),s); M[:,2]+=112-SZ/2+np.array([r.uniform(-.06,.06),r.uniform(-.06,.06)])*224; ga,be,fl=r.uniform(.75,1.25),r.uniform(-18,18),r.random()<.3; d={}
    for i in set(ix.tolist()): f=cv2.warpAffine(cv2.imdecode(fr[i],1),M.astype(np.float32),(224,224),borderValue=(114,)*3); f=cv2.convertScaleAbs(np.maximum(f.astype(np.float32)*ga+be,0))[:,:,::-1]; d[i]=f[:,::-1] if fl else f
    return to32(np.stack([d[i] for i in ix]),r)
t0=time.time(); PD=list(pool.map(pre,DI)); PT=list(pool.map(pre,[item_moc(x['key']) for x in TR])); PX=list(pool.map(pre,[itx(x) for x in XT])); ok=[i for i,p in enumerate(PT) if p]; bx=collections.defaultdict(lambda:collections.defaultdict(list))
for i,(x,p) in enumerate(zip(XT,PX)):
    if p: bx[x['word']][x['signer']].append(i)
bx={w:d for w,d in bx.items() if len(d)>1}; xw=sorted(bx); ok=ok[::] if A['frac']==1 else R.sample(ok,int(len(ok)*A['frac'])); print(f'prepared {len(PD)} {len(ok)} {len(PX)} in {time.time()-t0:.0f}s',flush=True); assert all(PD)
E=Enc(k); st0=E.state(); dw=torch.tensor([i for _,i in DK]).cuda(); tw={x['word'] for x in TR}; lab=[WI[x['word']] for x in TR]
def clean(it): g=geom(it[1]) if os.path.exists(it[1]) else None; return frames(it[0],g,it[2]) if g else None
def encode(its):
    o=[]
    for a in range(0,len(its),64):
        for x in pool.map(clean,its[a:a+64]): o.append(E.clip(x,2) if x is not None else torch.full((768,),float('nan')).cuda())
    return torch.stack(o)
EV=sp[A['evalon']] if A['evalon']!='none' else []; VI=[item_moc(x['key']) for x in EV]; seen=np.array([x['word'] in tw for x in EV]); tv=torch.tensor([WI[x['word']] for x in EV]).cuda(); sub=R.sample(range(len(TR)),min(800,len(TR))); TI=[item_moc(TR[i]['key']) for i in sub]
def rank(q,d):
    s=N(q)@N(d).T; w=torch.full((len(q),len(VOC)),-9.,device=s.device).scatter_reduce(1,dw.expand(len(q),-1),s,'amax'); g=w[torch.arange(len(q)),tv]; r=(w>=g[:,None]).sum(1); r[~torch.isfinite(q).all(1)]=len(VOC); return r.cpu().numpy()
def rep(tag):
    d,v,tr=encode(DI),encode(VI),encode(TI); tr=tr[torch.isfinite(tr).all(1)]; o={}
    for n,(a,b) in {'cos':(v,d),'cen':(v-d.mean(0),d-d.mean(0)),'dc':(v-tr.mean(0),d-d.mean(0))}.items():
        r=o[n]=rank(a,b); f=lambda m:'/'.join(f'{100*(r[m]<=j).mean():.1f}' for j in(1,5,10)) if m.any() else '-'; print(f'{tag} {n:3s} seen {f(seen)} (n={seen.sum()}) untrained {f(~seen)} (n={(~seen).sum()}) all {f(seen|True)} MRR {(1/r).mean():.4f}',flush=True)
    return o,tr.mean(0).cpu(),d.cpu()
if EV: base=rep('base')[0]
w2d=collections.defaultdict(list); [w2d[i].append(j) for j,(_,i) in enumerate(DK)]
with torch.no_grad(): D0=encode(DI); z=N(D0-D0.mean(0)); NN=(z@z.T).argsort(1,descending=True)[:,1:21].cpu().numpy(); del D0,z
P=E.params(); opt=torch.optim.AdamW(P,A['lr'],weight_decay=.05); B=24; spe=len(ok)//B; steps=A['ep']*spe; sc=torch.amp.GradScaler('cuda',init_scale=1024); Q=queue.Queue(6); pool2=ThreadPoolExecutor(8)
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/max(1,.1*steps))*.5*(1+math.cos(math.pi*min(1,s/steps))))
def prod():
    n=0
    for ep in range(A['ep']):
        a=ok[:]; R.shuffle(a)
        for i in range(0,spe*B,B):
            b=a[i:i+B]; pj=sorted({j for x in b for j in w2d[lab[x]]}); s=set(pj); h=[int(NN[j][R.randrange(20)]) for j in pj]; R.shuffle(h); s|=set(h[:16])
            while len(s)<len(pj)+32: s.add(R.randrange(len(DK)))
            dj=sorted(s); ps=[PT[x] for x in b]+[PD[j] for j in dj]; y=[lab[x] for x in b]
            if A['xw']:
                for w in R.sample(xw,12):
                    for g in R.sample(sorted(bx[w]),2): ps.append(PX[R.choice(bx[w][g])]); y.append(10000+xw.index(w))
            n+=1; Q.put((ep,y,dj,np.stack(list(pool2.map(lambda t:aug(*t),[(p,f"{A['seed']}_{n}_{c}") for c,p in enumerate(ps)])))))
    Q.put(None)
threading.Thread(target=prod,daemon=True).start(); MB={1:8,2:4}.get(k,2); cur=0; ls=[]; res=None; mq=md=None; os.makedirs('ft',exist_ok=True)
while True:
    it=Q.get()
    if it is None or it[0]!=cur:
        print(f'ep{cur} loss {np.mean([a for a,_ in ls]):.3f} clip-clip {np.mean([b for _,b in ls]):.3f} t {time.time()-t0:.0f}s peak {torch.cuda.max_memory_reserved()/2**30:.2f}GB',flush=True); ls=[]; torch.save(E.state(),f'ft/{name}_ep{cur}.pt')
        if EV and (it is None or A['evalon']=='val'): res=rep(f' ep{cur}')
        cur+=1
        if it is None: break
    ep,y,dj,X=it; nd=len(dj); y=torch.tensor(y).cuda(); djt=torch.tensor(dj).cuda(); fr=[]
    with torch.autocast('cuda',dtype=torch.float16):
        for i in range(0,len(X),MB): fr.append(E.front(E.pre(X[i:i+MB])))
        with torch.no_grad(): Z=torch.cat([E.tail(*f) for f in fr]).float()
    Z=Z.requires_grad_(True); q=torch.cat([Z[:B],Z[B+nd:]]); d=Z[B:B+nd]
    if A['dc']:
        a,b=q.detach().mean(0),d.detach().mean(0); mq=a if mq is None else .95*mq+.05*a; md=b if md is None else .95*md+.05*b; q,d=q-mq,d-md
    q,d=N(q),N(d); s=q[:B]@d.T/T; pos=dw[djt][None]==y[:B,None]; loss=(torch.logsumexp(s,1)-torch.logsumexp(s.masked_fill(~pos,-1e4),1)).mean(); l2=torch.zeros(())
    if A['xw']:   # same word, other clip; per-pair InfoNCE against clips of other words
        s=q@q.T/T; same=y[:,None]==y[None]; pp=same&~torch.eye(len(y),dtype=torch.bool).cuda(); ng=torch.logsumexp(s.masked_fill(same,-1e4),1,keepdim=True); l2=(torch.logaddexp(s,ng)-s)[pp].mean(); loss=loss+A['xw']*l2
    loss.backward(); g=Z.grad; i=0
    for f in fr:
        n=len(f[0])
        with torch.autocast('cuda',dtype=torch.float16): o=E.tail(*f)
        sc.scale((o.float()*g[i:i+n]).sum()).backward(); i+=n
    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P,1.); sc.step(opt); sc.update(); opt.zero_grad(); sched.step(); ls.append((float(loss.detach()),float(l2))); assert math.isfinite(ls[-1][0]); del fr,Z,q,d,s
    if len(ls)%50==0: print(f'  step {len(ls)} loss {np.mean([a for a,_ in ls[-50:]]):.3f} {np.mean([b for _,b in ls[-50:]]):.3f} t {time.time()-t0:.0f}s',flush=True)
if EV and A['evalon']=='test': json.dump({'keys':[x['key'] for x in EV],'word':[x['word'] for x in EV],'signer':[x['signer'] for x in EV],'seen':seen.tolist(),'base':{n:r.tolist() for n,r in base.items()},'ft':{n:r.tolist() for n,r in res[0].items()}},open(f'ft/{name}_ranks.json','w'))
print('FINISHED',name,flush=True)
