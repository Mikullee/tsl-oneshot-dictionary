"""Tune the last K (1 or 2) blocks from cached activations. usage: name k lr epochs types(solo|all) anchor temp [overfit|shuffle]"""
import sys,os,json,time,math,random,collections,threading,queue,numpy as np
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; import torch
sys.path.insert(0,'tools'); from ftlib import *
name,k,lr,EP,types,anchor,T=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),sys.argv[5],float(sys.argv[6]),float(sys.argv[7]); OV='overfit' in sys.argv; SH='shuffle' in sys.argv; FR='fresh' in sys.argv
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GPU_GB','5'))/(torch.cuda.get_device_properties(0).total_memory/2**30)); torch.manual_seed(0); R=random.Random(0)
sp=json.load(open('split.json',encoding='utf-8')); E=Enc(k)
class C:
    def __init__(s,n): j=json.load(open(f'cache/{n}.json')); s.own=torch.tensor(j['own']); s.r=j['shape'][1]; s.x=np.memmap(f'cache/{n}.bin',np.float16,'r',shape=(len(s.own),*j['shape'][0]))
def top(x,r):   # block 14 stays frozen when k=1
    if k==1:
        with torch.no_grad(): x,r=E.m.blocks[14](x,r)
    return E.tail(x,r)
@torch.no_grad()
def enc(c,sel=None,bs=8):
    o=[]
    with torch.autocast('cuda',dtype=torch.float16):
        for i in range(0,len(c.own),bs): o.append(top(torch.from_numpy(np.array(c.x[i:i+bs])).cuda().float(),c.r).float())
    o=torch.cat(o); n=int(c.own.max())+1; w=c.own.cuda(); return torch.zeros(n,768).cuda().index_add(0,w,o)/torch.bincount(w,minlength=n)[:,None]
TRi=[i for i,x in enumerate(sp['train']) if types=='all' or x['type']=='solo']; tw=[x['word'] for x in sp['train']]; lab=[WI[w] for w in tw]; cD,cV=C('dict'),C('val')
if OV: s={}; [s.setdefault(tw[i],i) for i in TRi]; TRi=[s[w] for w in sorted(s)[:50]]
if SH: p=[lab[i] for i in TRi]; R.shuffle(p); [lab.__setitem__(i,q) for i,q in zip(TRi,p)]
nv=1 if OV else len([f for f in os.listdir('cache') if f.startswith('train') and f.endswith('.json')]); cT=[C(f'train{v}') for v in range(nv)]; cA=[C(f'dictaug{v}') for v in range(nv)]
dw=torch.tensor([i for _,i in DK]).cuda(); tv=torch.tensor([WI[x['word']] for x in sp['val']]).cuda(); trained={x['word'] for x in sp['train']}; seen=np.array([x['word'] in trained for x in sp['val']])
def ranks(q,d,t):
    q=torch.nn.functional.normalize(q,dim=-1); d=torch.nn.functional.normalize(d,dim=-1); s=q@d.T; w=torch.full((len(q),len(VOC)),-9.,device=s.device).scatter_reduce(1,dw.expand(len(q),-1),s,'amax'); assert torch.isfinite(w).all(); return (w>=w[torch.arange(len(q)),t][:,None]).sum(1).cpu().numpy()
def rep(q,d,tag):
    for n,(a,b) in {'cos':(q,d),'cen':(q-d.mean(0),d-d.mean(0))}.items():
        r=ranks(a,b,tv); f=lambda m:'/'.join(f'{100*(r[m]<=j).mean():.1f}' for j in(1,5,10)); print(f'{tag} {n} seen {f(seen)} (n={seen.sum()}) untrained {f(~seen)} (n={(~seen).sum()}) MRR {(1/r[seen]).mean():.3f} {(1/r[~seen]).mean():.3f}',flush=True)
t0=time.time(); D0=enc(cD); V0=enc(cV); rep(V0,D0,'base'); r=ranks(V0,D0,tv[torch.randperm(len(tv)).cuda()]); print(f'encode {time.time()-t0:.0f}s; shuffled-label top10 {100*(r<=10).mean():.1f}%',flush=True)
z=torch.tensor(np.stack([np.load(f'logos2/ccu/{v}.npz')['e'].mean(0) for v,_ in DK])).cuda(); print('vs first-stage vectors cos min/median',*[float(f(torch.nn.functional.cosine_similarity(z,D0))) for f in(torch.min,torch.median)],flush=True)
st0=E.state(); P=E.params(); opt=torch.optim.AdamW(P,lr,weight_decay=.05); B=24; spe=len(TRi)//B; steps=EP*spe; sc=torch.amp.GradScaler('cuda',init_scale=1024)
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/max(1,.1*steps))*.5*(1+math.cos(math.pi*min(1,s/steps)))); w2d=collections.defaultdict(list); [w2d[i].append(j) for j,(_,i) in enumerate(DK)]
bank=torch.nn.functional.normalize(D0,dim=-1).clone(); Q=queue.Queue(6); os.makedirs('ft',exist_ok=True)
NN=(lambda n:(n@n.T).argsort(1,descending=True)[:,1:21].cpu().numpy())(torch.nn.functional.normalize(D0-D0.mean(0),dim=-1))
def neg(p):   # compare only with dictionary vectors from the current weights: own forms + 24 look-alikes + 24 random
    s=set(p); h=[int(NN[j][R.randrange(20)]) for j in p]; R.shuffle(h); s|=set(h[:24])
    while len(s)<len(p)+48: s.add(R.randrange(len(DK)))
    return sorted(s)
def prod():
    for ep in range(EP):
        a=TRi[:]; R.shuffle(a)
        for i in range(0,spe*B,B):
            b=a[i:i+B]; dj=sorted({j for x in b for j in w2d[lab[x]]}); dj=neg(dj) if FR else R.sample(dj,min(len(dj),B+8)); Q.put((ep,[lab[x] for x in b],dj,np.stack([cT[R.randrange(nv)].x[x] for x in b]+[cA[R.randrange(nv)].x[j] for j in dj])))
    Q.put(None)
threading.Thread(target=prod,daemon=True).start(); MB=8 if k==1 else 4; cur=0; ls=[]
def endep(ep):
    print(f'ep{ep} loss {np.mean(ls):.3f} t {time.time()-t0:.0f}s peak {torch.cuda.max_memory_reserved()/2**30:.2f}GB',flush=True); ls.clear()
    if OV:
        d=enc(cD); q=torch.cat([top(torch.from_numpy(np.array(cT[0].x[TRi[i:i+4]])).cuda().float(),cT[0].r).detach() for i in range(0,50,4)]); r=ranks(q,d,torch.tensor([lab[i] for i in TRi]).cuda()); print(' train-set top1/10',100*(r<=1).mean(),100*(r<=10).mean(),flush=True)
        return
    d=enc(cD); bank.copy_(torch.nn.functional.normalize(d,dim=-1)); rep(enc(cV),d,f' ep{ep}'); torch.save(E.state(),f'ft/{name}_ep{ep}.pt')
while True:
    it=Q.get()
    if it is None or it[0]!=cur:
        endep(cur); cur+=1
        if it is None: break
    ep,t,dj,X=it; nq=len(t); t=torch.tensor(t).cuda(); djt=torch.tensor(dj).cuda(); X=torch.from_numpy(X).cuda(); r=cT[0].r
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): Z=torch.cat([top(X[i:i+MB].float(),r) for i in range(0,len(X),MB)]).float()
    Z=Z.requires_grad_(True); z=torch.nn.functional.normalize(Z,dim=-1); D=bank.clone().index_copy(0,djt,z[nq:]); s=z[:nq]@D.T/T; pos=dw[None]==t[:,None]
    if FR: s=z[:nq]@z[nq:].T/T; pos=dw[djt][None]==t[:,None]; assert pos.any(1).all()
    loss=(torch.logsumexp(s,1)-torch.logsumexp(s.masked_fill(~pos,-1e4),1)).mean()
    if anchor: loss=loss+anchor*(1-(z[nq:]*torch.nn.functional.normalize(D0[djt],dim=-1)).sum(1)).mean()
    loss.backward(); g=Z.grad
    for i in range(0,len(X),MB):
        with torch.autocast('cuda',dtype=torch.float16): y=top(X[i:i+MB].float(),r)
        sc.scale((y.float()*g[i:i+MB]).sum()).backward()
    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P,1.); sc.step(opt); sc.update(); opt.zero_grad(); sched.step(); bank[djt]=z[nq:].detach(); ls.append(float(loss.detach())); assert math.isfinite(ls[-1])
if not OV:
    stf=E.state()
    for al in (.25,.5,.75): E.load({n:(1-al)*st0[n]+al*stf[n] for n in st0}); rep(enc(cV),enc(cD),f' mix{al}')
print('FINISHED',name,flush=True)
