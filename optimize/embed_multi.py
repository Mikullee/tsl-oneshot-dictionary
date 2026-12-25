"""Embeddings for many checkpoints in one pass: decoding and the frozen front (blocks 0-7) are shared.
Run from ~/oneshot-tsl (read only). usage: outdir tag:fold:ckpt ... ('cv' = the five fold models + original model as 'base')
env KIND: q,ccu,qx,tr,trx. Formal-test signers are never embedded as queries."""
import sys,os,json,time,copy,queue,threading,collections,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=['tools',H]; from ftlib import *; import fastattn; fastattn.patch()
O=sys.argv[1]; os.makedirs(O,exist_ok=True); torch.cuda.set_per_process_memory_fraction(3.3/(torch.cuda.get_device_properties(0).total_memory/2**30)); J=lambda p:json.load(open(p,encoding='utf-8')); KIND=os.environ.get('KIND','q,ccu,qx,tr,trx').split(',')
TS={x['signer'] for x in J('split.json')['test']}; X=[x for x in J('mocx/list.json') if x['end']-x['start']>=.3]; CC=[x['key'] for x in J('ccu_videos.json') if os.path.exists(f"dw/ccu/{x['key']}.npz")]
F=[J(f'cv/fold{k}.json') for k in range(5)]; E=Enc(int(os.environ.get('K','8'))); S=[]
for a in sys.argv[2:]: S+=[(str(k),k,f'ft/cv{k}_ep4.pt') for k in range(5)]+[('base',-1,None)] if a=='cv' else [(lambda t,f,c:(t,int(f),c))(*a.split(':',2))]
tails={}; st0=E.state()
for t,f,c in S:
    if c: E.load(torch.load(c,map_location='cpu',weights_only=True))
    else: E.load(st0)
    tails[t]=copy.deepcopy(torch.nn.ModuleList(E.mods)).requires_grad_(False)
torch.cuda.empty_cache(); need=collections.defaultdict(dict); item={}   # key -> {tag: with mirror?}
def want(t,n,it,key,fl): need[n+'|'+key].setdefault(t,(n,fl)); item[n+'|'+key]=it
itx=lambda x:(f"mocx/vid/{x['key']}.mp4",f"dw/mocx/{x['key']}.npz",1)
for t,f,c in S:
    if 'ccu' in KIND: [want(t,'ccu',item_dict(v),v,1) for v in CC]
    for g in(range(5) if f<0 else [f]):
        s=F[g]; ev=set(s['eval_signers'])
        if 'q' in KIND: [want(t,'q',item_moc(x['key']),x['key'],1) for x in s['test'] if x['signer'] not in TS]
        if 'qx' in KIND: [want(t,'qx',itx(x),x['key'],1) for x in X if x['signer'] in ev-TS]
        if f<0: continue
        if 'tr' in KIND: [want(t,'tr',item_moc(x['key']),x['key'],0) for x in s['train']]
        if 'trx' in KIND: [want(t,'trx',itx(x),x['key'],0) for x in X if not set(x['unit_signers'])&ev]
# one decode per clip
C=collections.defaultdict(list); [C[item[k]].append(k) for k in need]; C=sorted(C.items(),key=lambda z:z[0][0].startswith('ccu')); print('models',list(tails),'clips',len(C),flush=True)
def get(z):
    it=z[0]; g=geom(it[1]) if os.path.exists(it[1]) else None; return z,(frames(it[0],g,it[2]) if g else None)
Q=queue.Queue(96)
def feed():
    try:
        with ThreadPoolExecutor(8) as p:
            for a in range(0,len(C),128): [Q.put(r) for r in p.map(get,C[a:a+128])]
        Q.put(None)
    except BaseException as x: print('FEED FAILED',repr(x),flush=True); os._exit(1)
threading.Thread(target=feed,daemon=True).start(); A=collections.defaultdict(lambda:np.zeros((2,768))); n=collections.Counter(); W=[]; own=[]; t0=time.time(); done=0
@torch.no_grad()
def flush():
    with torch.autocast('cuda',dtype=torch.float16):
        x,r=E.front(E.pre(np.stack(W)))
        for t,T in tails.items():
            ix=[i for i,(ks,fl) in enumerate(own) if any(t in need[k] and (not fl or need[k][t][1]) for k in ks)]
            if not ix: continue
            y,q=x[ix],r
            for b in T[:-1]: y,q=b(y,q)
            z=T[-1](y)[:,0].float().cpu().numpy()
            for i,v in zip(ix,z):
                ks,fl=own[i]
                for k in ks:
                    if t in need[k] and (not fl or need[k][t][1]): A[t,k][fl]+=v; n[t,k,fl]+=1
    W.clear(); own.clear()
while (z:=Q.get()) is not None:
    (it,ks),x=z; done+=1
    if x is not None:
        fl2=any(v[1] for k in ks for v in need[k].values())
        for s in wins(len(x)):
            w=x[np.minimum(np.arange(s,s+32),len(x)-1)]
            for f in range(1+fl2):
                W.append(w[:,:,::-1] if f else w); own.append((ks,f))
                if len(W)==4: flush()
    if done in(50,500) or done%2000==0: print(f'{done}/{len(C)} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_reserved()/2**30:.2f}GB',flush=True)
if W: flush()
for t in tails:
    for kd in KIND:
        ks=[k for k in need if t in need[k] and need[k][t][0]==kd]
        if not ks: continue
        fl=need[ks[0]][t][1]; e=np.full((len(ks),1+fl,768),np.nan,np.float32)
        for i,k in enumerate(ks):
            for f in range(1+fl):
                if n[t,k,f]: e[i,f]=A[t,k][f]/n[t,k,f]
        p=f'{O}/{t}_{kd}.npz'; np.savez(p+'.tmp.npz',e=e,k=np.array([k.split('|')[1] for k in ks])); os.replace(p+'.tmp.npz',p)
print('ALLDONE',flush=True)
