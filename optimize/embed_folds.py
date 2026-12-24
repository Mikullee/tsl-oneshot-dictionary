"""Embed dictionary, held-out and training clips with each cross-validation model (no training).
Run from ~/oneshot-tsl (read only). usage: outdir fold|base|tag:fold:k:ckpt ...   Signers of the used-up formal test are never embedded as queries."""
import sys,os,json,time,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; sys.path.insert(0,'tools'); from ftlib import *
O=sys.argv[1]; os.makedirs(O,exist_ok=True); torch.cuda.set_per_process_memory_fraction(3.2/(torch.cuda.get_device_properties(0).total_memory/2**30))
TS={x['signer'] for x in json.load(open('split.json',encoding='utf-8'))['test']}; X=json.load(open('mocx/list.json',encoding='utf-8')); X=[x for x in X if x['end']-x['start']>=.3]
CC=[x['key'] for x in json.load(open('ccu_videos.json',encoding='utf-8')) if os.path.exists(f"dw/ccu/{x['key']}.npz")]; pool=ThreadPoolExecutor(8); itx=lambda x:(f"mocx/vid/{x['key']}.mp4",f"dw/mocx/{x['key']}.npz",1); im=lambda x:item_moc(x['key'])
def get(it):
    g=geom(it[1]) if os.path.exists(it[1]) else None; return frames(it[0],g,it[2]) if g else None
@torch.no_grad()
def enc(E,its,flip):
    """All windows of a chunk are batched together; returns clip means (and mirrored means)."""
    out=[]; t=time.time()
    for a in range(0,len(its),64):
        xs=list(pool.map(get,its[a:a+64])); W=[]; own=[]
        for i,x in enumerate(xs):
            if x is None: continue
            for s in wins(len(x)):
                w=x[np.minimum(np.arange(s,s+32),len(x)-1)]; W.append(w); own.append((i,0))
                if flip: W.append(w[:,:,::-1]); own.append((i,1))
        S=np.zeros((len(xs),2,768),np.float64); n=np.zeros((len(xs),2,1)); 
        for i in range(0,len(W),4):
            with torch.autocast('cuda',dtype=torch.float16): z=E.tail(*E.front(E.pre(np.stack(W[i:i+4]))))
            for (c,f),v in zip(own[i:i+4],z.float().cpu().numpy()): S[c,f]+=v; n[c,f]+=1
        with np.errstate(invalid='ignore'): out.append((S/n).astype(np.float32)[:,:1+flip])
        if a%1280==0: print(f'   {a}/{len(its)} {time.time()-t:.0f}s',flush=True)
    return np.concatenate(out)
E=Enc(8); st0=E.state(); KIND=os.environ.get('KIND','q,ccu,qx,tr,trx').split(',')
for f in sys.argv[2:]:
    if f=='base':
        E.load(st0); fs=[json.load(open(f'cv/fold{k}.json',encoding='utf-8')) for k in range(5)]; d={}
        for s in fs:
            for x in s['test']:
                if x['signer'] not in TS: d[x['key']]=x
        J={'ccu':([item_dict(v) for v in CC],CC,0),'q':([im(x) for x in d.values()],list(d),0)}
    else:
        ck=f'ft/cv{f}_ep4.pt'; tag=f
        if ':' in f: tag,f,kk,ck=f.split(':',3); E=Enc(int(kk))
        E.load(torch.load(ck,map_location='cpu',weights_only=True)); s=json.load(open(f'cv/fold{f}.json',encoding='utf-8')); ev=set(s['eval_signers'])
        q=[x for x in s['test'] if x['signer'] not in TS]; qx=[x for x in X if x['signer'] in ev-TS]; tx=[x for x in X if not set(x['unit_signers'])&ev]
        J={'q':([im(x) for x in q],[x['key'] for x in q],1),'ccu':([item_dict(v) for v in CC],CC,1),'qx':([itx(x) for x in qx],[x['key'] for x in qx],1),'tr':([im(x) for x in s['train']],[x['key'] for x in s['train']],0),'trx':([itx(x) for x in tx],[x['key'] for x in tx],0)}
    for n,(its,keys,fl) in J.items():
        p=f"{O}/{'base' if f=='base' else tag}_{n}.npz"
        if n not in KIND or os.path.exists(p): continue
        print(f,n,len(its),flush=True); e=enc(E,its,fl); np.savez(p+'.tmp.npz',e=e,k=np.array(keys)); os.replace(p+'.tmp.npz',p)
print('ALLDONE',flush=True)
