"""Embeddings for many checkpoints in one pass: decoding and the frozen front (blocks 0-7) are shared.
Run from ~/oneshot-tsl (read only). usage: outdir tag:fold:ckpt ... ('cv' = the five fold models + original model as 'base')
ckpt: a.pt | a.pt+b.pt (average of weights) | ...@0.7 (0.7 of the way from the original weights to the fine-tuned ones). env VIEW: std | hands | strip (both hands magnified under the picture) (views.py)
env NET=sm: networks that started from SignMatch (hiera.py; K = trained blocks).
env FPS=1: corpus clips from the 30 fps crops (crops_raw.py) at 24 pictures per second (crops.pace), as ft5.py fps=1
env KIND: q,ccu,qx,tr,trx,g (g = never trained on: team members' own recordings, a guard against getting worse in ordinary rooms, and 600 videos of the Ministry of Education dictionary, test only: other people, mostly words with one demonstration). Formal-test signers are never embedded as queries.
env HOLD=1: development run (ft5.py hold=1): hidden words give no example clips but extra questions (h)."""
import sys,os,csv,json,time,copy,queue,threading,collections,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=['tools',H]; from ftlib import *; import fastattn; VW=os.environ.get('VIEW','std'); fastattn.patch('extend' if VW=='strip' else 'stretch'); from evalib import held, held_clips, HOLD; from views import GEOM, tracks, cells, strip; from crops import Crops, SZ, MG, pace; FPS=int(os.environ.get('FPS','0')); C30=[Crops(os.path.dirname(H)+'/prep',n) for n in ['moc30']+['moc30_cells']*(VW=='strip')] if FPS else None; GM=GEOM['std' if VW=='strip' else VW]
O=sys.argv[1]; os.makedirs(O,exist_ok=True); torch.cuda.set_per_process_memory_fraction(3.3/(torch.cuda.get_device_properties(0).total_memory/2**30)); J=lambda p:json.load(open(p,encoding='utf-8')); KIND=os.environ.get('KIND','q,ccu,qx,tr,trx,g'+',h'*HOLD).split(',')
TS={x['signer'] for x in J('split.json')['test']}; X=[x for x in J('mocx/list.json') if x['end']-x['start']>=.3]; CC=[x['key'] for x in J('ccu_videos.json') if os.path.exists(f"dw/ccu/{x['key']}.npz")]
F=[J(f'cv/fold{k}.json') for k in range(5)]; SMN=os.environ.get('NET')=='sm'; KT=int(os.environ.get('K','8')); import hiera; NBL=hiera.NB if SMN else 16; E=hiera.Enc(KT,os.path.dirname(H)+'/'+hiera.W) if SMN else Enc(KT); S=[]
for a in sys.argv[2:]: S+=[(str(k),k,f'ft/cv{k}_ep4.pt') for k in range(5)]+[('base',-1,None)] if a=='cv' else [(lambda t,f,c:(t,int(f),c))(*a.split(':',2))]
tails={}; st0=E.state()
def weights(c):
    c,_,al=c.partition('@'); L=[torch.load(x,map_location='cpu',weights_only=True) for x in c.split('+')]; s={n:sum(l[n].float() for l in L)/len(L) for n in L[0] if n in st0}; return {n:torch.lerp(st0[n].float(),v,float(al)) for n,v in s.items()} if al else s
for t,f,c in S:
    if c: E.load(weights(c))
    else: E.load(st0)
    tails[t]=copy.deepcopy(torch.nn.ModuleList(E.mods)).requires_grad_(False)
NF=NBL-KT; FM=copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed,*E.m.blocks[:NF]])).half(); CT=None if SMN else E.m.cls_token.detach().half(); E.m.cpu(); RS=None
def front_(x):
    y,r=FM[0](x.half())
    if not SMN: y=torch.cat((CT.expand(len(y),-1,-1),y),1)
    for b in FM[1:]: y,r=b(y,r)
    return y,r
def mk(T):
    def f(x):
        r=RS; x=x.float()
        for b in T if SMN else T[:-1]: x,r=b(x,r)
        return x.float().mean(1) if SMN else T[-1](x)[:,0]
    return f
with torch.no_grad(): RS=0 if SMN else tuple(int(v) for v in front_(torch.zeros(1,3,32,320 if VW=='strip' else 224,224).cuda())[1])
CP=len(S)<=3 and not SMN; front=torch.compile(lambda x:front_(x)[0]) if CP else (lambda x:front_(x)[0]); tf={t:torch.compile(mk(T)) if CP else mk(T) for t,T in tails.items()}
torch.cuda.empty_cache(); need=collections.defaultdict(dict); item={}   # key -> {tag: with mirror?}
def want(t,n,it,key,fl): need[n+'|'+key].setdefault(t,(n,fl)); item[n+'|'+key]=it
K42={'K42_29':'台北','K42_32':'台中','K42_33':'台南','K42_34':'高雄','K42_36':'宜蘭','K42_37':'花蓮','K42_04':'謝謝','K42_05':'對不起','K42_06':'再見','K42_12':'可以','K42_13':'不可以'}
GD=[(f"daily|{x['word']}|{x['signer']}|{x['key']}",(f"bigq/vid/{x['key']}.mp4",f"dw/bigq/{x['key']}.npz",1)) for x in J('bigq/list.json') if x['src']=='daily' and x['word'] in WI]+[(f"moe|{x['word']}|moe|{x['key']}",(f"bigq/vid/{x['key']}.mp4",f"dw/bigq/{x['key']}.npz",1)) for x in J('bigq/list.json') if x['src']=='moe']+[(f"k42|{K42[r['label_id']]}|{r['signer_id']}|{r['sample_id']}",(f"k42_small/{r['sample_id']}.mp4",f"dw/k42t/{r['sample_id']}.npz",1)) for r in csv.DictReader(open('k42_manifest.csv',encoding='utf-8-sig')) if K42.get(r['label_id']) in WI and os.path.exists(f"dw/k42t/{r['sample_id']}.npz")]
itx=lambda x:(f"mocx/vid/{x['key']}.mp4",f"dw/mocx/{x['key']}.npz",1)
for t,f,c in S:
    if 'ccu' in KIND: [want(t,'ccu',item_dict(v),v,1) for v in CC]
    if 'g' in KIND: [want(t,'g',i,k,1) for k,i in GD]
    for g in(range(5) if f<0 else [f]):
        s=F[g]; ev=set(s['eval_signers'])
        if 'q' in KIND: [want(t,'q',item_moc(x['key']),x['key'],1) for x in s['test'] if x['signer'] not in TS]
        if 'qx' in KIND: [want(t,'qx',itx(x),x['key'],1) for x in X if x['signer'] in ev-TS]
        if f<0: continue
        if 'tr' in KIND: [want(t,'tr',item_moc(x['key']),x['key'],0) for x in s['train'] if not(HOLD and held(x['word']))]
        if 'trx' in KIND: [want(t,'trx',itx(x),x['key'],0) for x in X if not set(x['unit_signers'])&ev and not(HOLD and held(x['word']))]
        if 'h' in KIND: [want(t,'h',item_moc(x['key']) if x['src']=='mocw' else itx(x),x['key'],1) for x in held_clips(ev)]
# one decode per clip
C=collections.defaultdict(list); [C[item[k]].append(k) for k in need]; C=sorted(C.items(),key=lambda z:z[0][0].startswith('ccu')); C=C[:int(os.environ.get('LIM',10**9))]; print('models',list(tails),'clips',len(C),flush=True)
def hands(vid,p,step,a,b):   # the same frames as ftlib.frames, hands only
    cr,cl,sw=tracks(p); at=lambda h,t: None if h is None else h[min(t,len(h)-1)]; c=cv2.VideoCapture(vid); o=[]; j=0
    while c.grab():
        t=j//step
        if j%step==0 and a<=t<b: o.append(strip(cells(c.retrieve()[1],at(cr,t),at(cl,t),sw))[:,:,::-1])
        j+=1
    return np.stack(o)
def stored(k):   # 30 fps crops -> pictures at the right pace
    if k not in C30[0]: return None
    o,a,b=C30[0][k]; o=[o]+[c[k][0] for c in C30[1:]]; fr=list(zip(*o)); fr=fr[a:b] or fr; s=224/SZ*MG; M=np.float32([[s,0,112-s*SZ/2],[0,s,112-s*SZ/2]])
    return np.stack([np.concatenate([cv2.warpAffine(cv2.imdecode(fr[i][0],1),M,(224,224),borderValue=(114,)*3)]+[strip(cv2.imdecode(c,1)) for c in fr[i][1:]])[:,:,::-1] for i in np.linspace(0,len(fr)-1,pace(len(fr))).round().astype(int)])
def get(z):
    if FPS and z[0][0][:3]=='moc': return z,stored(os.path.basename(z[0][0])[:-4])
    it=z[0]; g=GM(it[1]) if os.path.exists(it[1]) else None; x=frames(it[0],g,it[2]) if g else None; return z,(np.concatenate([x,hands(it[0],it[1],it[2],*g[3:])],1) if x is not None and VW=='strip' else x)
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
    n_=len(W); x=front(E.pre(np.stack(W+[W[-1]]*(4-n_))))
    for t in tails:
        ix=[i for i,(ks,fl) in enumerate(own) if any(t in need[k] and (not fl or need[k][t][1]) for k in ks)]
        if not ix: continue
        with torch.autocast('cuda',dtype=torch.float16): z=tf[t](x if CP else x[ix]).float().cpu().numpy()
        for j,i in enumerate(ix):
            ks,fl=own[i]; j=i if CP else j
            for k in ks:
                if t in need[k] and (not fl or need[k][t][1]): A[t,k][fl]+=z[j]; n[t,k,fl]+=1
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
        p=f'{O}/{t}_{kd}.npz'; np.savez(p+'.tmp.npz',e=e,k=np.array([k.split('|',1)[1] for k in ks])); os.replace(p+'.tmp.npz',p)
print('ALLDONE',flush=True)
