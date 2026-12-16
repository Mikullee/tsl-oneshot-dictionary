"""Scoring variants on validation only. usage: ckpt[,ckpt2..] ('base' = original weights)"""
import sys,os,json,numpy as np; os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; import torch
sys.path.insert(0,'tools'); from ftlib import *
torch.cuda.set_per_process_memory_fraction(2.8/(torch.cuda.get_device_properties(0).total_memory/2**30)); sp=json.load(open('split.json',encoding='utf-8')); E=Enc(2); st0=E.state(); N=lambda x:torch.nn.functional.normalize(x,dim=-1)
@torch.no_grad()
def enc(n,bs=8):
    j=json.load(open(f'cache/{n}.json')); own=torch.tensor(j['own']).cuda(); X=np.memmap(f'cache/{n}.bin',np.float16,'r',shape=(len(own),*j['shape'][0])); o=[]
    with torch.autocast('cuda',dtype=torch.float16):
        for i in range(0,len(own),bs): o.append(E.tail(torch.from_numpy(np.array(X[i:i+bs])).cuda().float(),j['shape'][1]).float())
    n=int(own.max())+1; return torch.zeros(n,768).cuda().index_add(0,own,torch.cat(o))/torch.bincount(own,minlength=n)[:,None]
dw=torch.tensor([i for _,i in DK]).cuda(); t=torch.tensor([WI[x['word']] for x in sp['val']]).cuda(); tw={x['word'] for x in sp['train']}; seen=np.array([x['word'] in tw for x in sp['val']])
def rep(s,tag):
    w=torch.full((len(s),len(VOC)),-1e9,device=s.device).scatter_reduce(1,dw.expand(len(s),-1),s,'amax'); r=(w>=w[torch.arange(len(s)),t][:,None]).sum(1).cpu().numpy(); f=lambda m:'/'.join(f'{100*(r[m]<=j).mean():.1f}' for j in(1,5,10)); print(f'{tag:28s} seen {f(seen)} untrained {f(~seen)} all {f(seen|True)} MRR {(1/r).mean():.4f}',flush=True)
S=[]
for c in sys.argv[1].split(','):
    E.load(st0 if c=='base' else torch.load(f'ft/{c}.pt',weights_only=True)); f=f'emb/{c}.npz'; os.makedirs('emb',exist_ok=True)
    if os.path.exists(f): z=np.load(f); D,V,T=[torch.tensor(z[k]).cuda() for k in('d','v','t')]
    else: D,V,T=enc('dict'),enc('val'),enc('train0'); np.savez(f,d=D.cpu(),v=V.cpu(),t=T.cpu())
    print('==',c); rep(N(V)@N(D).T,'cos'); rep(N(V-D.mean(0))@N(D-D.mean(0)).T,'cen'); d=N(D-D.mean(0)); q=N(V-T.mean(0)); b=N(T-T.mean(0)); s=q@d.T; rep(s,'domain-centred'); S.append(s); sb=b@d.T
    for k in(5,10,30):
        h=sb.topk(k,0).values.mean(0)
        for a in(.5,1): rep(s-a*h,f'  csls k{k} a{a}')
    for be in(10,20): rep(be*s-torch.logsumexp(be*sb,0),f'  inv-softmax {be}')
if len(S)>1: rep(sum(S),'ENSEMBLE domain-centred')
