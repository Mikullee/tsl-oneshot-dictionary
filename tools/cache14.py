"""Cache activations entering block 14 (last two blocks are the only candidates for training): clean windows for dictionary+validation, V augmented views for training."""
import sys,os,json,time,random,queue,threading,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; sys.path.insert(0,'tools'); from ftlib import *
torch.cuda.set_per_process_memory_fraction(5/(torch.cuda.get_device_properties(0).total_memory/2**30))
V=int(sys.argv[1]); sp=json.load(open('split.json',encoding='utf-8')); E=Enc(2); pool=ThreadPoolExecutor(8); os.makedirs('cache',exist_ok=True)
G={}
def gm(it):
    if it[1] not in G: G[it[1]]=geom(it[1])
    return G[it[1]]
DI=[item_dict(v) for v,_ in DK]; VI=[item_moc(x['key']) for x in sp['val']]; TI=[item_moc(x['key']) for x in sp['train']]
def clean(it): x=frames(it[0],gm(it),it[2]); n=len(x); return [x[np.minimum(np.arange(a,a+32),n-1)] for a in wins(n)]
def aug(a): it,s=a; r=random.Random(s); return [to32(frames(it[0],gm(it),it[2],r),r)]
def run(name,fn,args):
    own=[]; f=open(f'cache/{name}.bin','wb'); buf=[]; t=time.time(); shape=None
    def flush():
        nonlocal shape
        with torch.autocast('cuda',dtype=torch.float16): x,r=E.front(E.pre(np.stack(buf)))
        x=x.half(); assert torch.isfinite(x).all(); shape=[list(x.shape[1:]),[int(i) for i in r]]; f.write(x.cpu().numpy().tobytes()); buf.clear()
    for a in range(0,len(args),64):
        for i,w in enumerate(pool.map(fn,args[a:a+64])):
            for y in w:
                own.append(a+i); buf.append(y)
                if len(buf)==2: flush()
        if a%1280==0: print(name,a,len(args),f'{time.time()-t:.0f}s',flush=True)
    if buf: flush()
    f.close(); json.dump({'own':own,'shape':shape},open(f'cache/{name}.json','w')); print('done',name,len(own),shape,flush=True)
run('dict',clean,DI); run('val',clean,VI)
for v in range(V): run(f'train{v}',aug,[(it,f'q{v}_{i}') for i,it in enumerate(TI)]); run(f'dictaug{v}',aug,[(it,f'd{v}_{i}') for i,it in enumerate(DI)])
open('cache/done','w')
