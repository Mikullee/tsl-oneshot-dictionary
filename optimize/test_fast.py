import sys,os,time,torch,numpy as np
sys.path[:0]=['tools',os.path.dirname(os.path.abspath(__file__))]; from ftlib import *; import fastattn,mvit
torch.cuda.set_per_process_memory_fraction(3.6/16); E=Enc(8); old=mvit.MultiScaleAttention.forward
L=[item_moc(x['key']) for x in json.load(open('cv/fold0.json'))['train'][:16]]; X=np.stack([to32(frames(i[0],geom(i[1]),i[2])) for i in L]); N=lambda a:torch.nn.functional.normalize(a.float(),dim=-1)
def run(dt,bs=4):
    with torch.no_grad(),torch.autocast('cuda',dtype=dt): return torch.cat([E.tail(*E.front(E.pre(X[i:i+bs]))) for i in range(0,16,bs)]).float()
a=run(torch.float16,2); torch.cuda.empty_cache(); b32=run(torch.bfloat16,2); torch.cuda.empty_cache()
fastattn.patch(); f=run(torch.float16); g=run(torch.bfloat16)
c=lambda p,q:float((N(p)*N(q)).sum(1).min()); print('min cos old16-new16 %.6f old16-oldbf %.6f old16-newbf %.6f'%(c(a,f),c(a,b32),c(a,g)))
S=lambda z:N(z)@N(z).T; print('max sim-matrix diff %.5f (old fp16 vs bf16 %.5f)'%((S(a)-S(f)).abs().max(),(S(a)-S(b32)).abs().max()))
def T(fn,n=5): fn(); torch.cuda.synchronize(); t=time.time(); [fn() for _ in range(n)]; torch.cuda.synchronize(); return 1000*(time.time()-t)/n
for bs in(2,4):
    x=E.pre(X[:bs]); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): fr=E.front(x); print('bs',bs,'front ms/win %.1f tail %.1f'%(T(lambda:E.front(x))/bs,T(lambda:E.tail(*fr))/bs),'peak %.2f'%(torch.cuda.max_memory_allocated()/2**30))
    def st():
        with torch.autocast('cuda',dtype=torch.float16): o=E.tail(*fr)
        o.float().sum().backward()
    print('   tail train step ms/win %.1f'%(T(st)/bs),'peak %.2f'%(torch.cuda.max_memory_allocated()/2**30))
mvit.MultiScaleAttention.forward=old; x=E.pre(X[:2]); torch.cuda.empty_cache()
with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): fr=E.front(x)
def st():
    with torch.autocast('cuda',dtype=torch.float16): o=E.tail(*fr)
    o.float().sum().backward()
print('old tail train ms/win %.1f'%(T(st)/2))
