import sys,os,time,torch,numpy as np
sys.path[:0]=['tools',os.path.dirname(os.path.abspath(__file__))]; from ftlib import *; import fastattn; fastattn.patch()
torch.cuda.set_per_process_memory_fraction(3.4/15.57); E=Enc(8); L=[item_moc(x['key']) for x in json.load(open('cv/fold0.json'))['train'][:8]]; X=np.stack([to32(frames(i[0],geom(i[1]),i[2])) for i in L]); P=E.params()
def T(fn,n=5): fn(); fn(); torch.cuda.synchronize(); t=time.time(); [fn() for _ in range(n)]; torch.cuda.synchronize(); return 1000*(time.time()-t)/n
def tail(x):
    for b in E.m.blocks[8:]: x,r_=b(x,tail.r); tail.r=r_
    return x
R=None
def tf(x):
    r=R
    for b in E.m.blocks[8:]: x,r=b(x,r)
    return E.m.norm3(x)[:,0]
for bs in(4,8):
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): fr=torch.cat([E.front(E.pre(X[i:i+2]))[0] for i in range(0,bs,2)]); R=E.front(E.pre(X[:2]))[1]
    R=tuple(int(v) for v in R)
    def st(f):
        with torch.autocast('cuda',dtype=torch.float16): o=f(fr)
        (o.float()*torch.linspace(-1,1,768).cuda()).sum().backward()
    def gr(f): [setattr(p,'grad',None) for p in P]; st(f); return torch.cat([p.grad.flatten().float() for p in P])
    try:
        torch.cuda.reset_peak_memory_stats(); a=gr(tf); print('bs',bs,'eager train ms/clip %.1f'%(T(lambda:st(tf))/bs),'peak %.2f'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
        c=torch.compile(tf); t=time.time(); b=gr(c); print('  compile %.0fs'%(time.time()-t),'compiled %.1f'%(T(lambda:st(c))/bs),'grad cos %.6f norm ratio %.5f'%(float(torch.cosine_similarity(a,b,0)),float(b.norm()/a.norm())),'peak %.2f'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): print('  no-grad eager %.1f compiled %.1f'%(T(lambda:tf(fr))/bs,T(lambda:c(fr))/bs),flush=True)
    except torch.OutOfMemoryError: print('bs',bs,'OOM')
