import sys,os,time,copy,torch,numpy as np
sys.path[:0]=['tools',os.path.dirname(os.path.abspath(__file__))]; from ftlib import *; import fastattn; fastattn.patch()
torch.cuda.set_per_process_memory_fraction(.05); E=Enc(8); L=[item_moc(x['key']) for x in json.load(open('cv/fold0.json'))['train'][:8]]; X=[to32(frames(i[0],geom(i[1]),i[2]))[None] for i in L]; N=lambda a:torch.nn.functional.normalize(a.float(),dim=-1)
def T(fn,n=12): fn(); fn(); torch.cuda.synchronize(); t=time.time(); [fn() for _ in range(n)]; torch.cuda.synchronize(); return 1000*(time.time()-t)/n
ac=lambda: torch.autocast('cuda',dtype=torch.float16)
def full(fr,pre):
    o=[]
    for x in X:
        y,r=fr(pre(x))
        with ac(): o.append(E.tail(y,r))
    return N(torch.cat(o))
with torch.no_grad():
    def f0(x):
        with ac(): return E.front(x)
    x=E.pre(X[0]); a=full(f0,E.pre); print('autocast front %.1f'%T(lambda:f0(x)),flush=True)
    F=copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed,*E.m.blocks[:8]])).half(); ct=E.m.cls_token.half()
    def f1(x):
        y,r=F[0](x.half()); y=torch.cat((ct.expand(len(y),-1,-1),y),1)
        for b in F[1:]: y,r=b(y,r)
        return y,r
    b=full(f1,E.pre); print('pure half front %.1f'%T(lambda:f1(x)),'min cos %.6f'%float((a*b).sum(1).min()),flush=True)
    g=torch.compile(f1); t=time.time(); g(x); print('compile s %.0f'%(time.time()-t),flush=True); b=full(g,E.pre); print('compiled half front %.1f'%T(lambda:g(x)),'min cos %.6f'%float((a*b).sum(1).min()),flush=True)
