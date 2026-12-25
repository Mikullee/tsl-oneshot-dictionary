import sys,os,time,torch,numpy as np
sys.path[:0]=['tools',os.path.dirname(os.path.abspath(__file__))]; from ftlib import *; import fastattn; fastattn.patch()
torch.cuda.set_per_process_memory_fraction(.05); E=Enc(8); x=E.pre(np.random.randint(0,255,(1,32,224,224,3),np.uint8))
from torch.profiler import profile,ProfilerActivity
def st(f):
    with torch.autocast('cuda',dtype=torch.float16): o=E.tail(*f)
    o.float().sum().backward()
def T(fn,n=6): fn(); torch.cuda.synchronize(); t=time.time(); [fn() for _ in range(n)]; torch.cuda.synchronize(); return 1000*(time.time()-t)/n
with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
    f=E.front(x); print('ms/clip front %.1f tail %.1f'%(T(lambda:E.front(x)),T(lambda:E.tail(*f)))); y,r=E.m.patch_embed(x); y=torch.cat((E.m.cls_token.expand(1,-1,-1),y),1)
    for i,b in enumerate(E.m.blocks): print(i,'%.1f'%T(lambda:b(y,r),3),end=' | '); y,r=b(y,r)
    print(); 
print('tail train %.1f'%T(lambda:st(f)))
with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16),profile(activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU]) as p: E.front(x); torch.cuda.synchronize()
print(p.key_averages().table(sort_by='self_cuda_time_total',row_limit=14,max_name_column_width=40)[:6000])
