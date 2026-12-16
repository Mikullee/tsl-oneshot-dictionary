"""Logos with DWPose-guided trimming + person-normalised crop. usage: viddir dwdir outdir step flip(0|1)"""
import sys,os,time,threading,queue
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import cv2,numpy as np,torch
from logos_embed import model,wins,MEAN,STD
V,DW,O,st,FL=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); os.makedirs(O,exist_ok=True); BS=2
def geom(p):
    with np.load(p) as z: k,s=z['k'],z['s']
    ok=(s[:,5]>.3)&(s[:,6]>.3)
    if ok.sum()<2: return None
    sh=(k[ok,5]+k[ok,6])/2; sw=np.median(np.linalg.norm(k[ok,5]-k[ok,6],axis=1)); c=np.median(sh,0)
    up=np.zeros(len(k),bool)
    for w in (9,10): up|=(s[:,w]>.3)&(k[:,w,1]<c[1]+1.25*sw)
    i=np.where(up)[0]; a,b=(max(i[0]-2,0),min(i[-1]+3,len(k))) if len(i)>=5 else (0,len(k))
    return c[0],c[1]+.3*sw,3.4*sw,a,b
def frames(p,g):
    cx,cy,S,a,b=g; c=cv2.VideoCapture(p); o=[]; j=0; r=224/S; M=np.float32([[r,0,112-r*cx],[0,r,112-r*cy]])
    while c.grab():
        if j%st==0 and a<=j//st<b: f=c.retrieve()[1]; f=cv2.GaussianBlur(f,(0,0),.5/r) if r<.6 else f; o.append(cv2.warpAffine(f,M,(224,224),flags=cv2.INTER_LINEAR,borderValue=(114,)*3)[:,:,::-1])
        j+=1
    return np.stack(o) if o else None
m,_=model(); me,sd=MEAN.cuda(),STD.cuda(); q=queue.Queue(8); nt=4
todo=[f[:-4] for f in sorted(os.listdir(V)) if f.endswith('.mp4') and os.path.exists(f'{DW}/{f[:-4]}.npz') and not os.path.exists(f'{O}/{f[:-4]}.npz')]; print(len(todo),flush=True)
def load(i):
    for f in todo[i::nt]:
        try: g=geom(f'{DW}/{f}.npz'); x=frames(f'{V}/{f}.mp4',g) if g else None
        except Exception as e: x=None; print('ERR',f,e,flush=True)
        if x is None: print('SKIP',f,flush=True)
        else: q.put((f,x,g))
    q.put(None)
[threading.Thread(target=load,args=(i,),daemon=True).start() for i in range(nt)]; end=n=0; t=time.time()
def emb(X):
    e=[]
    for a in range(0,len(X),BS):
        out=m((torch.from_numpy(X[a:a+BS].copy()).cuda().permute(0,4,1,2,3).float()-me)/sd)[-1]; e.append((out[1] if isinstance(out,(list,tuple)) else out).float().cpu().numpy())
    return np.concatenate(e)
with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16):
    while end<nt:
        z=q.get()
        if z is None: end+=1; continue
        f,x,g=z; N=len(x); w=wins(N); X=np.stack([x[np.minimum(np.arange(a,a+32),N-1)] for a in w]); d={'e':emb(X)}
        if FL: d['f']=emb(X[:,:,:,::-1])
        np.savez(f'{O}/{f}.npz',w=np.array(w),n=N,span=np.array(g),**d); n+=1
        if n in(20,100) or n%500==0: print(n,'%.1f clips/s'%(n/(time.time()-t)),flush=True)
print('DONE',n,flush=True)
