"""Logos MViTv2-S window embeddings. usage: viddir outdir step [ckpt]
Each clip -> 15 fps frames, fit into 300 square (pad 114), centre 224, windows of 32 frames, stride 8."""
import sys,os,time,threading,queue
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import cv2,numpy as np,torch
from mvit import MViT
cv2.setNumThreads(1); BS=2
def model(ck='weights/logos_autsl_wlasl_model.pth'):
    s=torch.load(ck,map_location='cpu',weights_only=True)['state_dict']; m=MViT(arch='small',dim_mul_in_attention=False)
    r=m.load_state_dict({k[9:]:v for k,v in s.items() if k.startswith('backbone.')},strict=False); print(r,flush=True); return m.eval().cuda(),s
def frames(p,st):
    c=cv2.VideoCapture(p); o=[]; j=0
    while c.grab():
        if j%st==0:
            f=c.retrieve()[1]; h,w=f.shape[:2]; a=300/max(h,w); f=cv2.resize(f,(round(w*a),round(h*a)),interpolation=cv2.INTER_AREA); h,w=f.shape[:2]
            g=np.full((300,300,3),114,np.uint8); g[(300-h)//2:(300-h)//2+h,(300-w)//2:(300-w)//2+w]=f; o.append(g[38:262,38:262,::-1])
        j+=1
    return np.stack(o) if o else None
def wins(n,L=32,S=8): return [0] if n<=L else sorted(set(range(0,n-L+1,S))|{n-L})
MEAN=torch.tensor([140.99762122,129.92701646,125.25081198]).view(1,3,1,1,1); STD=torch.tensor([62.07248248,62.94645644,61.42221137]).view(1,3,1,1,1)
if __name__=='__main__':
    V,O,st=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.makedirs(O,exist_ok=True); m,_=model(*sys.argv[4:5]); me,sd=MEAN.cuda(),STD.cuda(); q=queue.Queue(8)
    todo=[f for f in sorted(os.listdir(V)) if f.endswith('.mp4') and not f.startswith('tmp') and not os.path.exists(f'{O}/{f[:-4]}.npz')]; print(len(todo),flush=True); nt=4
    def load(i):
        for f in todo[i::nt]:
            x=frames(f'{V}/{f}',st); 
            if x is None: print('EMPTY',f,flush=True)
            else: q.put((f,x))
        q.put(None)
    [threading.Thread(target=load,args=(i,),daemon=True).start() for i in range(nt)]; end=n=0; t=time.time()
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16):
        while end<nt:
            z=q.get()
            if z is None: end+=1; continue
            f,x=z; N=len(x); w=wins(N); X=np.stack([x[np.minimum(np.arange(a,a+32),N-1)] for a in w]); e=[]
            for a in range(0,len(X),BS):
                b=(torch.from_numpy(X[a:a+BS]).cuda().permute(0,4,1,2,3).float()-me)/sd
                out=m(b)[-1]; e.append((out[1] if isinstance(out,(list,tuple)) else out).float().cpu().numpy())
            np.savez(f'{O}/{f[:-4]}.npz',e=np.concatenate(e),w=np.array(w),n=N); n+=1
            if n in(10,100) or n%500==0: print(n,'%.1f clips/s'%(n/(time.time()-t)),flush=True)
    print('DONE',n,flush=True)
