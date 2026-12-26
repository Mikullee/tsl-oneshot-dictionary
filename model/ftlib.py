"""Shared pieces: person-normalised clips with optional augmentation, encoder split into frozen front and trainable tail."""
import sys,os,random,numpy as np,cv2,torch,json
sys.path.insert(0,'model')
from logos_embed import model,wins,MEAN,STD
cv2.setNumThreads(1)
def geom(p):
    with np.load(p) as z: k,s=z['k'],z['s']
    ok=(s[:,5]>.3)&(s[:,6]>.3)
    if ok.sum()<2:
        if ok.sum()==0: return None
    sh=(k[ok,5]+k[ok,6])/2; sw=np.median(np.linalg.norm(k[ok,5]-k[ok,6],axis=1)); c=np.median(sh,0); up=np.zeros(len(k),bool)
    for w in(9,10): up|=(s[:,w]>.3)&(k[:,w,1]<c[1]+1.25*sw)
    i=np.where(up)[0]; a,b=(max(i[0]-2,0),min(i[-1]+3,len(k))) if len(i)>=5 else (0,len(k))
    return c[0],c[1]+.3*sw,3.4*sw,int(a),int(b)
def frames(vid,g,step,rng=None):
    """Same maths as logos2.py when rng is None."""
    cx,cy,S,a,b=g
    if rng: cx+=rng.uniform(-.06,.06)*S; cy+=rng.uniform(-.06,.06)*S; S*=rng.uniform(.88,1.15); a=max(0,a+rng.randint(-2,2)); b=b+rng.randint(-2,2); b=max(b,a+3)
    rot=rng.uniform(-6,6) if rng else 0; r=224/S; M=cv2.getRotationMatrix2D((cx,cy),rot,r); M[:,2]+=np.array([112-cx,112-cy]); M=M.astype(np.float32)
    c=cv2.VideoCapture(vid); o=[]; j=0
    while c.grab():
        if j%step==0 and a<=j//step<b: f=c.retrieve()[1]; f=cv2.GaussianBlur(f,(0,0),.5/r) if r<.6 else f; o.append(cv2.warpAffine(f,M,(224,224),flags=cv2.INTER_LINEAR,borderValue=(114,)*3)[:,:,::-1])
        j+=1
    if not o: return None
    x=np.stack(o)
    if rng:
        n=len(x); m=max(3,round(n*rng.uniform(.75,1.35))); x=x[np.linspace(0,n-1,m).round().astype(int)]
        x=np.clip(x.astype(np.float32)*rng.uniform(.75,1.25)+rng.uniform(-18,18),0,255).astype(np.uint8)
        if rng.random()<.3: x=x[:,:,::-1]
    return x
def to32(x,rng=None):
    n=len(x); a=0 if n<=32 else (rng.randint(0,n-32) if rng else (n-32)//2); return x[np.minimum(np.arange(a,a+32),n-1)]
class Enc:
    def __init__(s,k):
        s.m,_=model(); s.k=k; s.m.requires_grad_(False); s.me,s.sd=MEAN.cuda(),STD.cuda()
        s.mods=[*s.m.blocks[16-k:],s.m.norm3]
        for q in s.mods: q.requires_grad_(True)
    def pre(s,x): return (torch.from_numpy(np.ascontiguousarray(x)).cuda(non_blocking=True).permute(0,4,1,2,3).float()-s.me)/s.sd
    @torch.no_grad()
    def front(s,x):
        x,r=s.m.patch_embed(x); x=torch.cat((s.m.cls_token.expand(len(x),-1,-1),x),1)
        for b in s.m.blocks[:16-s.k]: x,r=b(x,r)
        return x,r
    def tail(s,x,r):
        for b in s.m.blocks[16-s.k:]: x,r=b(x,r)
        return s.m.norm3(x)[:,0].clone()
    def params(s): return [p for q in s.mods for p in q.parameters()]
    def state(s): return {n:p.detach().cpu().clone() for n,p in s.m.named_parameters() if p.requires_grad}
    def load(s,st): s.m.load_state_dict(st,strict=False)
    @torch.no_grad()
    def clip(s,x,bs=4):
        """mean over windows, as in the released evaluation"""
        N=len(x); X=np.stack([x[np.minimum(np.arange(a,a+32),N-1)] for a in wins(N)]); o=[]
        with torch.autocast('cuda',dtype=torch.float16):
            for i in range(0,len(X),bs): o.append(s.tail(*s.front(s.pre(X[i:i+bs]))).float())
        return torch.cat(o).mean(0)
VOC=json.load(open('vocab1000.json',encoding='utf-8')); DK=[(v,i) for i,x in enumerate(VOC) for v in x['videos']]; WI={x['word']:i for i,x in enumerate(VOC)}
def item_dict(v): return f'ccu/vid/{v}.mp4',f'dw/ccu/{v}.npz',2
def item_moc(k): return f'mocw/vid/{k}.mp4',f'dw/mocw/{k}.npz',1
