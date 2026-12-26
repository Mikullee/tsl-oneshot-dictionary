"""DWPose raw keypoints for every mp4 in a folder. usage: viddir outdir step(1|2) shard nshard"""
import torch
import sys,os,time,threading,queue
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'be'))
import cv2,numpy as np,onnxruntime as ort
from detector import inference_detector
from pose import preprocess,postprocess
cv2.setNumThreads(2)
D='dwonnx'; PV=[('CUDAExecutionProvider',{'gpu_mem_limit':1500*2**20,'arena_extend_strategy':'kSameAsRequested'}),'CPUExecutionProvider']
so=ort.SessionOptions(); so.log_severity_level=3
det=ort.InferenceSession(D+'/yolox_l.onnx',so,providers=PV); pose=ort.InferenceSession(D+'/dw-ll_ucoco_384.onnx',so,providers=PV)
V,O,st,i,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); os.makedirs(O,exist_ok=True)
inp=pose.get_inputs()[0]; print(pose.get_providers(),inp.shape,flush=True); h,w=inp.shape[2:]; q=queue.Queue(4)
def load():
    for f in sorted(x for x in os.listdir(V) if x.endswith('.mp4') and not x.startswith('tmp'))[i::n]:
        o=f"{O}/{f[:-4]}.npz"
        if os.path.exists(o): continue
        c=cv2.VideoCapture(f"{V}/{f}"); fr=[]; j=0
        while c.grab():
            if j%st==0: fr.append(c.retrieve()[1])
            j+=1
        if fr: q.put((o,fr))
        else: print('EMPTY',f,flush=True)
    q.put(None)
threading.Thread(target=load,daemon=True).start(); t=time.time(); N=F=0
while (x:=q.get()) is not None:
    o,fr=x; bs=[]
    for k in sorted({len(fr)//4,len(fr)//2,3*len(fr)//4}):
        b=inference_detector(det,fr[k])
        if b is not None and len(b): b=np.asarray(b); bs.append(b[np.argmax((b[:,2]-b[:,0])*(b[:,3]-b[:,1]))][:4])
    H,W=fr[0].shape[:2]; bs=np.array(bs).reshape(-1,4); box=np.array([*bs[:,:2].min(0),*bs[:,2:].max(0)]) if len(bs) else np.array([0,0,W,H])
    Ks=[];Ss=[]; B=8 if not isinstance(inp.shape[0],int) else 1
    for a in range(0,len(fr),B):
        im,ce,sc=zip(*[(p[0][0],p[1][0],p[2][0]) for p in (preprocess(f,[box],(w,h)) for f in fr[a:a+B])])
        sx,sy=pose.run(None,{inp.name:np.stack(im).transpose(0,3,1,2).astype(np.float32)})
        for m in range(len(im)):
            k,s=postprocess([(sx[m:m+1],sy[m:m+1])],(w,h),[ce[m]],[sc[m]]); Ks.append(k[0]); Ss.append(s[0])
    np.savez_compressed(o+'.tmp.npz',k=np.array(Ks,np.float32),s=np.array(Ss,np.float32),box=box,size=(W,H)); os.replace(o+'.tmp.npz',o); N+=1;F+=len(fr)
    if N in (5,20) or N%200==0: print(N,F,'%.1f fps'%(F/(time.time()-t)),flush=True)
print('DONE',N,F,flush=True)
