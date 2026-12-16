import json,random,collections,cv2,numpy as np,os,sys
L=json.load(open('mocw/list.json',encoding='utf-8')); V=json.load(open('vocab1000.json',encoding='utf-8'))
print(L[0]); print(V[0]); print(collections.Counter(x['type'] for x in L),len({x['word'] for x in L}))
src=open('tools/split1000.py',encoding='utf-8').read().split('for x in L: x[')[0]; exec(src)
for x in L: x['qc']=qc(x)
print(collections.Counter((x['type'],x['qc']) for x in L))
d=[x['end']-x['start'] for x in L]; print('dur pct',np.percentile(d,[5,25,50,75,95]))
def fr(p,n=6):
    c=cv2.VideoCapture(p); F=[]
    while 1:
        o,f=c.read()
        if not o: break
        F.append(f)
    if not F: return np.zeros((150,n*130,3),np.uint8)
    o=[]
    for i in np.linspace(0,len(F)-1,n).astype(int):
        f=F[i]; s=min(130/f.shape[1],150/f.shape[0]); g=cv2.resize(f,None,fx=s,fy=s); b=np.zeros((150,130,3),np.uint8); b[:g.shape[0],:g.shape[1]]=g; o.append(b)
    return np.hstack(o)
keys=lambda w:[y for y in V if y['word']==w]
r=random.Random(1); os.makedirs('sheets',exist_ok=True)
for t,n in(('solo',50),('duo',30)):
    A=[x for x in L if x['type']==t and x['qc']=='ok' and x['end']-x['start']>=.3]; r.shuffle(A)
    for p in range(0,n,10):
        R=[]
        for i,x in enumerate(A[p:p+10]):
            print(t,p+i,x['word'],x['key'],round(x['end']-x['start'],2),x['side'])
            e=keys(x['word']); vids=e[0]['videos']
            a=fr(f"mocw/vid/{x['key']}.mp4"); bs=[fr(f"ccu/vid/{v}.mp4",5) for v in vids[:2]]
            while len(bs)<2: bs.append(np.zeros((150,650,3),np.uint8))
            cv2.putText(a,str(p+i),(3,25),0,.9,(0,0,255),2); R.append(np.hstack([a,np.full((150,8,3),255,np.uint8)]+bs))
        cv2.imwrite(f'sheets/{t}_{p}.jpg',np.vstack(R),[1,80])
