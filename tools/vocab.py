import json,re,os,csv,numpy as np
b=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip()
V=[x for x in json.load(open('ccu_videos.json',encoding='utf-8')) if os.path.exists(f"logos2/ccu/{x['key']}.npz")]
E=np.stack([np.load(f"logos2/ccu/{x['key']}.npz")['e'].mean(0) for x in V]); E-=E.mean(0); E/=np.linalg.norm(E,axis=1,keepdims=True); S=E@E.T; np.fill_diagonal(S,-1)
B=[{b(n) for n in x['names']} for x in V]; G={}
for i,g in enumerate(json.load(open('ccu_groups.json',encoding='utf-8'))):
    for w in g: G.setdefault(w,set()).add(i)
cnt=json.load(open('moc_counts.json',encoding='utf-8'))
fam={}
for i,s in enumerate(B):
    for w in s: fam.setdefault(w,[]).append(i)
words=sorted(fam,key=lambda w:(-cnt.get(w,[0,0])[1],-cnt.get(w,[0,0])[0],w)); out=[]; vids=[]; ug=set()
for w in words:
    v=fam[w]; g=G.get(w,set())
    if g&ug or (vids and S[np.ix_(v,vids)].max()>.7): continue
    out.append(w); vids+=v; ug|=g
print('selectable words',len(out),'videos',len(vids)); 
for N in (1000,1500,2000): print(N,'with moc>=2 signers',sum(cnt.get(w,[0,0])[1]>=2 for w in out[:N]),'any moc',sum(w in cnt for w in out[:N]),'videos',sum(len(fam[w]) for w in out[:N]))
with open('candidate_words.csv','w',encoding='utf-8-sig',newline='') as f:
    c=csv.writer(f); c.writerow(['順序','詞','中正影片數','文化部出現次數','文化部演繹者數(約)','中正影片編號'])
    for i,w in enumerate(out[:2000],1): c.writerow([i,w,len(fam[w]),*cnt.get(w,[0,0]),' '.join(V[k]['key'] for k in fam[w])])
