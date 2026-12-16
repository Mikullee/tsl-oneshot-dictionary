import numpy as np,json,collections
z=np.load("final1000_ranks.npz",allow_pickle=True); V=json.load(open("vocab1000.json",encoding="utf-8")); S,w,r,b,top=z["set"],z["word"],z["ft"],z["base_cos"],z["top"]; tw={x["word"] for x in json.load(open("split.json",encoding="utf-8"))["train"]}
for n,m in (("B",np.char.startswith(S,"B")),("daily",S=="A-daily"),("k42",S=="A-knee42")):
    print(n,"found",(r[m]<=10).sum(),"missed",(r[m]>10).sum(),"fixed",((b>10)&(r<=10)&m).sum(),"broken",((b<=10)&(r>10)&m).sum(),"missed but top50",((r>10)&(r<=50)&m).sum())
    d=collections.defaultdict(list); [d[x].append((a,c)) for x,a,c in zip(w[m],b[m],r[m])]
    q=sorted(((sum(c==1 for _,c in v)-sum(a==1 for a,_ in v),k,len(v),sum(a==1 for a,_ in v),sum(c==1 for _,c in v),sum(a<=10 for a,_ in v),sum(c<=10 for _,c in v)) for k,v in d.items())); print(" worst",q[:6])
m=np.char.startswith(S,"B"); e=(S=="B2")&(r>1); print("B2 top1-wrong",e.sum(),"to trained",np.mean([V[i]["word"] in tw for i in top[e,0]]))
c=collections.Counter((x,V[i]["word"]) for x,i in zip(w[m&(r>1)],top[m&(r>1),0])); print(c.most_common(12))
for j in (1,5,10): 
    print(j,"per-word mean",np.mean([(b[m&(w==x)]<=j).mean() for x in set(w[m])]),np.mean([(r[m&(w==x)]<=j).mean() for x in set(w[m])]))
print("MRR",(1/b[m]).mean(),(1/r[m]).mean())
