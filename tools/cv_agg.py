"""usage: scoring(cos|cen|dc) -> pooled 5-fold results with signer- and word-bootstrap intervals"""
import json,sys,numpy as np
m=sys.argv[1]; R=[json.load(open(f'ft/cv{k}_ranks.json',encoding='utf-8')) for k in range(5)]; F=lambda g:np.concatenate([np.array(g(r)) for r in R]); a0,b=F(lambda r:r['base']['cos']),F(lambda r:r['ft'][m]); am=F(lambda r:r['base'][m]); s,w,seen=F(lambda r:r['signer']),F(lambda r:r['word']),F(lambda r:r['seen']); fo=F(lambda r:[0]*0+[R.index(r)]*len(r['word'])); rg=np.random.default_rng(0); out={}
solo=[x for x in set(w) if len(set(s[w==x]))==1]
def ci(x,g,N=4000): u,i=np.unique(g,return_inverse=True); n=np.bincount(i); d=np.bincount(i,x.astype(float)); j=rg.integers(0,len(u),(N,len(u))); return np.percentile(100*d[j].sum(1)/n[j].sum(1),[2.5,97.5])
def wide(x,k): return max((ci(x,s[k]),ci(x,w[k])),key=lambda c:c[1]-c[0])
for n,k in {'all':s==s,'trained words':seen,'untrained words':~seen}.items():
    print(f'## {n}: clips {k.sum()} words {len(set(w[k]))} signers {len(set(s[k]))}'); o=out[n]={'n':int(k.sum()),'words':len(set(w[k]))}
    for j in(1,5,10):
        x,y,z=a0[k]<=j,b[k]<=j,am[k]<=j; c=wide(y*1.-x,k); e=wide(y,k); o[f'top{j}']=[100*x.mean(),100*z.mean(),100*y.mean(),*e,*c]; print(f'  top{j}: original {100*x.mean():.1f} (same scoring {100*z.mean():.1f}) -> tuned {100*y.mean():.1f} [{e[0]:.1f},{e[1]:.1f}]  change {100*(y.mean()-x.mean()):+.1f} [{c[0]:+.1f},{c[1]:+.1f}]')
for q in range(5): k=fo==q; print('fold',q,k.sum(),f'top10 {100*(a0[k]<=10).mean():.1f} -> {100*(b[k]<=10).mean():.1f}')
g=[(100*(b[s==x]<=10).mean()-100*(a0[s==x]<=10).mean()) for x in sorted(set(s))]; print('signers improved',sum(x>0 for x in g),'of',len(g),'min/max change',round(min(g),1),round(max(g),1)); pw=[((a0[w==x]<=10).mean(),(b[w==x]<=10).mean()) for x in sorted(set(w))]; print('per-word mean top10',100*np.mean(pw,0)); out['per_word']=(100*np.mean(pw,0)).tolist()
json.dump(out,open('cv_result.json','w'),indent=1); np.savez('cv_pooled.npz',a0=a0,b=b,s=s,w=w,seen=seen)
