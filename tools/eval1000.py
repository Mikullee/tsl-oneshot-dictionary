"""Frozen final test: original Logos vs fine-tuned, same 1,000-word dictionary, same clips. Runs once.
usage: k state.pt alpha scoring(cos|cen) [--dry]   (--dry scores the validation set instead)"""
import sys,json,os,csv,collections,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'tools'); from ftlib import *
k,st,al,mode=int(sys.argv[1]),sys.argv[2],float(sys.argv[3]),sys.argv[4]; dry='--dry' in sys.argv
assert dry or not os.path.exists('final1000.json'),'test already used'
torch.cuda.set_per_process_memory_fraction(5/(torch.cuda.get_device_properties(0).total_memory/2**30)); sp=json.load(open('split.json',encoding='utf-8')); tw={x['word'] for x in sp['train']}; Q=[]
for x in sp['val' if dry else 'test']: Q.append(dict(set='B1' if x['word'] in tw else 'B2',word=x['word'],signer=x['signer'],qc=x['qc']=='ok',it=item_moc(x['key'])))
if not dry:
    for q in json.load(open('bigq/list.json',encoding='utf-8')):
        if q['word'] in WI and q['src'] in('daily','moe'): Q.append(dict(set={'daily':'A-daily','moe':'C-moe'}[q['src']],word=q['word'],signer=q['signer'],qc=True,it=(f"bigq/vid/{q['key']}.mp4",f"dw/bigq/{q['key']}.npz",1)))
    W={'K42_29':'台北','K42_32':'台中','K42_33':'台南','K42_34':'高雄','K42_36':'宜蘭','K42_37':'花蓮','K42_04':'謝謝','K42_05':'對不起','K42_06':'再見','K42_12':'可以','K42_13':'不可以'}
    for r in csv.DictReader(open('k42_manifest.csv',encoding='utf-8-sig')):
        w=W.get(r['label_id'])
        if w in WI: Q.append(dict(set='A-knee42',word=w,signer=r['signer_id'],qc=True,it=(f"k42_small/{r['sample_id']}.mp4",f"dw/k42t/{r['sample_id']}.npz",1)))
pool=ThreadPoolExecutor(8)
def get(it):
    g=geom(it[1]) if os.path.exists(it[1]) else None
    return frames(it[0],g,it[2]) if g else None
def enc(E,its):
    o=[]
    for a in range(0,len(its),64):
        for x in pool.map(get,its[a:a+64]): o.append(E.clip(x).cpu().numpy() if x is not None else np.full(768,np.nan,np.float32))
    return np.stack(o)
dw=np.array([i for _,i in DK]); t=np.array([WI[q['word']] for q in Q]); n2=lambda e:e/np.linalg.norm(e,axis=1,keepdims=True)
def rank(E,m):
    d=enc(E,[item_dict(v) for v,_ in DK]); q=enc(E,[x['it'] for x in Q])
    if m=='cen': q,d=q-d.mean(0),d-d.mean(0)
    s=n2(q)@n2(d).T; w=np.full((len(q),len(VOC)),-9.); np.maximum.at(w.T,dw,s.T); bad=~np.isfinite(s).all(1); g=w[np.arange(len(q)),t]; r=(w>=g[:,None]).sum(1); r[bad]=len(VOC)   # unreadable clip = miss
    return r,d,w,int(bad.sum())
E=Enc(k); st0=E.state(); base={m:rank(E,m) for m in('cos','cen')}; f=torch.load(st,weights_only=True); new={n:(1-al)*st0[n]+al*f[n] for n in st0}; E.load(new); ft=rank(E,mode); print('unreadable',base['cos'][3],ft[3])
S=np.array([q['set'] for q in Q]); sg=np.array([str(q['signer']) for q in Q]); wd=np.array([q['word'] for q in Q]); qc=np.array([q['qc'] for q in Q]); rng=np.random.default_rng(0); out={}
def boot(a,b,w,s,N=4000):
    """paired bootstrap over words and, for >=5 signers, signers (the wider interval is reported)"""
    r=[]
    for grp in ([w] if len(set(s))<5 else [w,s]):
        u,i=np.unique(grp,return_inverse=True); n=np.bincount(i); d=np.bincount(i,b.astype(float)-a.astype(float)); j=rng.integers(0,len(u),(N,len(u))); r.append(np.percentile(100*d[j].sum(1)/n[j].sum(1),[2.5,97.5]))
    return max(r,key=lambda c:c[1]-c[0])
def show(nm,m):
    if not m.any(): return
    print(f'## {nm}: {m.sum()} clips, {len(set(wd[m]))} words, {len(set(sg[m]))} signers'); o={'n':int(m.sum()),'words':len(set(wd[m]))}
    for bm in('cos','cen'): print(f'   original ({bm})  '+' / '.join(f'{100*(base[bm][0][m]<=j).mean():.1f}' for j in(1,5,10)))
    print('   fine-tuned      '+' / '.join(f'{100*(ft[0][m]<=j).mean():.1f}' for j in(1,5,10)))
    for j in(1,5,10):
        for bm in('cos','cen'):
            a,b=base[bm][0][m]<=j,ft[0][m]<=j; c=boot(a,b,wd[m],sg[m]); o[f'top{j}_vs_{bm}']=[100*a.mean(),100*b.mean(),*c]; print(f'   top{j} change vs {bm}: {100*(b.mean()-a.mean()):+.1f} [{c[0]:+.1f},{c[1]:+.1f}]')
    out[nm]=o
for s in('B1','B2','A-daily','A-knee42','C-moe'):
    show(s,S==s)
    if s[0]=='B': show(s+' qc-passed',(S==s)&qc)
show('B all',(S=='B1')|(S=='B2'))
for s in sorted(set(sg[(S=='B1')|(S=='B2')])): m=((S=='B1')|(S=='B2'))&(sg==s); print('signer',s,m.sum(),'top10',f'{100*(base[mode][0][m]<=10).mean():.0f} -> {100*(ft[0][m]<=10).mean():.0f}')
if not dry:
    json.dump(out,open('final1000.json','w',encoding='utf-8'),ensure_ascii=False,indent=1); os.makedirs('release',exist_ok=True); torch.save(new,'release/logos_tsl_tail.pt'); np.savez('release/dictionary1000.npz',emb_finetuned=ft[1],emb_original=base[mode][1],videos=np.array([v for v,_ in DK]),words=np.array([VOC[i]['word'] for _,i in DK])); np.savez('final1000_ranks.npz',base_cos=base['cos'][0],base_cen=base['cen'][0],ft=ft[0],set=S,word=wd,signer=sg,qc=qc,key=np.array([q['it'][0] for q in Q]),top=np.argsort(-ft[2],1)[:,:10])
