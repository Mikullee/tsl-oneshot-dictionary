"""Quality filter (pose only, never model answers) and signer-disjoint split. -> split.json (locked)"""
import json,os,zlib,random,collections,hashlib,numpy as np
L=json.load(open('mocw/list.json',encoding='utf-8')); C=collections.Counter()
def qc(x):
    p=f"dw/mocw/{x['key']}.npz"
    if not os.path.exists(p): return 'no_pose'
    with np.load(p) as z: s=z['s']; k=z['k']; W,H=z['size']
    hand=((s[:,91:112].mean(1)>=.3)|(s[:,112:133].mean(1)>=.3)).mean(); body=((s[:,[0,5,6]]>.3).all(1)).mean()
    if body<.8: return 'body'
    if hand<.5: return 'no_hand'
    sh=k[:,[5,6],0]
    if (sh.min()<0) or (sh.max()>W): return 'cropped'
    return 'ok'
for x in L: x['qc']=qc(x); x['dur']=x['end']-x['start']; C[x['type'],x['qc']]+=1
print('qc',dict(C))
n=collections.Counter(x['signer'] for x in L); S=sorted([s for s in n if n[s]>=100],key=lambda s:int(s)); r=random.Random(20261215); r.shuffle(S); TE,VA=set(S[:5]),set(S[5:8]); TR=set(n)-TE-VA
HW={x['word'] for x in json.load(open('vocab1000.json',encoding='utf-8')) if zlib.crc32(('hold'+x['word']).encode())%5==0}
out=dict(train=[],val=[],test=[])
for x in L:
    u=set(x['unit_signers']); bad=x['qc']!='ok'
    if x['signer'] in TE:
        if x['dur']>=.3 and not x['used_before']: out['test'].append(x)   # failed-qc clips kept, flagged
    elif u&TE: C['mixed_drop']+=1
    elif x['signer'] in VA:
        if not bad and x['dur']>=.3: out['val'].append(x)
    elif u&VA: C['mixed_drop']+=1
    elif bad or x['word'] in HW: C['train_drop_qc_or_heldout']+=1
    else: out['train'].append(x)
def cap(a,k,key):
    r.shuffle(a); c=collections.Counter(); o=[]
    for x in a:
        if c[key(x)]<k: c[key(x)]+=1; o.append(x)
    return sorted(o,key=lambda x:x['key'])
for t in('test','val'): out[t]=cap(out[t],3,lambda x:(x['word'],x['signer']))
# train: prefer signer diversity, at most 20 per word
by=collections.defaultdict(lambda: collections.defaultdict(list))
for x in out['train']: by[x['word']][x['signer']].append(x)
tr=[]
for w,d in by.items():
    for v in d.values(): r.shuffle(v)
    o=[]
    while len(o)<20 and any(d.values()):
        for v in d.values():
            if v and len(o)<20: o.append(v.pop())
    tr+=o
out['train']=sorted(tr,key=lambda x:x['key'])
us={t:{x['unit'] for x in out[t]} for t in out}; sg={t:{x['signer'] for x in out[t]} for t in out}
assert not us['train']&(us['test']|us['val']) and not us['val']&us['test']; assert not sg['train']&(sg['test']|sg['val']) and not sg['val']&sg['test']
assert not {s for x in out['train'] for s in x['unit_signers']}&(TE|VA); assert not {x['word'] for x in out['train']}&HW
for t,a in out.items(): print(t,len(a),'words',len({x['word'] for x in a}),'signers',sorted(sg[t],key=int),collections.Counter(x['type'] for x in a),'heldout-word clips',sum(x['word'] in HW for x in a),'untrained words',len({x['word'] for x in a}-{x['word'] for x in out['train']}),'qc ok',sum(x['qc']=='ok' for x in a))
print('heldout words',len(HW),{str(k):v for k,v in C.items() if not isinstance(k,tuple)})
assert not os.path.exists('split.json'),'split is locked'
json.dump({'heldout_words':sorted(HW),**out},open('split.json','w',encoding='utf-8'),ensure_ascii=False); print('sha256',hashlib.sha256(open('split.json','rb').read()).hexdigest()[:16]); os.chmod('split.json',0o444)
