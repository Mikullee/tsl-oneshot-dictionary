"""Cut MOC units into one clip per annotated word OUTSIDE the 1,000-word dictionary that >=2 people signed (15 fps, max side 720).
Dialogue units are split-screen: Speaker L/R selects the half; L = performer 1, R = performer 2.
-> mocx/vid/<key>.mp4, mocx/list.json. Resumable."""
import json,os,re,subprocess,collections
from concurrent.futures import ThreadPoolExecutor
R=os.environ.get('MOC_DIR','moc_videos'); O='mocx'; os.makedirs(O+'/vid',exist_ok=True)
def b(n):
    n=re.sub(r'[\s，。！？、；：…,.!?;:~～「」『』]+$','',n.strip()); return re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n)).strip()
W={x['word'] for x in json.load(open('vocab1000.json',encoding='utf-8'))}; C=collections.Counter(); L=[]
used=collections.defaultdict(list)
for q in json.load(open('bigq/list.json',encoding='utf-8')):
    if q['src']=='moc': used[os.path.basename(q['file'])[4:-4]].append((q['start'],q['end']))
for f in sorted(os.listdir('moc_ann')):
    if not f.endswith('.json'): continue
    d=json.load(open('moc_ann/'+f,encoding='utf-8')); u=d['uuid']; p=f'{R}/moc_{u}.mp4'
    who=[x.split(':')[1].strip() for x in (d.get('attr') or []) if '演繹' in x]; t='solo' if len(who)==1 else 'duo' if len(who)==2 else 'other'; C['unit_'+t]+=1
    if t=='other' or not os.path.exists(p): C['skip_unit']+=1; continue
    for i,s in enumerate(d.get('apiData') or []):
        sp=(s.get('Speaker') or '').strip()
        if t=='duo' and sp not in('L','R'): C['duo_no_speaker']+=len(s.get('wordList') or []); continue
        for j,w in enumerate(s.get('wordList') or []):
            g=b(w['Word'] or ''); a,e=int(w['T1'])/1000,int(w['T2'])/1000
            if g in W or not g: C['in_vocab']+=1; continue
            if e-a<.2: C['short_'+t]+=1; continue
            if e-a>6: C['long_'+t]+=1; continue
            L.append({'key':f'{u}_{i:03d}_{j:03d}','word':g,'unit':u,'type':t,'side':sp if t=='duo' else '','signer':who[0] if t=='solo' or sp=='L' else who[1],'unit_signers':who,'start':a,'end':e,
                      'used_before':any(min(e,y)-max(a,x)>.1 for x,y in used[u])})
sg=collections.defaultdict(set); [sg[x['word']].add(x['signer']) for x in L]; L=[x for x in L if len(sg[x['word']])>1]
import random; random.Random(0).shuffle(L); n=collections.Counter(); K=[]
for x in L:
    n[x['word'],x['signer']]+=1
    if n[x['word'],x['signer']]<=8: K.append(x)
L=K
def run(x):
    o=f"{O}/vid/{x['key']}.mp4"
    if os.path.exists(o): return x
    crop='' if x['type']=='solo' else "crop=iw/2:ih*0.70:%s:ih*0.15,"%('0' if x['side']=='L' else 'iw/2')
    c=['nice','ffmpeg','-v','error','-y','-threads','1','-ss',str(x['start']),'-t',str(x['end']-x['start']),'-i',f"{R}/moc_{x['unit']}.mp4",'-an','-vf',crop+"fps=15,scale='if(gt(iw,ih),min(720,iw),-2)':'if(gt(iw,ih),-2,min(720,ih))'",'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-f','mp4',o+'.t']
    r=subprocess.run(c,capture_output=True,text=True)
    if r.returncode or not os.path.exists(o+'.t') or not os.path.getsize(o+'.t'): return None
    os.replace(o+'.t',o); return x
with ThreadPoolExecutor(8) as ex: K=[k for k in ex.map(run,L) if k]
json.dump(K,open(O+'/list.json','w',encoding='utf-8'),ensure_ascii=False)
print(dict(C)); print('wanted',len(L),'cut',len(K),collections.Counter(k['type'] for k in K),'words',len({k['word'] for k in K}),'signers',len({k['signer'] for k in K}),'used_before',sum(k['used_before'] for k in K))
