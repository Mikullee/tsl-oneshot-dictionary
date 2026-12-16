"""Fetch word-level annotations of all MOC corpus units, slowly and resumably -> moc_ann/<uuid>.json"""
import json,os,time,urllib.request
R=os.environ.get('MOC_DIR','moc_videos'); O='moc_ann'; os.makedirs(O,exist_ok=True); bad=[]
for u in json.load(open(R+'/moc_manifest.json',encoding='utf-8')):
    p=f'{O}/{u}.json'
    if os.path.exists(p): continue
    for t in range(3):
        try:
            q=urllib.request.Request('https://tslcorpus.moc.gov.tw/api/corpus/findCorpusDetailByUuid',json.dumps({'uuid':u}).encode(),{'Content-Type':'application/json'})
            d=json.load(urllib.request.urlopen(q,timeout=30))['data']; assert d['uuid']==u
            json.dump(d,open(p+'.t','w',encoding='utf-8'),ensure_ascii=False); os.replace(p+'.t',p); break
        except Exception as e: err=e; time.sleep(5*(t+1))
    else: bad.append((u,str(err)))
    time.sleep(1)
print('have',len([f for f in os.listdir(O) if f.endswith('.json')]),'bad',bad)
