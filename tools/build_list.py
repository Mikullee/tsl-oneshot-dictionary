import json,glob,os,sys,collections
api=sys.argv[1]; out=sys.argv[2]
ents=[]
for f in glob.glob(api+'/*.json'):
    try: d=json.load(open(f))
    except Exception: continue
    for r in d.get('Record') or []: ents.append(r)
vids=collections.OrderedDict()
for r in sorted(ents,key=lambda r:r['id']):
    if not r.get('video_url'): continue
    v=vids.setdefault(r['video_url'],{'key':f"v{len(vids):04d}",'video_url':r['video_url'],'ids':[],'names':[],'segments':0})
    v['ids'].append(r['id']); v['names'].append(r['name'])
    v['segments']=max(v['segments'],sum(1 for k in range(1,6) if r.get(f'location{k}')))
json.dump(list(vids.values()),open(out,'w'),ensure_ascii=False)
print('entries',len(ents),'with video',sum(1 for r in ents if r.get('video_url')),'distinct videos',len(vids))
print('segments dist',collections.Counter(v['segments'] for v in vids.values()))
