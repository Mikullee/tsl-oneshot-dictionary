"""Corpus words that only ONE person signed but the CCU dictionary demonstrates (tools/moc_slice_extra.py kept words of two or more people only):
new training words (clip + demonstration), and questions about words without example clips when that person is held out.
Run from ~/oneshot-tsl (read only). usage: MOC_DIR=<corpus videos> python cut_single.py outdir   -> outdir/mocy/{vid/*.mp4,list.json}; then tools/dw_srv.py outdir/mocy/vid outdir/mocy/dw 1 0 1"""
import json, os, re, subprocess, collections, sys
from concurrent.futures import ThreadPoolExecutor
R = os.environ['MOC_DIR']; O = sys.argv[1] + '/mocy'; os.makedirs(O + '/vid', exist_ok=True); J = lambda p: json.load(open(p, encoding='utf-8'))
def b(n):
    n = re.sub(r'[\s，。！？、；：…,.!?;:~～「」『』]+$', '', n.strip()); return re.sub(r'\(地名\)$', '', re.sub(r'_[A-Z0-9]+$', '', n)).strip()
have = {x['word'] for n in ('mocw', 'mocx') for x in J(f'{n}/list.json')}; ccu = {b(n) for x in J('ccu_videos.json') for n in x['names']}; L = []; C = collections.Counter()
for f in sorted(os.listdir('moc_ann')):
    if not f.endswith('.json'): continue
    d = J('moc_ann/' + f); u = d['uuid']; p = f'{R}/moc_{u}.mp4'; who = [x.split(':')[1].strip() for x in (d.get('attr') or []) if '演繹' in x]
    if len(who) not in (1, 2) or not os.path.exists(p): C['skip unit'] += 1; continue
    for i, s in enumerate(d.get('apiData') or []):
        sp = (s.get('Speaker') or '').strip()
        if len(who) == 2 and sp not in ('L', 'R'): continue
        for j, w in enumerate(s.get('wordList') or []):
            g = b(w['Word'] or ''); a, e = int(w['T1']) / 1000, int(w['T2']) / 1000
            if g in have or g not in ccu: continue
            if not .2 <= e - a <= 6: C['length'] += 1; continue
            L.append({'key': f'{u}_{i:03d}_{j:03d}', 'word': g, 'unit': u, 'type': 'solo' if len(who) == 1 else 'duo', 'side': sp if len(who) == 2 else '', 'signer': who[0] if len(who) == 1 or sp == 'L' else who[1], 'unit_signers': who, 'start': a, 'end': e})
def run(x):
    o = f"{O}/vid/{x['key']}.mp4"
    if os.path.exists(o): return x
    crop = '' if x['type'] == 'solo' else 'crop=iw/2:ih*0.70:%s:ih*0.15,' % ('0' if x['side'] == 'L' else 'iw/2')
    c = ['nice', 'ffmpeg', '-v', 'error', '-y', '-threads', '1', '-ss', str(x['start']), '-t', str(x['end'] - x['start']), '-i', f"{R}/moc_{x['unit']}.mp4", '-an', '-vf', crop + "fps=15,scale='if(gt(iw,ih),min(720,iw),-2)':'if(gt(iw,ih),-2,min(720,ih))'", '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-f', 'mp4', o + '.t']   # same settings as tools/moc_slice_extra.py
    r = subprocess.run(c, capture_output=True, text=True)
    if r.returncode or not os.path.exists(o + '.t') or not os.path.getsize(o + '.t'): return None
    os.replace(o + '.t', o); return x
with ThreadPoolExecutor(6) as ex: K = [k for k in ex.map(run, L) if k]
json.dump(K, open(O + '/list.json', 'w', encoding='utf-8'), ensure_ascii=False); print(dict(C), 'wanted', len(L), 'cut', len(K), 'words', len({k['word'] for k in K}), 'people per word', collections.Counter(collections.Counter(w for w, _ in {(k['word'], k['signer']) for k in K}).values()), 'clips per person', collections.Counter(k['signer'] for k in K).most_common())
