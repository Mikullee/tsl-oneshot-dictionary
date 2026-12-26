"""Home recordings -> JPEG pictures + shoulders/wrists -> the website's own code -> answers and time. usage: site_e2e.py site_package_dir(models + words.json + dictionary_site.npz) [n]"""
import sys, json, time, os, collections, cv2, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + '/../system/api'); from app.engine import Engine
m = sys.argv[1]; O = ''; E = Engine(m, gpu_gb=float(os.environ.get('GB', '2.2'))); W = json.load(open(f'{m}/words.json', encoding='utf-8')); z = np.load(f'{m}/dictionary_site.npz'); V = dict(zip(z['videos'].tolist(), z['emb_finetuned']))
E.load_dictionary([(i, w['text'], v['key'], V[v['key']].tobytes()) for i, w in enumerate(W) for v in w['videos']])
have = {w['text'] for w in W}; L = [x for x in json.load(open(O + 'bigq/list.json', encoding='utf-8')) if x['src'] == 'daily' and x['word'] in have][:int(sys.argv[2]) if len(sys.argv) > 2 else None]
def item(x):
    with np.load(f"{O}dw/bigq/{x['key']}.npz") as a: k, s = a['k'].astype(float), a['s']
    k[s <= .3] = np.nan; c = cv2.VideoCapture(f"{O}bigq/vid/{x['key']}.mp4"); o = []; t = 0
    while t < len(k):
        ok, f = c.read()
        if not ok: break
        r = min(1, 640 / f.shape[1]); f = cv2.resize(f, None, fx=r, fy=r, interpolation=cv2.INTER_AREA); o.append(dict(t=t / 15, img=cv2.imencode('.jpg', f, [1, 80])[1].tobytes(), sh=k[t, 5:7] * r, wr=k[t, 9:11] * r)); t += 1
    return o
ranks, T, bad, who, ws = [], [], collections.Counter(), [], []
for x in L:
    it = item(x); t = time.time(); r, err, n = E.predict(it, 10); T.append(time.time() - t)
    if r is None: bad[err] += 1; ranks.append(99)
    else: ranks.append(next((i + 1 for i, a in enumerate(r) if x['word'] in (a['text'], *a['also'])), 99))
    who.append(x['signer']); ws.append(x['word'])
r = np.array(ranks); T = np.array(T[5:]); P = lambda r: '/'.join(f'{100 * (r <= j).mean():.1f}' for j in (1, 5, 10)); print(m, 'clips', len(r), 'words', len(set(ws)), 'top', P(r), {p: P(r[np.array(who) == p]) for p in sorted(set(who))}, 'failed', dict(bad)); print('seconds median %.2f, 95%% %.2f, max %.2f; peak GB %.2f' % (np.median(T), np.percentile(T, 95), T.max(), (torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0) / 2**30)); json.dump(ranks, open(f'{H}/{m}{"" if torch.cuda.is_available() else "_cpu"}.json', 'w'))
