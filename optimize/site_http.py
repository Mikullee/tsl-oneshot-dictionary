"""Home recordings sent the way the web page sends them. usage: beta_http.py base_url n"""
import sys, json, base64, time, os, cv2, numpy as np, urllib.request
B, N = sys.argv[1], int(sys.argv[2]); O = os.path.expanduser('~/oneshot-tsl/')
def call(p, d=None): return json.load(urllib.request.urlopen(urllib.request.Request(B + p, None if d is None else json.dumps(d).encode(), {'Content-Type': 'application/json', 'User-Agent': 'Mozilla/5.0'}), timeout=60))
W = call('/api/words'); have = {w['text'] for w in W}; print('words', len(W), 'videos', len({v['key'] for w in W for v in w['videos']}), 'with file', sum(all(v['local'] for v in w['videos']) for w in W))
L = [x for x in json.load(open(O + 'bigq/list.json', encoding='utf-8')) if x['src'] == 'daily' and x['word'] in have]; L = L[::max(1, len(L) // N)][:N]; R, T, S = [], [], []
for i, x in enumerate(L):
    k = np.load(f"{O}dw/bigq/{x['key']}.npz"); k, s = k['k'], k['s']; c = cv2.VideoCapture(f"{O}bigq/vid/{x['key']}.mp4"); F = []
    for t in range(len(k)):
        ok, f = c.read()
        if not ok: break
        h, w = f.shape[:2]; r = min(1, 640 / w); f = cv2.resize(f, None, fx=r, fy=r, interpolation=cv2.INTER_AREA); P = [[0, 0, 0]] * 33
        for a, b in ((11, 5), (12, 6), (15, 9), (16, 10)): P[a] = [float(k[t, b, 0] / w), float(k[t, b, 1] / h), 0.]
        F.append(dict(timestamp=t / 15, pose=P, hands=[], wv=[float(s[t, 9]), float(s[t, 10])], size=[f.shape[1], f.shape[0]], img=base64.b64encode(cv2.imencode('.jpg', f, [1, 80])[1]).decode()))
    q = f'betatest{os.getpid():08d}'; h = len(F) // 2; call('/api/segment', dict(session=q, seg=i, target_id=None, frames=F[:h])); t0 = time.time(); d = call('/api/segment', dict(session=q, seg=i, target_id=None, frames=F[h:], end=True, end_t=None, reason='hands_down'))['result']; T.append(time.time() - t0); S.append(d.get('ms', 0))
    R.append(next((j + 1 for j, a in enumerate(d['top']) if x['word'] in (a['text'], *a['also'])), 99))
R = np.array(R); print('clips', len(R), 'top1/5/10', [round(100 * (R <= j).mean(), 1) for j in (1, 5, 10)], 'answer after s: median %.2f max %.2f | server ms median %.0f' % (np.median(T), max(T), np.median(S)))
