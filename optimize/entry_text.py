"""What the dictionary writes about every sign (place, hand shape, how to sign it) as numbers, one row per demonstration video.
Input: one JSON record per line from the public dictionary API (tools/fetch_entries.py), stays on the lab machine. "A+B" descriptions also get the text of the parts.
usage: entries.jsonl ccu_videos.json out.npz   -> key, x (rows of unit length per block: place, hand shape, words of the description), names"""
import sys, json, re, collections, numpy as np
base = lambda n: re.sub(r'\(地名\)$', '', re.sub(r'(_[A-Z0-9]+)+$', '', n.strip())).strip()
E, NM = {}, {}
for l in open(sys.argv[1], encoding='utf-8'): x = json.loads(l); E[x['id']] = x; NM.setdefault(base(x['name']), x)
V = json.load(open(sys.argv[2], encoding='utf-8'))


def parts(x): p = re.split(r'[+＋]', re.sub(r'[。\s]', '', x.get('description') or '')); return [NM[base(q)] for q in p if base(q) in NM and NM[base(q)] is not x] if len(p) > 1 else []
def text(x, dep=0): return ' '.join([re.sub(r'\s', '', x.get('description') or '')] + ([text(p, dep + 1) for p in parts(x)] if dep < 2 else []))
def place(x): return [z for k in range(1, 6) if x.get(f'location{k}') for l in [x[f'location{k}']] for z in ('L' + l, f'L{min(k, 2)}:' + l, 'l' + l[0])]
def shape(x): return [z for k in range(1, 6) for j in (1, 2) if x.get(f'lo{k}_hs{j}') for h in [x[f'lo{k}_hs{j}']] for z in ('H' + h[:3], f'H{min(k, 2)}{j}:' + h[:3], 'h' + h, 'n' + h[0])]
def words(t): return [t[i:i + n] for n in (1, 2, 3, 4) for i in range(len(t) - n + 1) if not re.search(r'[，。；、：,;+＋（）()\s]', t[i:i + n])]


def block(S, least):
    c = collections.Counter(z for s in S for z in set(s)); u = sorted(z for z, n in c.items() if n >= least); i = {z: j for j, z in enumerate(u)}; M = np.zeros((len(S), len(u)), np.float32)
    for r, s in enumerate(S):
        for z, n in collections.Counter(s).items():
            if z in i: M[r, i[z]] = 1 + np.log(n)
    M *= np.log(len(S) / (M > 0).sum(0)); return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-6), u


if __name__ == '__main__':
    X = [next((E[i] for i in v['ids'] if i in E), {}) for v in V]; B = [block([place(x) for x in X], 3), block([shape(x) for x in X], 3), block([words(text(x)) if x else [] for x in X], 4)]
    np.savez_compressed(sys.argv[3], key=np.array([v['key'] for v in V]), x=np.concatenate([b for b, _ in B], 1).astype(np.float16), names=np.array([n for _, u in B for n in u]), part=np.repeat([0, 1, 2], [len(u) for _, u in B]))
    print(len(X), 'videos,', sum(map(bool, X)), 'with text,', [len(u) for _, u in B], 'features')
