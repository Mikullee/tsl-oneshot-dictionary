"""Second opinion from SignMatch (Wong et al. 2026, arXiv 2609.01886, SignMatch Non-Commercial License; course research only, weights are not shared).
Made for our problem: find a sign in a dictionary from a clip of running signing. Same encoder as SignRep (ext_signrep.py), windows of 32 pictures; own minimal version, weights loaded as plain numbers.
Two ends of one 512-d space: "clip" (about 25-30 pictures per second, one linear layer) and "dictionary" (every second picture, windows every 16, two-way LSTM).
Run from ~/oneshot-tsl (read only). usage: python ext_signmatch.py outdir weights.pt 0 [part/parts]
 -> outdir/sm_all.npz: k, b (768, encoder at full rate), c (512, clip end), d (512, dictionary end), each plain / mirrored, for every clip outside the formal test (the model is fixed, so one run serves all folds)."""
import sys, os, csv, time, threading, queue, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from ext_signrep import encoder, pictures, w, J, DEV, DT, MEAN, STD, C30, O, SM
assert SM; torch.backends.cudnn.enabled = DEV == 'cuda'; EV = int(os.environ.get('EVERY', '1')); f32 = lambda k: w[k].float()
L = torch.nn.LSTM(512, 512, 2, bidirectional=True, batch_first=True).to(DEV); L.load_state_dict({k[32:]: v.float() for k, v in w.items() if k.startswith('projection_dict.projection_dict.')}); L.eval()


def wins(n):
    """windows of 32 every 16; edge pictures fill up, as in the published code"""
    t = 32 if n <= 32 else 32 + -(-(n - 32) // 16) * 16; l = (t - n) // 2; i = np.clip(np.arange(t) - l, 0, n - 1); return [i[a:a + 32] for a in range(0, t - 31, 16)]


def half(n): i = np.arange(0, n, 2); return i[np.linspace(0, len(i) - 1, 80).round().astype(int)] if len(i) > 80 else i


if __name__ == '__main__':
    FORMAL = {x['signer'] for x in J('split.json')['test']}; K42 = ['K42_%02d' % i for i in (29, 32, 33, 34, 36, 37, 4, 5, 6, 12, 13)]
    A = [(x['key'], f"ccu/vid/{x['key']}.mp4", f"dw/ccu/{x['key']}.npz", 2, 1) for x in J('ccu_videos.json')] + [(x['key'], f"bigq/vid/{x['key']}.mp4", f"dw/bigq/{x['key']}.npz", 1, 2) for x in J('bigq/list.json') if x['src'] in ('daily', 'moe')] + [(r['sample_id'], f"k42_small/{r['sample_id']}.mp4", f"dw/k42t/{r['sample_id']}.npz", 1, 2) for r in csv.DictReader(open('k42_manifest.csv', encoding='utf-8-sig')) if r['label_id'] in K42]
    T = {x['key']: x for f in range(5) for s in ('test', 'train') for x in J(f'cv/fold{f}.json')[s]}; T.update({x['key']: x for x in J('mocx/list.json') if x['end'] - x['start'] >= .3})
    if C30: A += [(k, None, None, 1, 1) for k, x in sorted(T.items()) if x['signer'] not in FORMAL and k in C30]
    A = A[::EV]; print('clips', len(A), flush=True); Q = queue.Queue(48); S = {}; buf, own = [], []; t0 = time.time()
    def feed():
        with ThreadPoolExecutor(6) as p:
            for a in range(0, len(A), 48): [Q.put(r) for r in p.map(pictures, A[a:a + 48])]
        Q.put(None)
    threading.Thread(target=feed, daemon=True).start()
    @torch.no_grad()
    def flush():
        x = torch.from_numpy(np.stack(buf)).to(DEV).permute(0, 4, 1, 2, 3).to(DT); x = (x - MEAN) / STD
        for m in (0, 1):
            z = encoder(x.flip(-1) if m else x)[2].cpu().numpy()
            for (k, h), v in zip(own, z): S.setdefault(k, {}).setdefault((h, m), []).append(v)
        buf.clear(); own.clear()
    n = 0
    while (r := Q.get()) is not None:
        it, x = r; n += 1
        if x is not None:
            for h, ix in ((0, np.arange(len(x))), (1, half(len(x)))):
                for i in wins(len(ix)): buf.append(x[ix[i]]); own.append((it[0], h)); len(buf) == 8 and flush()
        if n in (50, 500) or n % 2000 == 0: print(f'{n}/{len(A)} {time.time() - t0:.0f}s' + (f' peak {torch.cuda.max_memory_reserved() / 2**30:.2f}GB' if DEV == 'cuda' else ''), flush=True)
    if buf: flush()
    k = [a[0] for a in A]; R = {'b': np.full((len(k), 2, 768), np.nan, np.float32), 'c': np.full((len(k), 2, 512), np.nan, np.float32), 'd': np.full((len(k), 2, 512), np.nan, np.float32)}; nz = lambda v: F.normalize(v, dim=-1)
    with torch.no_grad():
        for i, a in enumerate(k):
            for m in (0, 1) if a in S else ():
                t = lambda h: torch.from_numpy(np.stack(S[a][h, m])).to(DEV); v = t(0); R['b'][i, m] = v.mean(0).cpu(); R['c'][i, m] = nz(nz(F.linear(v, f32('backbone.fc.1.weight'), f32('backbone.fc.1.bias'))).mean(0)).cpu()
                h = L(F.linear(t(1), f32('projection_dict.lin.weight'), f32('projection_dict.lin.bias'))[None])[1][0]; R['d'][i, m] = nz(F.linear(torch.cat([h[-2, 0], h[-1, 0]]), f32('projection_dict.proj.weight'), f32('projection_dict.proj.bias'))).cpu()
    np.savez(f'{O}/sm_all.npz', k=np.array(k), **R); print('ALLDONE', f'{time.time() - t0:.0f}s', 'without pictures', sum(a not in S for a in k), flush=True)
