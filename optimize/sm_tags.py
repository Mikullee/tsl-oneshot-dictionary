"""Splits sm_all.npz (ext_signmatch.py) into the files the scoring reads. usage: python sm_tags.py sm_all.npz embdir [fold ...]
tags mb (encoder), mc (clip end for everything), md (dictionary end for everything), mx (demonstrations: dictionary end, everything else: clip end, as the authors use it) + fold.
Same clips and order as f<fold>_*.npz; the mean of dictionary and training clips is taken off, otherwise votes with other models are useless."""
import sys, os, numpy as np
A = np.load(sys.argv[1]); D = sys.argv[2]; at = {k: i for i, k in enumerate(A['k'])}; Z = {n: A[n] for n in 'bcd'}
for f in sys.argv[3:] or '01234':
    K = {n: np.load(f'{D}/f{f}_{n}.npz')['k'] for n in ('ccu', 'q', 'qx', 'tr', 'trx', 'g')}; I = {n: np.array([at.get(k.split('|')[-1], -1) for k in v]) for n, v in K.items()}; print(f, {n: f'{(i < 0).sum()} of {len(i)} missing' for n, i in I.items()}, flush=True)
    for t, dem, oth in (('mb', 'b', 'b'), ('mc', 'c', 'c'), ('md', 'd', 'd'), ('mx', 'd', 'c')):
        g = lambda s, i: np.where((i < 0)[:, None, None], np.nan, Z[s][i]); m0, m1 = np.nanmean(g(dem, I['ccu']), (0, 1)), np.nanmean(g(oth, np.r_[I['tr'], I['trx']]), (0, 1)); m0, m1 = (m0, m1) if dem != oth else ((m0 + m1) / 2,) * 2
        for n, i in I.items(): e = g(dem, i) - m0 if n == 'ccu' else g(oth, i) - m1; np.savez(f'{D}/{t}{f}_{n}.npz', e=(e[:, :1] if n in ('tr', 'trx') else e).astype(np.float32), k=K[n])
