"""How far can the vocabulary grow, and how many held-out clips can check it?"""
import json,re,os,collections
J=lambda p:json.load(open(p,encoding='utf-8')); b=lambda n: re.sub(r'\(地名\)$','',re.sub(r'_[A-Z0-9]+$','',n.strip())).strip()
V=[x for x in J('ccu_videos.json') if os.path.exists(f"dw/ccu/{x['key']}.npz")]; fam=collections.defaultdict(list); [fam[w].append(x['key']) for x in V for w in {b(n) for n in x['names']}]
W={x['word'] for x in J('vocab1000.json')}; TS={x['signer'] for x in J('split.json')['test']}; X=[x for x in J('mocx/list.json') if x['end']-x['start']>=.3]
print('CCU words',len(fam),'videos',len(V)); I=[x for x in X if x['word'] in fam]; print('extra clips',len(X),'with a CCU video',len(I),'words',len({x['word'] for x in I}),'| not test signer',sum(x['signer'] not in TS for x in I),len({x['word'] for x in I if x['signer'] not in TS}))
g=collections.defaultdict(set); [g[w].update(s) for s in J('ccu_groups.json') for w in s]
print('extra words in CCU that are a listed synonym of a current word',sum(bool(g[w]&W) for w in {x['word'] for x in I}))
c=collections.Counter(x['word'] for x in X if x['word'] not in fam); print('no CCU video: words',len(c),c.most_common(40))
c=collections.Counter(x['word'] for x in I); print('top extra',c.most_common(40))
L=J('mocw/list.json'); print('mocw clips',len(L),'clips/word median',sorted(collections.Counter(x['word'] for x in L).values())[500])
cnt=J('moc_counts.json'); new=[w for w in fam if w not in W]; print('CCU words not in vocab',len(new),'seen in corpus',sum(w in cnt for w in new),'>=2 signers',sum(cnt.get(w,[0,0])[1]>=2 for w in new))
