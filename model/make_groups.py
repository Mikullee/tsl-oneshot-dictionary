"""word_groups.txt + words.json -> groups.json for the dictionary page: [[category, [word, ...], heading], ...], common words first. usage: make_groups.py words.json out.json"""
import sys, json, os, re
ALIAS = {'line': 'LINE', 'Line': 'LINE', 'LINE (通訊軟體)': 'LINE', '李(姓)': '李'}
clean = lambda t: ALIAS.get(t) or re.sub(r'\+\+$|\?$|_[A-Z](?=\()|\(指人\)', '', t)   # same rule as clean() in app.js: "買++" (the sign made twice) is shown as 買
W = [w['text'] for w in json.load(open(sys.argv[1], encoding='utf-8'))]; W = list(dict.fromkeys(map(clean, W))); rank = {w: i for i, w in enumerate(W)}; seen, out, dup, unknown = {}, [], [], []
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'word_groups.txt'), encoding='utf-8'):
    if l[0] == '#' or not l.strip(): continue
    if l[0] == '=': head = l[1:].strip(); continue
    name, ws = l.rstrip('\n').split('|'); own = []
    for w in dict.fromkeys(clean(x) for x in ws.split()):
        if w not in rank: unknown.append(w)
        elif w in seen: dup.append((w, seen[w], name))
        else: seen[w] = name; own.append(w)
    out.append([name, sorted(own, key=rank.get), head])
rest = [w for w in W if w not in seen]
print('words', len(W), 'placed', len(seen), '\nnot placed:', ' '.join(rest), '\ntwice:', dup, '\nnot in the dictionary:', len(unknown)); print({n: len(w) for n, w, _ in out})
json.dump(out, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')) if not rest else sys.exit('some words have no category')
