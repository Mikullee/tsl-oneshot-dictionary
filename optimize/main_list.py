"""Splits the dictionary: main dictionary (at least one clip by somebody other than the dictionary signer) and the words shown apart as "more results". usage: main_list.py out.csv   (run where cv/, mocw/, mocx/ are)"""
import sys, csv, collections
from evalib import *
who = WHO
W = sorted(set(VOC) | set(CCU) | {w for w in who if len(who[w]) > 1 and w not in CCU and w not in VOC and not gesture(w)}); f = MERGE['A']; row = collections.defaultdict(list); [row[f(w)].append(w) for w in W]
def people(w): return len(set().union(*(who[a] for a in {w} | {a for k in VOC.get(w) or CCU.get(w, ()) for v in (k, *SIGNS['same'][k]) for a in NAMES[v]})))
R = sorted([(not MAIN(w), w not in VOC, -NX[w], w) for w in W])
with open(sys.argv[1], 'w', encoding='utf-8-sig', newline='') as h:
    c = csv.writer(h); c.writerow(['分區', '詞', '原本 1,000 詞', '別人的影片（支）', '來自幾個人', '有字典示範', '同列的其他名字'])
    for a, b, k, w in R: c.writerow(['更多結果' if a else '網站版' if VOC.get(w) or CCU.get(w) else '主字典（沒有示範可放）', w, '' if b else '是', -k, people(w), '有' if VOC.get(w) or CCU.get(w) else '無', '、'.join(x for x in row[f(w)] if x != w)])
m = [r[3] for r in R if not r[0]]; o = [r[3] for r in R if r[0]]
print('main', len(m), 'rows', len({f(w) for w in m}), 'of the 1000', sum(w in VOC for w in m), 'without demonstration', sum(not (VOC.get(w) or CCU.get(w)) for w in m), 'one person', sum(people(w) == 1 for w in m), '| more', len(o), 'of the 1000', sum(w in VOC for w in o), 'same meaning as a main word', sum(any(MAIN(x) for x in row[f(w)]) for w in o))
