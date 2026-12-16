"""results/logs/ft_*.log -> results/summary.csv (validation set, one row per run/epoch/scoring). Percentages are turned back into clip counts, then pooled."""
import re,glob,csv,os
rows=[]
for p in sorted(glob.glob('results/logs/ft_*.log')):
    run=os.path.basename(p)[3:-4]
    for l in open(p,encoding='utf-8'):
        m=re.match(r'\s*(\S+) (cos|cen|dc)\s+seen ([\d./]+) \(n=(\d+)\) untrained ([\d./]+) \(n=(\d+)\)',l)
        if not m: continue
        tag,sc,a,n,b,k=m.groups(); n,k=int(n),int(k); a=[float(x) for x in a.split('/')]; b=[float(x) for x in b.split('/')]
        allv=[round(100*(round(x*n/100)+round(y*k/100))/(n+k),1) for x,y in zip(a,b)]
        rows.append([run,tag,sc,*allv,*a,*b])
with open('results/summary.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['run','epoch','scoring']+[f'{g}_top{k}' for g in('all','trained_words','untrained_words') for k in(1,5,10)]); w.writerows(rows)
print(len(rows))
