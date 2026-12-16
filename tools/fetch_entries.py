import json, time, urllib.request, sys, os
from concurrent.futures import ThreadPoolExecutor
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def get(i):
    p = f"{out}/{i}.json"
    if os.path.exists(p): return
    for t in range(3):
        try:
            with urllib.request.urlopen(f"https://twtsl.ccu.edu.tw/api/querySearch?id={i}&lang=zh", timeout=30) as r:
                open(p, "wb").write(r.read()); time.sleep(0.1); return
        except Exception as e:
            time.sleep(2 * (t + 1))
    print("fail", i, file=sys.stderr)
with ThreadPoolExecutor(4) as ex: list(ex.map(get, range(1, 3700)))
