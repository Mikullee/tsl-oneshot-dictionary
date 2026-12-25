"""辨識引擎：手語片段 → 768 維向量 → 和字典比對 → 前 10 名。

前處理與訓練時相同：依兩肩位置裁切成 224×224、裁掉手放下的頭尾。字典示範每秒 15 格；
使用者的手語打得比較快，所以依長短每秒 15～24 格（pace），鏡頭或手機給不到這麼多時，有多少用多少。
字典（每支示範影片的向量）由資料庫載入，新增詞彙後呼叫 load_dictionary() 即可生效。
模型資料夾有 dictionary_site.npz 時（optimize/build_site.py 產生）：比對前先校正向量（乘 W，讓因人而異的差別影響變小），
意思相同的詞合成一列。沒有這個檔就和原本一樣。
"""
import os
import threading

import cv2
import numpy as np
import torch

from .nets.mvit import MViT

FPS = 15.0
WINDOW = 32
MEAN = torch.tensor([140.99762122, 129.92701646, 125.25081198]).view(1, 3, 1, 1, 1)
STD = torch.tensor([62.07248248, 62.94645644, 61.42221137]).view(1, 3, 1, 1, 1)


def windows(n, length=WINDOW, stride=8):
    """長片段切成多個 32 格的視窗，向量取平均"""
    return [0] if n <= length else sorted(set(range(0, n - length + 1, stride)) | {n - length})


def pace(sec, camera, length=WINDOW):
    """使用者的片段每秒取幾格：1.3 秒以內 24 格，更長的剛好放滿一個視窗，最少 15 格；不超過鏡頭實際給的（camera）"""
    return max(FPS, min(24.0, max(FPS, length / max(sec, 1e-6)), camera))


def geometry(shoulders, wrists):
    """shoulders, wrists: (T, 2, 2) 像素座標，缺值為 NaN。
    回傳 (中心 x, 中心 y, 邊長, 起, 迄)；看不到肩膀時回傳 None。"""
    ok = np.isfinite(shoulders).all((1, 2))
    if not ok.any():
        return None
    width = np.median(np.linalg.norm(shoulders[ok, 0] - shoulders[ok, 1], axis=1))
    center = np.median(shoulders[ok].mean(1), 0)
    if width < 4:
        return None
    # 手腕高於「肩膀往下 1.25 個肩寬」才算在比，前後各留一點
    raised = (np.nan_to_num(wrists[:, :, 1], nan=1e9) < center[1] + 1.25 * width).any(1)
    idx = np.where(raised)[0]
    T = len(shoulders)
    start, end = (max(idx[0] - 2, 0), min(idx[-1] + 3, T)) if len(idx) >= 5 else (0, T)
    return center[0], center[1] + 0.3 * width, 3.4 * width, int(start), int(end)


def crop(frame, g):
    cx, cy, size = g[:3]
    r = 224 / size
    m = np.float32([[r, 0, 112 - r * cx], [0, r, 112 - r * cy]])
    if r < 0.6:
        frame = cv2.GaussianBlur(frame, (0, 0), 0.5 / r)
    return cv2.warpAffine(frame, m, (224, 224), flags=cv2.INTER_LINEAR, borderValue=(114,) * 3)[:, :, ::-1]


class Engine:
    def __init__(self, model_dir, temperature=0.064, gpu_gb=3.0):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb / total))
        base = torch.load(os.path.join(model_dir, "logos_autsl_wlasl_model.pth"), map_location="cpu", weights_only=True)["state_dict"]
        net = MViT(arch="small", dim_mul_in_attention=False)
        net.load_state_dict({k[9:]: v for k, v in base.items() if k.startswith("backbone.")}, strict=False)
        tail = torch.load(os.path.join(model_dir, "logos_tsl_tail.pt"), map_location="cpu", weights_only=True)
        unexpected = net.load_state_dict(tail, strict=False).unexpected_keys
        assert not unexpected, unexpected
        self.net = net.eval().to(self.device).requires_grad_(False)
        self.mean, self.std = MEAN.to(self.device), STD.to(self.device)
        self.temperature = temperature
        self.calib, self.group = None, {}
        site = os.path.join(model_dir, "dictionary_site.npz")
        if os.path.exists(site):
            z = np.load(site)
            if "W" in z:
                self.calib, self.temperature = z["W"].astype(np.float32), float(z["temperature"])
            self.group = dict(zip(z["words"].tolist(), z["group"].tolist()))
        self.lock = threading.Lock()
        self.dict_lock = threading.Lock()
        self.matrix = np.zeros((0, 768), np.float32)
        self.video_word = np.zeros(0, int)
        self.video_keys, self.word_ids, self.word_text, self.word_row = [], [], [], np.zeros(0, int)

    # ── 字典 ──
    def unit(self, v):
        """校正（有 W 時）並縮成長度 1。v: (N, 768)"""
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        if self.calib is None:
            return v
        v = v @ self.calib
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def load_dictionary(self, rows):
        """rows: [(word_id, word_text, video_key, embedding bytes)]"""
        ids = sorted({r[0] for r in rows})
        index = {w: i for i, w in enumerate(ids)}
        text = {r[0]: r[1] for r in rows}
        m = np.stack([np.frombuffer(r[3], np.float32) for r in rows]) if rows else np.zeros((0, 768), np.float32)
        m = self.unit(m)
        same = {}                             # 意思相同的詞是同一列
        row = np.array([same.setdefault(("g", self.group[text[w]]) if text[w] in self.group else ("w", w), len(same)) for w in ids], int)
        with self.dict_lock:
            self.matrix, self.video_word = m, np.array([index[r[0]] for r in rows])
            self.video_keys = [r[2] for r in rows]
            self.word_ids, self.word_text, self.word_row = ids, [text[w] for w in ids], row

    # ── 向量 ──
    @torch.inference_mode()
    def embed(self, clip):
        """clip: (T, 224, 224, 3) RGB uint8"""
        n = len(clip)
        x = np.stack([clip[np.minimum(np.arange(a, a + WINDOW), n - 1)] for a in windows(n)])
        out = []
        half = self.device == "cuda"
        with self.lock, torch.autocast(self.device, dtype=torch.float16, enabled=half):
            for i in range(0, len(x), 2):
                b = torch.from_numpy(np.ascontiguousarray(x[i:i + 2])).to(self.device).permute(0, 4, 1, 2, 3).float()
                b = (b - self.mean) / self.std
                y, size = self.net.patch_embed(b)
                y = torch.cat((self.net.cls_token.expand(len(y), -1, -1), y), 1)
                for block in self.net.blocks:
                    y, size = block(y, size)
                out.append(self.net.norm3(y)[:, 0].float())
        return torch.cat(out).mean(0).cpu().numpy().astype(np.float32)

    def top(self, emb, k=10):
        with self.dict_lock:
            m, vw, keys, ids, text, row = self.matrix, self.video_word, self.video_keys, self.word_ids, self.word_text, self.word_row
        if not len(m):
            return []
        sim = m @ self.unit(emb[None])[0]
        word_sim = np.full(len(ids), -1.0)
        np.maximum.at(word_sim, vw, sim)      # 一個詞有多種打法時，取最像的那支
        lead = np.full(row.max() + 1, -1)     # 每列用最像的那個詞代表
        for i in np.argsort(-word_sim, kind="stable"):
            if lead[row[i]] < 0:
                lead[row[i]] = i
        p = np.full(len(ids), -np.inf)
        p[lead] = (word_sim[lead] - word_sim.max()) / self.temperature
        p = np.exp(p)
        p /= p.sum()
        result = []
        for i in lead[np.argsort(-word_sim[lead], kind="stable")][:k]:
            j = np.where(vw == i)[0]
            j = j[np.argsort(-sim[j])]
            also = [a for a in np.where(row == row[i])[0] if a != i]
            result.append(dict(word_id=ids[i], text=text[i], also=[text[a] for a in also], also_ids=[ids[a] for a in also], prob=round(float(p[i]), 4),
                               similarity=round(float(word_sim[i]), 4), videos=[keys[a] for a in j]))
        return result

    # ── 前處理 ──
    @staticmethod
    def frames(items, dense=False):
        """items: [{t, img(JPEG bytes), sh, wr}] → 裁切後的畫面；失敗時回傳 (None, 原因)。
        dense：使用者打的手語（每秒 15～24 格），否則每秒 15 格（字典示範）"""
        imgs = [f for f in items if f["img"] is not None]
        if len(imgs) < 3:
            return None, "畫面太少"
        t = np.array([f["t"] for f in imgs])
        n = max(3, int(round((t[-1] - t[0]) * FPS)) + 1)
        pick = np.abs(t[None] - np.linspace(t[0], t[-1], n)[:, None]).argmin(1)
        chosen = [imgs[i] for i in pick]
        g = geometry(np.stack([f["sh"] for f in chosen]), np.stack([f["wr"] for f in chosen]))
        if g is None:
            return None, "看不到兩邊肩膀"
        pick = pick[g[3]:g[4]]
        if dense:
            sec = len(pick) / FPS
            rate = pace(sec, (len(t) - 1) / max(t[-1] - t[0], 1e-6))
            if rate > FPS:                    # 同一段時間改取多一點畫面
                a = t[0] + g[3] / FPS
                want = np.linspace(a, min(a + sec - 1 / rate, t[-1]), max(3, int(round(sec * rate))))
                pick = np.abs(t[None] - want[:, None]).argmin(1)
        cache = {}
        for i in pick:
            if i not in cache:
                im = cv2.imdecode(np.frombuffer(imgs[i]["img"], np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    return None, "畫面格式錯誤"
                cache[i] = crop(im, g)
        return np.stack([cache[i] for i in pick]), None

    def predict(self, items, k=10):
        clip, err = self.frames(items, dense=True)
        if clip is None:
            return None, err, 0
        return self.top(self.embed(clip), k), None, len(clip)
