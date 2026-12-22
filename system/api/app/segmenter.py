"""瀏覽器送來的畫面解析，以及自動切段。

自動切段的規則：
1. 雙手放低（低於「肩膀往下 1.25 個肩寬」）或放到畫面外，停 1 秒 → 校準完成。
2. 手舉起來 0.13 秒 → 開始一段。
3. 手放回原位 0.35 秒 → 結束並辨識；超過 5 秒也會強制結束。
"""
import base64
import binascii

import numpy as np

SEED_SEC = 1.0
START_HOLD = 0.13
END_HOLD = 0.35
MAX_SEGMENT = 5.0
COOLDOWN = 0.67
MAX_FRAMES = 300          # 一次最多收的畫面數（約 10 秒）
MAX_IMAGE = 400_000       # 單張 JPEG 上限


def _points(a, n):
    if isinstance(a, dict):
        a = a.get("landmarks")
    if not isinstance(a, list) or len(a) != n:
        return None
    a = np.asarray(a, np.float32)
    return a if a.shape == (n, 3) and np.isfinite(a).all() else None


def parse(frames, last=None):
    """把瀏覽器的一批畫面轉成辨識需要的欄位。last：上一批最後的時間，用來保證時間遞增。"""
    if not isinstance(frames, list) or len(frames) > MAX_FRAMES:
        raise ValueError("frames 格式錯誤或數量過多")
    out = []
    for i, e in enumerate(frames):
        if not isinstance(e, dict):
            raise ValueError("frames 格式錯誤")
        t = float(e.get("timestamp", i / 30))
        if not np.isfinite(t):
            raise ValueError("時間格式錯誤")
        t = t if last is None or t > last else last + 1e-3
        last = t
        pose = _points(e.get("pose"), 33)
        hands = [h for h in (_points(x, 21) for x in (e.get("hands") or [])[:2] if isinstance(x, dict)) if h is not None]
        size = e.get("size") or (640, 480)
        w, h = float(size[0]), float(size[1])
        shoulders = np.full((2, 2), np.nan)
        wrists = np.full((2, 2), np.nan)
        vis = np.zeros(2)
        if pose is not None:
            shoulders = pose[[11, 12], :2] * [w, h]
            wrists = pose[[15, 16], :2] * [w, h]
            vis = np.asarray(e.get("wv") or (1, 1), float)[:2]
            wrists[vis < 0.3] = np.nan
        img = e.get("img")
        data = None
        if img:
            if not isinstance(img, str) or len(img) > MAX_IMAGE * 4 // 3 + 64:
                raise ValueError("畫面太大")
            try:
                data = base64.b64decode(img.split(",")[-1], validate=True)
            except (binascii.Error, ValueError):
                raise ValueError("畫面格式錯誤") from None
        out.append(dict(t=t, img=data, sh=shoulders, wr=wrists, vis=vis, H=h,
                        hand_y=[float(x[0, 1]) * h for x in hands]))
    return out, last


class AutoSegmenter:
    def __init__(self):
        self.state = "CALIBRATING"
        self.ready = False
        self.rest_since = self.up_since = self.down_since = None
        self.cooldown_until = 0.0
        self.buffer, self.segment = [], []

    @staticmethod
    def raised(f):
        """手有沒有舉起來；看不到肩膀時回傳 None（不確定）"""
        if not np.isfinite(f["sh"]).all():
            return None
        width = np.linalg.norm(f["sh"][0] - f["sh"][1])
        line = f["sh"][:, 1].mean() + 1.25 * width
        wrist_up = (f["wr"][f["vis"] > 0.5, 1] < min(line, 0.9 * f["H"])).any()  # 看不到的手腕會被猜在畫面底邊，所以留 10%
        hand_up = (np.array(f["hand_y"]) < min(line, 0.97 * f["H"])).any()
        return bool(wrist_up or hand_up)

    def add(self, f):
        """加入一格；完成一段時回傳 (畫面清單, 結束原因)"""
        t, up = f["t"], self.raised(f)
        if not self.ready:
            if up is False:
                self.rest_since = t if self.rest_since is None else self.rest_since
                if t - self.rest_since >= SEED_SEC:
                    self.ready, self.state = True, "IDLE"
            else:
                self.rest_since = None
            return None
        self.buffer = [x for x in self.buffer if t - x["t"] <= START_HOLD + 0.25] + [f]
        if self.state == "COOLDOWN":
            if t < self.cooldown_until:
                return None
            self.state = "IDLE"
        if self.state == "IDLE":
            if not up:
                self.up_since = None
                return None
            self.up_since = t if self.up_since is None else self.up_since
            if t - self.up_since >= START_HOLD:
                self.segment = [x for x in self.buffer if x["t"] >= self.up_since - 0.15]
                self.state, self.down_since = "SIGNING", None
            return None
        self.segment.append(f)
        if t - self.segment[0]["t"] >= MAX_SEGMENT:
            return self._finish(t, t, "timeout")
        if up:
            self.down_since, self.state = None, "SIGNING"
            return None
        self.down_since = t if self.down_since is None else self.down_since
        self.state = "ENDING"
        return self._finish(self.down_since + 0.2, t, "hands_down") if t - self.down_since >= END_HOLD else None

    def _finish(self, end, now, reason):
        seg = [x for x in self.segment if x["t"] < end]
        self.state, self.up_since, self.segment = "COOLDOWN", None, []
        self.cooldown_until = now + (0.2 if reason == "hands_down" else COOLDOWN)
        return (seg, reason) if len(seg) > 3 and end - seg[0]["t"] >= 0.4 else None
