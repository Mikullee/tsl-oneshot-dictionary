"""台灣手語反查字典 API（FastAPI）。

辨識：POST /api/segment（即時：瀏覽器切段後陸續上傳）、POST /api/predict（手動切段、上傳影片）、POST /api/stream（舊版即時，伺服器切段）
詞彙：GET /api/words、GET /api/videos/{key}
帳號：POST /api/auth/register|login|logout、GET /api/auth/me
練習：GET /api/me/practice
管理：GET /api/admin/stats、POST /api/admin/words、DELETE /api/admin/words/{id}
"""
import json
import os
import re
import threading
import time
import secrets
from collections import defaultdict, deque

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import auth, db
from .engine import Engine
from .segmenter import AutoSegmenter, parse

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
CCU_VIDEO_DIR = os.environ.get("CCU_VIDEO_DIR", "/videos/ccu")
MEDIA_DIR = os.environ.get("MEDIA_DIR", "/data/media")
SEED_FILE = os.path.join(os.path.dirname(__file__), "..", "seed", "words.json")
MAX_SESSIONS = 60
SESSION_IDLE = 120
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "1") == "1"

app = FastAPI(title="台灣手語反查字典 API", docs_url=None, openapi_url=None, redoc_url=None)
engine: Engine | None = None
sessions: dict = {}
sessions_lock = threading.Lock()


# ── 啟動：連資料庫、第一次啟動時匯入字典與測試帳號、載入模型 ──
def seed():
    with db.cursor() as cur:
        cur.execute("SELECT COUNT(*) n FROM words")
        if cur.fetchone()["n"] == 0:
            site = os.path.exists(os.path.join(MODEL_DIR, "dictionary_site.npz"))   # 1,532 詞版（optimize/build_site.py）
            z = np.load(os.path.join(MODEL_DIR, "dictionary_site.npz" if site else "dictionary1000.npz"))
            emb = {str(k): v.astype(np.float32) for k, v in zip(z["videos"], z["emb_finetuned"])}
            for w in json.load(open(os.path.join(MODEL_DIR, "words.json") if site else SEED_FILE, encoding="utf-8")):
                cur.execute("INSERT INTO words (text, level, test_count, test_top1, test_top10, source) VALUES (%s,%s,%s,%s,%s,'ccu')",
                            (w["text"], w["level"], w["test_count"], w["test_top1"], w["test_top10"]))
                wid = cur.lastrowid
                for v in w["videos"]:
                    local = f"{v['key']}.mp4" if os.path.exists(os.path.join(CCU_VIDEO_DIR, f"{v['key']}.mp4")) else None
                    cur.execute("INSERT INTO sign_videos (word_id, video_key, label, ccu_path, local_file, embedding) VALUES (%s,%s,%s,%s,%s,%s)",
                                (wid, v["key"], v["label"], v["ccu_path"], local, emb[v["key"]].tobytes()))
        for role in ("admin", "user"):
            name, pw = os.environ.get(f"{role.upper()}_USERNAME"), os.environ.get(f"{role.upper()}_PASSWORD")
            if name and pw:
                cur.execute("SELECT id FROM users WHERE username=%s", (name,))
                if not cur.fetchone():
                    cur.execute("INSERT INTO users (username, password_hash, display_name, role) VALUES (%s,%s,%s,%s)",
                                (name, auth.hash_password(pw), "管理員" if role == "admin" else "測試使用者", role))


def reload_dictionary():
    with db.cursor() as cur:
        cur.execute("SELECT w.id, w.text, v.video_key, v.embedding FROM sign_videos v JOIN words w ON w.id=v.word_id ORDER BY v.id")
        rows = [(r["id"], r["text"], r["video_key"], r["embedding"]) for r in cur.fetchall()]
    engine.load_dictionary(rows)
    return len(rows)


@app.on_event("startup")
def startup():
    global engine
    if len(auth.SECRET) < 32:
        raise RuntimeError("SESSION_SECRET 至少要 32 個字元")
    os.makedirs(MEDIA_DIR, exist_ok=True)
    db.wait_ready()
    seed()
    engine = Engine(MODEL_DIR, temperature=float(os.environ.get("TEMPERATURE", "0.064")), gpu_gb=float(os.environ.get("GPU_GB", "3")))
    engine.embed(np.zeros((32, 224, 224, 3), np.uint8))  # 預熱
    print(f"ready: {reload_dictionary()} videos on {engine.device}", flush=True)


# ── 共用：使用者、頻率限制 ──
class Limiter:
    def __init__(self):
        self.hits = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key, limit, per):
        now = time.time()
        with self.lock:
            q = self.hits[key]
            while q and q[0] < now - per:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(429, "操作太頻繁，請稍後再試")
            q.append(now)


limiter = Limiter()


def client_ip(request: Request):
    return request.headers.get("x-real-ip") or (request.client.host if request.client else "?")


def current_user(request: Request):
    uid = auth.read_token(request.cookies.get(auth.COOKIE, ""))
    if uid is None:
        return None
    with db.cursor() as cur:
        cur.execute("SELECT id, username, display_name, role FROM users WHERE id=%s", (uid,))
        return cur.fetchone()


def require_user(user=Depends(current_user)):
    if not user:
        raise HTTPException(401, "請先登入")
    return user


def require_admin(user=Depends(require_user)):
    if user["role"] != "admin":
        raise HTTPException(403, "需要管理員權限")
    return user


@app.exception_handler(HTTPException)
def http_error(request, exc):
    return JSONResponse({"ok": False, "message": exc.detail}, status_code=exc.status_code)


@app.exception_handler(ValueError)
def value_error(request, exc):
    return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)


# ── 辨識 ──
def log_recognition(user, mode, top, frames, ms):
    with db.cursor() as cur:
        cur.execute("INSERT INTO recognitions (user_id, mode, top1_word_id, top1_prob, frames, latency_ms) VALUES (%s,%s,%s,%s,%s,%s)",
                    (user["id"] if user else None, mode, top[0]["word_id"], top[0]["prob"], frames, ms))
        return cur.lastrowid


def save_practice(user, target_id, top, rec_id):
    if not user or not target_id:
        return None
    rank = next((i + 1 for i, x in enumerate(top) if target_id in (x["word_id"], *x["also_ids"])), None)
    with db.cursor() as cur:
        cur.execute("SELECT id FROM words WHERE id=%s", (target_id,))
        if cur.fetchone():
            cur.execute("INSERT INTO practice_records (user_id, word_id, recognition_id, rank_in_top10) VALUES (%s,%s,%s,%s)",
                        (user["id"], target_id, rec_id, rank))
    return rank


def recognize(items, mode, user, target_id):
    t = time.time()
    top, err, used = engine.predict(items)
    ms = round(1000 * (time.time() - t))
    if not top:
        return dict(top=[], used=0, message=err, ms=ms)
    rec_id = log_recognition(user, mode, top, used, ms)
    return dict(top=top, used=used, ms=ms, rank=save_practice(user, target_id, top, rec_id))


class StreamIn(BaseModel):
    session: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    reset: bool = False
    frames: list = []
    target_id: int | None = None


@app.post("/api/stream")
def stream(body: StreamIn, request: Request, user=Depends(current_user)):
    limiter.check(("stream", client_ip(request)), 20, 1)
    now = time.time()
    with sessions_lock:
        for k in [k for k, v in sessions.items() if v["seen"] < now - SESSION_IDLE]:
            sessions.pop(k)
        s = sessions.get(body.session)
        if s is None or body.reset:
            if s is None and len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "目前使用人數太多，請稍後再試")
            s = sessions[body.session] = dict(seg=AutoSegmenter(), last=None, n=0, lock=threading.Lock())
        s["seen"] = now
    with s["lock"]:
        items, s["last"] = parse(body.frames, s["last"])
        results = []
        for f in items:
            done = s["seg"].add(f)
            if done:
                seg, reason = done
                s["n"] += 1
                results.append(dict(index=s["n"], reason=reason, seconds=round(seg[-1]["t"] - seg[0]["t"], 2),
                                    **recognize(seg, "auto", user, body.target_id)))
        seg = s["seg"]
        return dict(ok=True, calibrated=seg.ready, state=seg.state, results=results)


class SegmentIn(BaseModel):
    session: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    seg: int = Field(ge=0)
    frames: list = []
    end: bool = False
    end_t: float | None = None
    reason: str = Field(default="hands_down", pattern=r"^(hands_down|timeout)$")
    target_id: int | None = None


SEGMENT_FRAMES = 240     # 一段最多收的格數（5 秒、每秒 30 格，再留一點餘裕）


@app.post("/api/segment")
def segment(body: SegmentIn, request: Request, user=Depends(current_user)):
    """瀏覽器自己切段，比劃時陸續送來畫面；end=True 時辨識這一段。"""
    limiter.check(("segment", client_ip(request)), 20, 1)
    now = time.time()
    with sessions_lock:
        for k in [k for k, v in sessions.items() if v["seen"] < now - SESSION_IDLE]:
            sessions.pop(k)
        s = sessions.get(body.session)
        if s is None:
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "目前使用人數太多，請稍後再試")
            s = sessions[body.session] = dict(seg_id=-1, items=[], last=None, lock=threading.Lock())
        s["seen"] = now
    with s["lock"]:
        if s.get("seg_id") != body.seg:
            s.update(seg_id=body.seg, items=[])
        items, _ = parse(body.frames)          # 同一段的幾批可能同時送到，最後再依時間排序
        s["items"].extend(items)
        if len(s["items"]) > SEGMENT_FRAMES:
            s["items"] = s["items"][-SEGMENT_FRAMES:]
        if not body.end:
            return dict(ok=True, received=len(s["items"]))
        seg = sorted((x for x in s["items"] if body.end_t is None or x["t"] < body.end_t), key=lambda x: x["t"])
        s["items"] = []
    if len(seg) < 4:
        return dict(ok=True, result=dict(index=body.seg, reason=body.reason, seconds=0, top=[], message="這段太短"))
    return dict(ok=True, result=dict(index=body.seg, reason=body.reason, seconds=round(seg[-1]["t"] - seg[0]["t"], 2),
                                     **recognize(seg, "auto", user, body.target_id)))


class PredictIn(BaseModel):
    frames: list
    mode: str = Field(default="manual", pattern=r"^(manual|clip)$")
    target_id: int | None = None


@app.post("/api/predict")
def predict(body: PredictIn, request: Request, user=Depends(current_user)):
    limiter.check(("predict", client_ip(request)), 30, 60)
    items, _ = parse(body.frames)
    return dict(ok=True, **recognize(items, body.mode, user, body.target_id))


# ── 詞彙與示範影片 ──
@app.get("/api/words")
def words():
    with db.cursor() as cur:
        cur.execute("SELECT id, text, level, test_count, test_top1, test_top10, source FROM words ORDER BY id")
        ws = cur.fetchall()
        cur.execute("SELECT word_id, video_key, label, ccu_path, local_file IS NOT NULL AS has_local FROM sign_videos ORDER BY id")
        vids = defaultdict(list)
        for v in cur.fetchall():
            vids[v["word_id"]].append(dict(key=v["video_key"], label=v["label"],
                                           ccu_url=f"https://twtsl.ccu.edu.tw{v['ccu_path']}" if v["ccu_path"] else None,
                                           local=bool(v["has_local"])))
    return [dict(w, videos=vids[w["id"]]) for w in ws]


@app.get("/api/videos/{key}")
def video(key: str, request: Request):
    """本機的示範影片：只給本站網頁裡的 <video> 播放，不提供直接下載"""
    if not re.fullmatch(r"[vc]\d{4,6}", key):
        raise HTTPException(404, "找不到影片")
    if request.headers.get("sec-fetch-dest") not in ("video", None) or request.headers.get("sec-fetch-site") not in ("same-origin", None):
        raise HTTPException(403, "影片只能在本站播放")
    if request.headers.get("sec-fetch-dest") is None and not (request.headers.get("referer") or "").startswith(str(request.base_url).rstrip("/")):
        raise HTTPException(403, "影片只能在本站播放")
    with db.cursor() as cur:
        cur.execute("SELECT local_file FROM sign_videos WHERE video_key=%s", (key,))
        r = cur.fetchone()
    if not r or not r["local_file"]:
        raise HTTPException(404, "找不到影片")
    folder = CCU_VIDEO_DIR if key.startswith("v") else MEDIA_DIR
    path = os.path.join(folder, os.path.basename(r["local_file"]))
    if not os.path.isfile(path):
        raise HTTPException(404, "找不到影片")
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, max-age=3600", "Content-Disposition": "inline"})


# ── 帳號 ──
class Credentials(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_]{3,32}$")
    password: str = Field(min_length=8, max_length=128)


class Register(Credentials):
    display_name: str = Field(min_length=1, max_length=32)


def set_login(response: Response, uid):
    response.set_cookie(auth.COOKIE, auth.make_token(uid), max_age=auth.SESSION_DAYS * 86400,
                        httponly=True, secure=COOKIE_SECURE, samesite="lax", path="/")


@app.post("/api/auth/register")
def register(body: Register, request: Request, response: Response):
    limiter.check(("register", client_ip(request)), 5, 3600)
    with db.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username=%s", (body.username,))
        if cur.fetchone():
            raise HTTPException(409, "這個帳號已經有人使用")
        cur.execute("INSERT INTO users (username, password_hash, display_name) VALUES (%s,%s,%s)",
                    (body.username, auth.hash_password(body.password), body.display_name.strip()))
        uid = cur.lastrowid
    set_login(response, uid)
    return dict(ok=True)


@app.post("/api/auth/login")
def login(body: Credentials, request: Request, response: Response):
    limiter.check(("login", client_ip(request)), 10, 300)
    with db.cursor() as cur:
        cur.execute("SELECT id, password_hash FROM users WHERE username=%s", (body.username,))
        u = cur.fetchone()
        if not u or not auth.check_password(body.password, u["password_hash"]):
            raise HTTPException(401, "帳號或密碼錯誤")
        cur.execute("UPDATE users SET last_login_at=NOW() WHERE id=%s", (u["id"],))
    set_login(response, u["id"])
    return dict(ok=True)


@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie(auth.COOKIE, path="/")
    return dict(ok=True)


@app.get("/api/auth/me")
def me(user=Depends(current_user)):
    return dict(ok=True, user=user)


# ── 練習紀錄 ──
@app.get("/api/me/practice")
def my_practice(user=Depends(require_user)):
    with db.cursor() as cur:
        cur.execute("""SELECT COUNT(*) total, SUM(rank_in_top10=1) top1, SUM(rank_in_top10 IS NOT NULL) top10,
                       COUNT(DISTINCT word_id) words FROM practice_records WHERE user_id=%s""", (user["id"],))
        summary = {k: int(v or 0) for k, v in cur.fetchone().items()}
        cur.execute("""SELECT w.id, w.text, COUNT(*) tries, MIN(p.rank_in_top10) best, SUM(p.rank_in_top10=1) top1,
                       MAX(p.created_at) last_at FROM practice_records p JOIN words w ON w.id=p.word_id
                       WHERE p.user_id=%s GROUP BY w.id, w.text ORDER BY last_at DESC LIMIT 100""", (user["id"],))
        per_word = cur.fetchall()
        cur.execute("""SELECT w.text, p.rank_in_top10 `rank`, p.created_at FROM practice_records p JOIN words w ON w.id=p.word_id
                       WHERE p.user_id=%s ORDER BY p.id DESC LIMIT 20""", (user["id"],))
        recent = cur.fetchall()
    for r in per_word + recent:
        for k in ("last_at", "created_at"):
            if k in r and r[k]:
                r[k] = r[k].strftime("%Y-%m-%d %H:%M")
        for k in ("top1", "tries"):
            if k in r:
                r[k] = int(r[k] or 0)
    return dict(ok=True, summary=summary, words=per_word, recent=recent)


# ── 管理 ──
@app.get("/api/admin/stats")
def stats(user=Depends(require_admin)):
    with db.cursor() as cur:
        cur.execute("SELECT (SELECT COUNT(*) FROM users) users, (SELECT COUNT(*) FROM words) words, "
                    "(SELECT COUNT(*) FROM sign_videos) videos, (SELECT COUNT(*) FROM recognitions) recognitions, "
                    "(SELECT COUNT(*) FROM recognitions WHERE created_at >= CURDATE()) today, "
                    "(SELECT ROUND(AVG(latency_ms)) FROM recognitions) avg_ms, (SELECT COUNT(*) FROM practice_records) practices")
        totals = {k: int(v or 0) for k, v in cur.fetchone().items()}
        cur.execute("""SELECT w.text, COUNT(*) n FROM recognitions r JOIN words w ON w.id=r.top1_word_id
                       GROUP BY w.id, w.text ORDER BY n DESC LIMIT 10""")
        popular = cur.fetchall()
        cur.execute("""SELECT w.id, w.text, v.label, v.video_key, u.display_name creator, w.created_at FROM words w
                       JOIN sign_videos v ON v.word_id=w.id LEFT JOIN users u ON u.id=w.created_by
                       WHERE w.source='custom' ORDER BY w.id DESC""")
        custom = cur.fetchall()
    for r in custom:
        r["created_at"] = r["created_at"].strftime("%Y-%m-%d %H:%M")
    return dict(ok=True, totals=totals, popular=popular, custom=custom, device=engine.device)


@app.post("/api/admin/words")
def add_word(text: str = Form(...), label: str = Form(""), frames: str = Form(...),
                   video_file: UploadFile = File(...), user=Depends(require_admin)):
    """新增詞彙：上傳 1 支示範影片（瀏覽器已抽好畫面與骨架），算出向量後寫入資料庫，馬上可以辨識"""
    text = text.strip()
    if not re.fullmatch(r"[\w\u3400-\u9fff（）()]{1,16}", text):
        raise HTTPException(400, "詞彙名稱只能是 1～16 個中英文或數字")
    data = video_file.file.read(30 * 1024 * 1024 + 1)
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(413, "影片不能超過 30MB")
    if not (data[4:8] == b"ftyp" or data[:4] == b"\x1aE\xdf\xa3"):
        raise HTTPException(400, "只接受 MP4 或 WebM 影片")
    items, _ = parse(json.loads(frames))
    clip, err = engine.frames(items)
    if clip is None:
        raise HTTPException(400, f"無法從影片取得手語畫面：{err}")
    emb = engine.embed(clip)
    with db.cursor() as cur:
        cur.execute("SELECT id, source FROM words WHERE text=%s", (text,))
        w = cur.fetchone()
        if w and w["source"] == "ccu":
            raise HTTPException(409, "字典裡已經有這個詞")
        if w:
            wid = w["id"]
        else:
            cur.execute("INSERT INTO words (text, level, source, created_by) VALUES (%s,'new','custom',%s)", (text, user["id"]))
            wid = cur.lastrowid
        key = f"c{secrets.randbelow(10**6):06d}"
        name = key + (".mp4" if data[4:8] == b"ftyp" else ".webm")
        with open(os.path.join(MEDIA_DIR, name), "wb") as f:
            f.write(data)
        cur.execute("INSERT INTO sign_videos (word_id, video_key, label, local_file, embedding) VALUES (%s,%s,%s,%s,%s)",
                    (wid, key, label.strip()[:64] or text, name, emb.tobytes()))
    n = reload_dictionary()
    return dict(ok=True, word_id=wid, video_key=key, frames=len(clip), dictionary_videos=n, check=engine.top(emb, 3))


@app.delete("/api/admin/words/{word_id}")
def delete_word(word_id: int, user=Depends(require_admin)):
    with db.cursor() as cur:
        cur.execute("SELECT source FROM words WHERE id=%s", (word_id,))
        w = cur.fetchone()
        if not w:
            raise HTTPException(404, "找不到這個詞")
        if w["source"] != "custom":
            raise HTTPException(400, "只能刪除管理員新增的詞")
        cur.execute("SELECT local_file FROM sign_videos WHERE word_id=%s", (word_id,))
        files = [r["local_file"] for r in cur.fetchall() if r["local_file"]]
        cur.execute("DELETE FROM words WHERE id=%s", (word_id,))
    for f in files:
        try:
            os.remove(os.path.join(MEDIA_DIR, os.path.basename(f)))
        except OSError:
            pass
    reload_dictionary()
    return dict(ok=True)


@app.get("/api/health")
def health():
    return dict(ok=True, ready=engine is not None, device=engine.device if engine else None,
                videos=len(engine.video_keys) if engine else 0)
