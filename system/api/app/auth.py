"""帳號：密碼用 scrypt 雜湊；登入狀態放在簽章過的 cookie（HttpOnly、SameSite=Lax）。"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import time

SECRET = os.environ.get("SESSION_SECRET", "").encode()
SESSION_DAYS = 7
COOKIE = "tsl_session"


def hash_password(password):
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(key).decode()


def check_password(password, stored):
    try:
        _, salt, key = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(got, base64.b64decode(key))
    except (ValueError, TypeError):
        return False


def _sign(data):
    return hmac.new(SECRET, data, hashlib.sha256).digest()


def make_token(user_id):
    body = base64.urlsafe_b64encode(json.dumps({"u": user_id, "e": int(time.time()) + SESSION_DAYS * 86400}).encode())
    return body.decode() + "." + base64.urlsafe_b64encode(_sign(body)).decode()


def read_token(token):
    """驗證 cookie，回傳 user_id；無效或過期回傳 None"""
    try:
        body, sig = token.split(".")
        if not hmac.compare_digest(base64.urlsafe_b64decode(sig), _sign(body.encode())):
            return None
        data = json.loads(base64.urlsafe_b64decode(body))
        return int(data["u"]) if data["e"] > time.time() else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
