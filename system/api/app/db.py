"""MySQL 連線：每個執行緒各自保留一條連線，斷線時自動重連。"""
import os
import threading
import time
from contextlib import contextmanager

import pymysql

_local = threading.local()


def _connect():
    return pymysql.connect(
        host=os.environ.get("DB_HOST", "db"), port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"], database=os.environ["DB_NAME"],
        charset="utf8mb4", autocommit=False, cursorclass=pymysql.cursors.DictCursor, connect_timeout=10)


def connection():
    c = getattr(_local, "conn", None)
    if c is None:
        c = _local.conn = _connect()
    else:
        c.ping(reconnect=True)
    return c


@contextmanager
def cursor():
    """with cursor() as cur: ... 結束時自動 commit，出錯時 rollback"""
    c = connection()
    cur = c.cursor()
    try:
        yield cur
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        cur.close()


def wait_ready(seconds=120):
    """容器剛啟動時資料庫可能還沒好，最多等 seconds 秒"""
    end = time.time() + seconds
    while True:
        try:
            with cursor() as cur:
                cur.execute("SELECT 1")
            return
        except pymysql.MySQLError:
            _local.conn = None
            if time.time() > end:
                raise
            time.sleep(2)
