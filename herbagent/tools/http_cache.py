"""外部 HTTP API 的缓存与限速。

所有生物学 / 文献工具都通过 :func:`cached_get` 访问网络：
- 结果以 (url, params) 为键持久化到 sqlite，实验可完全复现、重复查询零延迟；
- 每个域名有独立的最小请求间隔，避免触发 NCBI / PubChem 等服务的限流；
- ``offline=True`` 时只读缓存，适合离线复现与本地演示。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from urllib.parse import urlparse

import requests

from ..config import CACHE_DIR

_DB_PATH = CACHE_DIR / "http_cache.sqlite"
_conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False, timeout=120)
_conn.execute("PRAGMA journal_mode=WAL")
_conn.execute("CREATE TABLE IF NOT EXISTS http (k TEXT PRIMARY KEY, status INTEGER, body TEXT, ts REAL)")
_db_lock = threading.Lock()

# 各服务的最小请求间隔（秒）
MIN_INTERVAL = {
    "eutils.ncbi.nlm.nih.gov": 0.36,      # 无 API key 时 3 次/秒
    "pubchem.ncbi.nlm.nih.gov": 0.22,     # 5 次/秒
    "www.ebi.ac.uk": 0.07,
    "rest.uniprot.org": 0.1,
    "string-db.org": 0.2,
    "alphafold.ebi.ac.uk": 0.1,
    "rest.kegg.jp": 0.35,
}
_last_call: dict[str, float] = {}
_rate_lock = threading.Lock()
_session = requests.Session()
_session.headers["User-Agent"] = "HerbAgent/0.2.0 (open-source pharmacology research)"

OFFLINE = False  # 置为 True 时仅使用缓存


def _key(url: str, params: dict | None) -> str:
    return url + "?" + json.dumps(params or {}, sort_keys=True, ensure_ascii=False)


def _throttle(host: str) -> None:
    gap = MIN_INTERVAL.get(host, 0.05)
    while True:
        with _rate_lock:
            now = time.time()
            wait = _last_call.get(host, 0) + gap - now
            if wait <= 0:
                _last_call[host] = now
                return
        time.sleep(wait)


def cached_get(url: str, params: dict | None = None, as_json: bool = True, timeout: int = 30,
               retries: int = 3) -> dict | list | str | None:
    """带缓存的 GET 请求。失败（含 404）返回 ``None``，不抛异常，保证智能体流程不中断。"""
    k = _key(url, params)
    with _db_lock:
        row = _conn.execute("SELECT status, body FROM http WHERE k=?", (k,)).fetchone()
    if row is not None:
        status, body = row
        if status != 200:
            return None
        return json.loads(body) if as_json else body
    if OFFLINE:
        return None
    host = urlparse(url).netloc
    for attempt in range(retries):
        _throttle(host)
        try:
            r = _session.get(url, params=params, timeout=timeout)
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2.0 * (attempt + 1))
            continue
        body = r.text
        with _db_lock:
            _conn.execute("INSERT OR REPLACE INTO http VALUES (?,?,?,?)", (k, r.status_code, body, time.time()))
            _conn.commit()
        if r.status_code != 200:
            return None
        try:
            return json.loads(body) if as_json else body
        except json.JSONDecodeError:
            return None
    return None


def cached_post(url: str, data: dict, as_json: bool = True, timeout: int = 60) -> dict | list | str | None:
    """带缓存的 POST（STRING 等批量接口使用）。"""
    k = "POST " + _key(url, data)
    with _db_lock:
        row = _conn.execute("SELECT status, body FROM http WHERE k=?", (k,)).fetchone()
    if row is not None:
        return (json.loads(row[1]) if as_json else row[1]) if row[0] == 200 else None
    if OFFLINE:
        return None
    r = None
    for attempt in range(3):
        _throttle(urlparse(url).netloc)
        try:
            r = _session.post(url, data=data, timeout=timeout)
        except requests.RequestException:
            r = None
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504):  # 临时错误：重试且不缓存
            time.sleep(2.0 * (attempt + 1))
            continue
        break
    if r is None or r.status_code in (429, 500, 502, 503, 504):
        return None
    with _db_lock:
        _conn.execute("INSERT OR REPLACE INTO http VALUES (?,?,?,?)", (k, r.status_code, r.text, time.time()))
        _conn.commit()
    if r.status_code != 200:
        return None
    try:
        return json.loads(r.text) if as_json else r.text
    except json.JSONDecodeError:
        return None
