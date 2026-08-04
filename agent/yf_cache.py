"""
yfinance 캐시 초기화 — 프로세스당 정확히 1회, 손상 시 자가복구.

왜 필요한가 (2026-08-05 사고):
  kospi_card.py 와 treemap.py 가 각자 모듈 최상단에서 캐시 디렉터리를
  rmtree → mkdir → set_tz_cache_location 했다. kospi_card 가 먼저 초기화해
  yfinance 가 tkr-tz.db 를 연 뒤, 나중에 `from treemap import ...` 가 실행되며
  같은 디렉터리를 다시 rmtree 해버렸다. yfinance 는 이미 삭제된 DB 핸들을 쥔 채
  조회를 시도해 85개 종목 전부 OperationalError('no such table: _tz_kv') 로 실패했고,
  히트맵이 전 종목 0% 로 그려졌다.

규칙:
  · 한 프로세스에서 몇 번을 호출해도 첫 호출만 실제 초기화한다.
  · 이미 존재하는 캐시는 지우지 않는다. 손상된 DB '파일'만 골라 제거한다.
  · /tmp 는 macOS 주기 정리 대상이라 ~/Library/Caches 하위를 쓴다.
"""

import os
import shutil
import sqlite3
import time
from pathlib import Path

_BASE = Path.home() / "Library/Caches/stock-tracker"
_initialized: str | None = None       # 초기화된 경로 (프로세스 내 1회)


def _purge_corrupt(cache_dir: Path) -> None:
    """테이블이 없는(손상된) sqlite 캐시 파일만 제거 — 디렉터리는 건드리지 않는다."""
    for db in cache_dir.glob("*.db"):
        try:
            con = sqlite3.connect(db)
            ok = bool(con.execute(
                "select name from sqlite_master where type='table' limit 1").fetchone())
            con.close()
            if ok:
                continue
        except Exception:
            pass
        for p in cache_dir.glob(db.name + "*"):   # .db / -wal / -shm 같이 정리
            try:
                p.unlink()
            except OSError:
                pass


def _sweep_old(max_age_sec: int = 86400) -> None:
    """종료된 프로세스가 남긴 오래된 PID 캐시 정리 (무한 증식 방지)."""
    for d in _BASE.glob("yf-pid-*"):
        try:
            if time.time() - d.stat().st_mtime > max_age_sec:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def init_once() -> str | None:
    """프로세스 전용 yfinance 캐시를 준비하고 경로를 반환. 두 번째 호출부터는 no-op."""
    global _initialized
    if _initialized:
        return _initialized
    try:
        import yfinance as yf
        _BASE.mkdir(parents=True, exist_ok=True)
        _sweep_old()
        cache_dir = _BASE / f"yf-pid-{os.getpid()}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        _purge_corrupt(cache_dir)
        yf.set_tz_cache_location(str(cache_dir))
        _initialized = str(cache_dir)
    except Exception:
        _initialized = None
    return _initialized
