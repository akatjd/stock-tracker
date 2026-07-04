"""
시장 이벤트 캘린더 — 프리마켓 브리핑의 '예정 이벤트' 데이터 소스.

- 매크로: 2026년 FOMC·CPI·고용보고서 공식 발표 일정 (하드코딩)
    · FOMC:  federalreserve.gov 2026 회의 일정 (결과 발표는 회의 2일차 14:00 ET)
    · CPI·고용: BLS 발표 일정 (08:30 ET)
- 실적: 주요 미국 종목 어닝 예정일 (백엔드 /stocks/earnings-calendar 프록시)

사용:
    import market_calendar
    block = market_calendar.events_block(days=7)   # 프롬프트 주입용 텍스트 ("" 가능)
"""

from datetime import date, datetime, timedelta

import requests
import pytz

KST = pytz.timezone("Asia/Seoul")
BASE_URL = "http://localhost:8001/api/v1"

# 실적 조회 대상 — 시장 영향력 큰 미국 종목 위주
MAJOR_US_TICKERS = (
    "AAPL,MSFT,NVDA,GOOGL,AMZN,META,TSLA,AVGO,AMD,NFLX,"
    "TSM,MU,QCOM,INTC,ORCL,CRM,JPM,GS,COST,PLTR"
)

_WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]

# (발표일 — 미국 동부시간 기준 날짜, 라벨, KST 힌트)
# FOMC 결과 발표 14:00 ET → 한국시간 다음날 새벽 3~4시
_FOMC_DECISIONS_2026 = [
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
]
# CPI 08:30 ET → 한국시간 당일 밤 21:30(서머타임)/22:30
_CPI_2026 = [
    "2026-01-13", "2026-02-11", "2026-03-11", "2026-04-10",
    "2026-05-12", "2026-06-10", "2026-07-14", "2026-08-12",
    "2026-09-11", "2026-10-14", "2026-11-10", "2026-12-10",
]
# 고용보고서(비농업 고용) 08:30 ET — 원칙적으로 매월 첫째 금요일
_JOBS_2026 = [
    "2026-01-09", "2026-02-06", "2026-03-06", "2026-04-03",
    "2026-05-08", "2026-06-05", "2026-07-02", "2026-08-07",
    "2026-09-04", "2026-10-02", "2026-11-06", "2026-12-04",
]


def _fmt(d: date) -> str:
    return f"{d.strftime('%m/%d')}({_WEEKDAYS[d.weekday()]})"


def upcoming_macro(days: int = 7) -> list[str]:
    """오늘부터 N일 이내 매크로 이벤트 목록 (KST 기준 오늘 포함)."""
    today = datetime.now(KST).date()
    until = today + timedelta(days=days)
    events: list[tuple[date, str]] = []

    for ds in _FOMC_DECISIONS_2026:
        d = date.fromisoformat(ds)
        if today <= d <= until:
            events.append((d, f"{_fmt(d)} 美 FOMC 금리 결정 (한국시간 다음날 새벽 3~4시)"))
    for ds in _CPI_2026:
        d = date.fromisoformat(ds)
        if today <= d <= until:
            data_month = d.month - 1 or 12
            events.append((d, f"{_fmt(d)} 美 CPI {data_month}월분 발표 (한국시간 당일 밤 21:30경)"))
    for ds in _JOBS_2026:
        d = date.fromisoformat(ds)
        if today <= d <= until:
            events.append((d, f"{_fmt(d)} 美 고용보고서 발표 (한국시간 당일 밤 21:30경)"))

    events.sort(key=lambda x: x[0])
    return [label for _, label in events]


def upcoming_earnings(days: int = 7, timeout: int = 60) -> list[str]:
    """오늘부터 N일 이내 주요 미국 종목 실적 발표 목록. 실패 시 빈 리스트."""
    try:
        r = requests.get(
            f"{BASE_URL}/stocks/earnings-calendar",
            params={"symbols": MAJOR_US_TICKERS, "days": days},
            timeout=timeout,
        )
        items = r.json().get("earnings", [])
    except Exception:
        return []
    lines = []
    for it in items:
        try:
            d = date.fromisoformat(it["date"])
            lines.append(f"{_fmt(d)} {it['symbol']} 실적 발표")
        except Exception:
            continue
    return lines


def events_block(days: int = 7) -> str:
    """프롬프트 주입용 이벤트 블록. 이벤트 없으면 ""."""
    lines = upcoming_macro(days) + upcoming_earnings(days)
    if not lines:
        return ""
    return "\n".join(f"- {l}" for l in lines)
