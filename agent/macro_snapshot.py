"""
데일리 매크로 스냅샷 푸시 — 환율·금리·달러인덱스·원자재·VIX 한 장 요약.

경제 정보 채널용 고정 콘텐츠. 종목·코인 중심 브리핑이 다루지 않는 거시 지표를
매일 아침 한 번에 정리해 발송한다. (Claude 호출 없음 — 순수 데이터라 빠르고 안전)

  · FX      : 달러/원, 유로/달러, 달러/엔, 달러인덱스
  · 금리    : 美 5년·10년·30년물
  · 원자재  : 금, 은, WTI, 브렌트
  · 변동성  : VIX (급등 시 경보 문구)

실행:
  .venv/bin/python macro_snapshot.py            # 전송
  .venv/bin/python macro_snapshot.py --no-send  # 출력만
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import requests
import pytz

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

KST = pytz.timezone("Asia/Seoul")
BASE_URL = "http://localhost:8001/api/v1"


def fetch_macro(timeout: int = 120) -> dict:
    r = requests.get(f"{BASE_URL}/market/macro", timeout=timeout)
    return r.json()


def _arrow(chg: float | None) -> str:
    if chg is None:
        return "－"
    return "▲" if chg > 0 else ("▼" if chg < 0 else "－")


def _fmt_value(item: dict) -> str:
    """단위별 표기: 원화·환율·금리·지수·달러."""
    unit, v = item.get("unit"), item.get("value")
    if v is None:
        return "—"
    if unit == "won":
        return f"{v:,.2f}원"
    if unit == "rate":
        return f"{v:.2f}%"
    if unit == "usd":
        return f"${v:,.2f}"
    if unit == "raw":      # 유로/달러처럼 소수 4자리가 의미 있는 환율
        return f"{v:,.4f}"
    if unit == "raw2":     # 달러/엔
        return f"{v:,.2f}엔"
    return f"{v:,.2f}"


def _fmt_change(item: dict) -> str:
    """금리는 %p(절대차)가 의미 있어 함께 표기, 나머지는 등락률."""
    chg, pct, unit = item.get("change"), item.get("change_pct"), item.get("unit")
    a = _arrow(chg)
    if unit == "rate" and chg is not None:
        pct_part = f", {pct:+.2f}%" if pct is not None else ""
        return f"{a}{abs(chg):.3f}%p{pct_part}"
    if pct is None:
        return "—"
    return f"{a}{abs(pct):.2f}%"


def _spark(trend: list) -> str:
    """5거래일 추세 미니 스파크라인."""
    if not trend or len(trend) < 2:
        return ""
    blocks = "▁▂▃▄▅▆▇"
    lo, hi = min(trend), max(trend)
    if hi == lo:
        return blocks[3] * len(trend)
    return "".join(blocks[min(int((v - lo) / (hi - lo) * (len(blocks) - 1)), len(blocks) - 1)]
                   for v in trend)


def _line(item: dict) -> str:
    return f"{item['name']}  {_fmt_value(item)}  {_fmt_change(item)}  {_spark(item.get('trend', []))}"


def build_message(data: dict) -> str:
    now = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    date_str = f"{now.strftime('%Y-%m-%d')} ({weekdays[now.weekday()]})"
    groups = data.get("groups", {})

    parts = [
        f"🌐 매크로 스냅샷",
        f"{date_str} · 기준일 {data.get('as_of', '—')}",
        "━━━━━━━━━━━━━━",
    ]

    sections = [
        ("💱 환율", "fx"),
        ("📈 미 국채 금리", "rate"),
        ("🛢️ 원자재", "commodity"),
    ]
    for title, key in sections:
        items = groups.get(key) or []
        if not items:
            continue
        parts.append(f"\n{title}")
        parts.extend(_line(i) for i in items)

    # 변동성 — 수치에 따라 시장 심리 해석 한 줄
    vol = (groups.get("vol") or [])
    if vol:
        v = vol[0]
        parts.append(f"\n😨 변동성")
        parts.append(_line(v))
        val = v.get("value") or 0
        if val >= 30:
            mood = "공포 구간 — 급락·헤지 수요 확대 국면"
        elif val >= 20:
            mood = "경계 구간 — 변동성 확대 주의"
        elif val >= 15:
            mood = "보통 수준 — 시장 심리 안정적"
        else:
            mood = "안정 구간 — 낙관 심리 우세(과열 경계)"
        parts.append(f"→ {mood}")

    parts.append("\n※ 5거래일 추세, 전 거래일 대비 변화 기준")
    return "\n".join(parts)


def send(msg: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("⚠️ TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 없음", file=sys.stderr)
        return False
    ok = True
    for cid in chat_id.split(","):
        cid = cid.strip()
        if not cid:
            continue
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": cid, "text": msg, "disable_web_page_preview": "true"},
                timeout=20,
            )
            if not r.ok:
                print(f"❌ 전송 실패 ({cid}): {r.text}", file=sys.stderr)
                ok = False
        except Exception as e:
            print(f"❌ 전송 오류 ({cid}): {e}", file=sys.stderr)
            ok = False
    return ok


def notify_owner(msg: str) -> None:
    """오류 알림은 개인 브리핑 봇으로만 (공개 채널 노출 금지)."""
    token = os.environ.get("BRIEFING_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID")
    if not token or not chat_id:
        return
    for cid in chat_id.split(","):
        if not cid.strip():
            continue
        try:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": cid.strip(), "text": msg}, timeout=10)
        except Exception:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-send", action="store_true")
    args = p.parse_args()

    now = datetime.now(KST)
    print(f"🌐 매크로 스냅샷 시작 ({now.strftime('%Y-%m-%d %H:%M')})", flush=True)

    try:
        data = fetch_macro()
    except Exception as e:
        print(f"❌ 매크로 조회 실패: {e}", file=sys.stderr)
        if not args.no_send:
            notify_owner(f"⚠️ 매크로 스냅샷 조회 실패 — 발송 건너뜀\n{str(e)[:150]}")
        sys.exit(1)

    if data.get("error") or not data.get("groups"):
        print(f"❌ 데이터 없음: {data.get('error')}", file=sys.stderr)
        if not args.no_send:
            notify_owner("⚠️ 매크로 스냅샷 데이터가 비어 발송을 건너뜁니다.")
        sys.exit(1)

    msg = build_message(data)
    print(msg)

    if args.no_send:
        return
    if send(msg):
        print("\n✅ 전송 완료", flush=True)
    else:
        notify_owner("⚠️ 매크로 스냅샷 텔레그램 전송에 실패했습니다.")
        sys.exit(1)


if __name__ == "__main__":
    main()
