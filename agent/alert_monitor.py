"""
RSI·가격 알림 모니터 — 조건 충족 시 텔레그램 즉시 알림.

watchlist.json 에서 감시 종목·조건 로드:
  symbol   : 종목코드 (005930, AAPL 등)
  market   : KOSPI | KOSDAQ | NASDAQ | NYSE
  name     : 표시 이름 (옵션)
  rsi_low  : RSI 이 값 이하면 알림
  rsi_high : RSI 이 값 이상이면 알림
  price_low  : 현재가 이 값 이하면 알림
  price_high : 현재가 이 값 이상이면 알림

alert_state.json 에 마지막 알림 시각 저장 → 같은 조건 24시간 내 재알림 방지.

실행:
  .venv/bin/python alert_monitor.py          # 1회 체크
  .venv/bin/python alert_monitor.py --test   # 조건 무시하고 모든 종목 상태 출력
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytz
import requests

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

BASE_URL = "http://localhost:8001/api/v1"
KST = pytz.timezone("Asia/Seoul")
WATCHLIST_PATH = Path(__file__).parent / "watchlist.json"
STATE_PATH = Path(__file__).parent / "alert_state.json"
COOLDOWN_HOURS = 24


def load_watchlist() -> list[dict]:
    if not WATCHLIST_PATH.exists():
        print(f"⚠️  {WATCHLIST_PATH} 없음 — watchlist.json 을 만들어주세요.", file=sys.stderr)
        return []
    return json.loads(WATCHLIST_PATH.read_text())


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def is_cooled_down(state: dict, key: str) -> bool:
    """마지막 알림으로부터 COOLDOWN_HOURS 경과 여부."""
    last = state.get(key)
    if not last:
        return True
    last_dt = datetime.fromisoformat(last)
    return datetime.now(KST) - last_dt >= timedelta(hours=COOLDOWN_HOURS)


def mark_alerted(state: dict, key: str) -> None:
    state[key] = datetime.now(KST).isoformat()


def get_stock_data(symbol: str, market: str) -> dict | None:
    try:
        r = requests.get(
            f"{BASE_URL}/stock/detail/{symbol}",
            params={"market": market, "period": "3mo", "interval": "1d"},
            timeout=20,
        )
        d = r.json()
        if "error" in d:
            return None
        return d
    except Exception as e:
        print(f"  ⚠️  {symbol} 조회 실패: {e}", file=sys.stderr)
        return None


def send_telegram(text: str, token: str, chat_ids: list[str]) -> None:
    url_tpl = "https://api.telegram.org/bot{}/sendMessage"
    for cid in chat_ids:
        r = requests.post(url_tpl.format(token), data={
            "chat_id": cid,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": "true",
        })
        if not r.ok:
            requests.post(url_tpl.format(token), data={
                "chat_id": cid,
                "text": text,
                "disable_web_page_preview": "true",
            })


def build_alert_message(item: dict, data: dict, triggered: list[str]) -> str:
    name = item.get("name", item["symbol"])
    symbol = item["symbol"]
    market = item["market"]
    price = data.get("current_price")
    change = data.get("change_percent", 0)
    rsi = data.get("rsi")
    currency = "USD" if market in ("NASDAQ", "NYSE") else "KRW"

    price_str = f"${price:,.2f}" if currency == "USD" else f"{price:,.0f}원"
    arrow = "📈" if change >= 0 else "📉"

    cond_lines = "\n".join(f"  • {c}" for c in triggered)
    return (
        f"🔔 *알림: {name}* ({symbol})\n"
        f"💰 {price_str} ({change:+.2f}%) {arrow}\n"
        f"📊 RSI {rsi:.1f}\n"
        f"\n"
        f"조건 충족:\n{cond_lines}"
    )


def check_all(test_mode: bool = False) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]

    if not token or not chat_ids:
        print("❌ TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 미설정", file=sys.stderr)
        sys.exit(1)

    watchlist = load_watchlist()
    if not watchlist:
        return

    state = load_state()
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M")
    print(f"🔍 알림 모니터 실행 ({now_str}) — {len(watchlist)}개 종목 체크")

    for item in watchlist:
        symbol = item["symbol"]
        market = item["market"]
        name = item.get("name", symbol)

        data = get_stock_data(symbol, market)
        if not data:
            continue

        price = data.get("current_price")
        rsi = data.get("rsi")
        currency = "USD" if market in ("NASDAQ", "NYSE") else "KRW"
        price_str = f"${price:,.2f}" if currency == "USD" else f"{price:,.0f}원"

        print(f"  {name} ({symbol}): {price_str}, RSI {rsi:.1f}" if rsi else f"  {name}: {price_str}")

        if test_mode:
            continue

        triggered = []

        if rsi is not None:
            rsi_low = item.get("rsi_low")
            rsi_high = item.get("rsi_high")
            key_low = f"{symbol}_rsi_low"
            key_high = f"{symbol}_rsi_high"

            if rsi_low and rsi <= rsi_low and is_cooled_down(state, key_low):
                triggered.append(f"RSI {rsi:.1f} ≤ {rsi_low} (과매도 진입)")
                mark_alerted(state, key_low)

            if rsi_high and rsi >= rsi_high and is_cooled_down(state, key_high):
                triggered.append(f"RSI {rsi:.1f} ≥ {rsi_high} (과매수 경고)")
                mark_alerted(state, key_high)

        if price is not None:
            price_low = item.get("price_low")
            price_high = item.get("price_high")
            key_plow = f"{symbol}_price_low"
            key_phigh = f"{symbol}_price_high"

            if price_low and price <= price_low and is_cooled_down(state, key_plow):
                triggered.append(f"현재가 {price_str} ≤ 목표가 {price_low:,}")
                mark_alerted(state, key_plow)

            if price_high and price >= price_high and is_cooled_down(state, key_phigh):
                triggered.append(f"현재가 {price_str} ≥ 목표가 {price_high:,}")
                mark_alerted(state, key_phigh)

        if triggered:
            msg = build_alert_message(item, data, triggered)
            send_telegram(msg, token, chat_ids)
            print(f"  🔔 알림 전송: {name} — {', '.join(triggered)}")

    save_state(state)
    print("✅ 완료")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="조건 무시, 현재 상태만 출력")
    args = parser.parse_args()
    check_all(test_mode=args.test)


if __name__ == "__main__":
    main()
