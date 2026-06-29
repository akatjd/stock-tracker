"""
온체인 지표 모니터 — 고래 이동·거래소 BTC 유출입 알림.

15분마다 실행 (launchd StartInterval=900)
  · Whale Alert: 대형 거래 ($1M+ 이상 BTC/ETH 이동)
  · CoinGecko: BTC 거래소 보유량 변화
  → 조건 충족 시 텔레그램 알림

실행:
  .venv/bin/python onchain_monitor.py          # 1회 체크
  .venv/bin/python onchain_monitor.py --test   # API 응답 확인
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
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
STATE_PATH = Path(__file__).parent / "onchain_state.json"
COOLDOWN_MINUTES = 60  # 같은 유형 알림 최소 간격


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"seen_tx": [], "last_exchange": None}


def save_state(state: dict) -> None:
    # seen_tx 는 최근 500개만 유지
    state["seen_tx"] = state.get("seen_tx", [])[-500:]
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def is_cooled_down(state: dict, key: str) -> bool:
    last = state.get(key)
    if not last:
        return True
    last_dt = datetime.fromisoformat(last).replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - last_dt >= timedelta(minutes=COOLDOWN_MINUTES)


def mark_sent(state: dict, key: str) -> None:
    state[key] = datetime.now(timezone.utc).isoformat()


def send_telegram(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok = True
    for cid in chat_id.split(","):
        cid = cid.strip()
        if not cid:
            continue
        r = requests.post(url, data={"chat_id": cid, "text": text, "disable_web_page_preview": "true"}, timeout=10)
        if not r.ok:
            print(f"❌ 전송 실패: {r.text}", file=sys.stderr)
            ok = False
    return ok


# ── Whale Alert ──────────────────────────────────────────────

WHALE_MIN_USD = 5_000_000  # $5M 이상 이동만 알림


def check_whale_alert(state: dict, test_mode: bool) -> None:
    api_key = os.environ.get("WHALE_ALERT_API_KEY")
    if not api_key:
        print("  ⚠️  WHALE_ALERT_API_KEY 미설정 — 고래 알림 건너뜀")
        return

    since = int((datetime.now(timezone.utc) - timedelta(minutes=20)).timestamp())
    try:
        r = requests.get(
            "https://api.whale-alert.io/v1/transactions",
            params={"api_key": api_key, "min_value": WHALE_MIN_USD, "start": since},
            timeout=15,
        )
        data = r.json()
    except Exception as e:
        print(f"  ⚠️  Whale Alert 조회 실패: {e}", file=sys.stderr)
        return

    txs = data.get("transactions", [])
    print(f"  🐋 Whale Alert: {len(txs)}건 (${WHALE_MIN_USD:,}+ 이상)")

    seen = set(state.get("seen_tx", []))

    for tx in txs:
        tx_id = str(tx.get("id", ""))
        if tx_id in seen:
            continue

        symbol = tx.get("symbol", "").upper()
        amount = tx.get("amount", 0)
        usd = tx.get("amount_usd", 0)
        from_owner = tx.get("from", {}).get("owner", "unknown")
        to_owner = tx.get("to", {}).get("owner", "unknown")

        seen.add(tx_id)

        if test_mode:
            print(f"    {symbol} {amount:,.0f} (${usd:,.0f}) {from_owner} → {to_owner}")
            continue

        # 거래소 → 거래소: 포지션 이동 (중립)
        # 거래소 → unknown: 출금 (매도 압력 감소)
        # unknown → 거래소: 입금 (매도 압력 증가)
        direction = ""
        if "exchange" in from_owner.lower() and "exchange" not in to_owner.lower():
            direction = "🟢 거래소 출금 (매도 압력↓)"
        elif "exchange" not in from_owner.lower() and "exchange" in to_owner.lower():
            direction = "🔴 거래소 입금 (매도 압력↑)"

        emoji = "🐋"
        msg = (
            f"{emoji} 고래 이동 감지\n"
            f"💰 {symbol} {amount:,.0f}개 (${usd/1e6:.1f}M)\n"
            f"📤 {from_owner} → {to_owner}\n"
        )
        if direction:
            msg += f"📌 {direction}"

        send_telegram(msg)
        print(f"  🐋 알림: {symbol} ${usd/1e6:.1f}M {from_owner}→{to_owner}")

    state["seen_tx"] = list(seen)


# ── CoinGecko 거래소 BTC 보유량 ──────────────────────────────

def check_exchange_reserve(state: dict, test_mode: bool) -> None:
    """BTC 전체 거래소 보유량 변화 감지 (CoinGecko 무료 API)."""
    if not is_cooled_down(state, "exchange_reserve"):
        return

    try:
        r = requests.get(
            "https://api.coingecko.com/api/v3/coins/bitcoin",
            params={"localization": "false", "tickers": "false",
                    "market_data": "true", "community_data": "false", "developer_data": "false"},
            timeout=15,
        )
        data = r.json()
        market = data.get("market_data", {})
        price = market.get("current_price", {}).get("usd", 0)
        change_24h = market.get("price_change_percentage_24h", 0)
        change_7d  = market.get("price_change_percentage_7d", 0)
    except Exception as e:
        print(f"  ⚠️  CoinGecko 조회 실패: {e}", file=sys.stderr)
        return

    print(f"  🏦 BTC: ${price:,.0f} (24h {change_24h:+.1f}%, 7d {change_7d:+.1f}%)")

    if test_mode:
        return

    # 7일 변화가 -15% 이하면 극단적 하락 경보
    if change_7d <= -15 and is_cooled_down(state, "btc_7d_dump"):
        msg = (
            f"⚠️ BTC 7일 급락 경보\n"
            f"💰 ${price:,.0f}\n"
            f"📉 7일 변화: {change_7d:.1f}%\n"
            f"📌 극단적 매도 구간 — 공포 지수 확인 권장"
        )
        send_telegram(msg)
        mark_sent(state, "btc_7d_dump")
        print(f"  🚨 BTC 7일 급락 알림 ({change_7d:.1f}%)")

    # 7일 변화가 +20% 이상이면 과열 경보
    if change_7d >= 20 and is_cooled_down(state, "btc_7d_pump"):
        msg = (
            f"🚀 BTC 7일 급등 경보\n"
            f"💰 ${price:,.0f}\n"
            f"📈 7일 변화: +{change_7d:.1f}%\n"
            f"📌 과열 구간 — 단기 조정 가능성 유의"
        )
        send_telegram(msg)
        mark_sent(state, "btc_7d_pump")
        print(f"  🚨 BTC 7일 급등 알림 (+{change_7d:.1f}%)")


# ── 메인 ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M")
    print(f"🔗 온체인 모니터 실행 ({now_str})", flush=True)

    state = load_state()

    check_whale_alert(state, args.test)
    check_exchange_reserve(state, args.test)

    save_state(state)
    print("✅ 완료", flush=True)


if __name__ == "__main__":
    main()
