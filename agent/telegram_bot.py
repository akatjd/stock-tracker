"""
텔레그램 봇 명령어 핸들러 — 온디맨드 뉴스 브리핑 + 종목 조회.

명령어:
  /뉴스  /news      — 주식 + 크립토 통합 브리핑
  /주식  /stock     — 미국 증시 브리핑만
  /크립토 /crypto   — 크립토 브리핑만
  /종목 <검색어>    — 종목 즉시 조회 (RSI·재무·뉴스)
  /도움  /help      — 명령어 안내

실행:
  .venv/bin/python telegram_bot.py          # 폴링 시작
  .venv/bin/python telegram_bot.py --once   # 직접 뉴스 요약 출력 (테스트)
"""

import argparse
import asyncio
import os
import sys
import time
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

# morning_briefing 함수 재사용
from morning_briefing import collect_all_messages, summarize_topic, _load_channels

KST = pytz.timezone("Asia/Seoul")

BASE_URL = "http://localhost:8001/api/v1"

REPORT_DIR = Path(__file__).parent / "reports"

HELP_TEXT = (
    "📋 *사용 가능한 명령어*\n\n"
    "• /뉴스 or /news — 주식+크립토 통합 브리핑\n"
    "• /주식 or /stock — 미국 증시 브리핑\n"
    "• /크립토 or /crypto — 크립토 브리핑\n"
    "• /종목 <검색어> — 종목 즉시 조회\n"
    "  예) /종목 삼성전자  /종목 AAPL\n"
    "• /리포트 or /report — 오늘 시장 리포트 재전송\n"
    "• /도움 or /help — 이 안내 메시지\n\n"
    "⏱ 뉴스 브리핑: 약 1~2분 소요\n"
    "⚡ 종목 조회: 약 10~20초 소요"
)


def _date_str() -> str:
    now = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    return f"{now.strftime('%Y-%m-%d')} ({weekdays[now.weekday()]})"


def send_message(token: str, chat_id: str | int, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    r = requests.post(url, data={
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
        "disable_web_page_preview": "true",
    })
    if not r.ok:
        r = requests.post(url, data={
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": "true",
        })
    return r.ok


def get_updates(token: str, offset: int) -> list[dict]:
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    try:
        r = requests.get(url, params={"offset": offset, "timeout": 30}, timeout=35)
        if r.ok:
            return r.json().get("result", [])
    except requests.exceptions.Timeout:
        pass
    except Exception as e:
        print(f"⚠️  getUpdates 오류: {e}", file=sys.stderr)
    return []


def parse_command(text: str) -> str | None:
    """메시지에서 명령어 추출. 봇 멘션(@botname) 포함 처리."""
    if not text or not text.startswith("/"):
        return None
    cmd = text.split()[0].split("@")[0].lower()
    return cmd


async def handle_news(token: str, chat_id: int, mode: str) -> None:
    """뉴스 수집·요약 후 응답. mode: 'all' | 'stock' | 'crypto'"""
    channels = _load_channels()
    if not channels:
        send_message(token, chat_id, "⚠️ 모니터링 채널이 설정되지 않았습니다.\n`.env`의 `MONITOR_CHANNELS`를 확인하세요.")
        return

    send_message(token, chat_id, "⏳ 채널 메시지 수집 중... (1~2분 소요)")

    try:
        all_messages = await collect_all_messages(channels)
    except Exception as e:
        send_message(token, chat_id, f"❌ 메시지 수집 실패: {e}")
        return

    if not all_messages:
        send_message(token, chat_id, "⚠️ 최근 24시간 내 수집된 메시지가 없습니다.")
        return

    date_str = _date_str()

    if mode in ("all", "stock"):
        try:
            us_text = await summarize_topic(all_messages, "us_stocks", "🇺🇸", date_str)
            send_message(token, chat_id, us_text)
        except Exception as e:
            send_message(token, chat_id, f"❌ 증시 요약 실패: {e}")

    if mode in ("all", "crypto"):
        try:
            crypto_text = await summarize_topic(all_messages, "crypto", "₿", date_str)
            send_message(token, chat_id, crypto_text)
        except Exception as e:
            send_message(token, chat_id, f"❌ 크립토 요약 실패: {e}")


def handle_resend_report(token: str, chat_id: int) -> None:
    """최신 저장 리포트를 텔레그램으로 재전송."""
    files = sorted(REPORT_DIR.glob("*.md"), reverse=True) if REPORT_DIR.exists() else []
    if not files:
        send_message(token, chat_id, "❌ 저장된 리포트가 없습니다.")
        return

    latest = files[0]
    # 파일명에서 날짜 추출 (예: 2026-06-15_0803.md)
    date_label = latest.stem.replace("_", " ")
    text = latest.read_text().strip()

    if not text or not text.startswith("📊"):
        send_message(token, chat_id, f"⚠️ 리포트 형식이 올바르지 않습니다: {latest.name}")
        return

    send_message(token, chat_id, f"📁 *{date_label}* 리포트를 재전송합니다.")

    # send_telegram 재사용 (섹션 분할 전송)
    from daily_report import send_telegram
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]
    for cid in chat_ids:
        send_telegram(text, token, cid)


def _fmt_price(price, currency: str) -> str:
    if price is None:
        return "N/A"
    if currency == "USD":
        return f"${price:,.2f}"
    return f"{price:,.0f}원"


def handle_stock_lookup(query: str) -> str:
    """종목 검색 → RSI·재무·뉴스 블록 반환."""
    try:
        # 1. 종목 검색
        r = requests.get(f"{BASE_URL}/stock/search", params={"query": query, "limit": 1}, timeout=10)
        results = r.json().get("results", [])
        if not results:
            return f"❌ *{query}* 검색 결과가 없습니다."

        hit = results[0]
        symbol = hit["symbol"]
        market = hit["market"]
        name = hit.get("name", symbol)

        # 2. 상세 정보 (RSI + 재무)
        r2 = requests.get(
            f"{BASE_URL}/stock/detail/{symbol}",
            params={"market": market, "period": "3mo", "interval": "1d"},
            timeout=20,
        )
        d = r2.json()
        if "error" in d:
            return f"❌ 데이터 조회 실패: {d['error']}"

        price = d.get("current_price")
        change = d.get("change_percent", 0)
        rsi = d.get("rsi")
        currency = "USD" if market in ("NASDAQ", "NYSE") else "KRW"

        fin = d.get("financials", {})
        # 한국주식은 financials.basic, 미국은 flat
        basic = fin.get("basic", fin)
        per = basic.get("per") or basic.get("trailingPE")
        pbr = basic.get("pbr") or basic.get("priceToBook")
        roe = basic.get("roe")
        if roe and roe > 1:  # 소수점 형태 변환
            roe_str = f"{roe:.1f}%"
        elif roe:
            roe_str = f"{roe*100:.1f}%"
        else:
            roe_str = "N/A"

        # RSI 판정
        if rsi is None:
            rsi_label = ""
        elif rsi <= 30:
            rsi_label = " 🚨매수후보"
        elif rsi <= 40:
            rsi_label = " 👀관심"
        elif rsi >= 70:
            rsi_label = " 🔴과매수"
        else:
            rsi_label = ""

        change_arrow = "📈" if change >= 0 else "📉"
        lines = [
            f"🔍 *{name}* ({symbol})",
            f"💰 {_fmt_price(price, currency)} ({change:+.2f}%){change_arrow}",
            f"📊 RSI {rsi:.1f}{rsi_label}" if rsi else "📊 RSI N/A",
            f"📋 PER {per:.1f} | PBR {pbr:.2f} | ROE {roe_str}"
            if per else "📋 재무지표 없음",
        ]

        # 3. 뉴스
        news_list = d.get("news", [])[:3]
        if news_list:
            lines.append("")
            lines.append("📰 *최신 뉴스*")
            for n in news_list:
                title = n.get("title", "")[:40]
                lines.append(f"• {title}")

        return "\n".join(lines)

    except Exception as e:
        return f"❌ 오류: {e}"


async def process_update(token: str, update: dict) -> None:
    message = update.get("message") or update.get("channel_post")
    if not message:
        return

    chat_id = message["chat"]["id"]
    text = message.get("text", "")
    cmd = parse_command(text)
    args_text = text[len(cmd):].strip() if cmd else ""

    if cmd in ("/뉴스", "/news"):
        await handle_news(token, chat_id, "all")
    elif cmd in ("/주식", "/stock"):
        await handle_news(token, chat_id, "stock")
    elif cmd in ("/크립토", "/crypto"):
        await handle_news(token, chat_id, "crypto")
    elif cmd in ("/리포트", "/report"):
        handle_resend_report(token, chat_id)
    elif cmd == "/종목":
        if not args_text:
            send_message(token, chat_id, "사용법: `/종목 삼성전자` 또는 `/종목 AAPL`")
        else:
            send_message(token, chat_id, f"🔍 *{args_text}* 조회 중...")
            result = await asyncio.get_event_loop().run_in_executor(
                None, handle_stock_lookup, args_text
            )
            send_message(token, chat_id, result)
    elif cmd in ("/도움", "/help", "/start"):
        send_message(token, chat_id, HELP_TEXT)
    # 명령어가 아닌 일반 메시지는 무시


async def poll(token: str) -> None:
    offset = 0
    print(f"🤖 텔레그램 봇 폴링 시작 ({datetime.now(KST).strftime('%Y-%m-%d %H:%M')})")
    print("   명령어: /뉴스 /주식 /크립토 /종목 /도움")

    while True:
        updates = get_updates(token, offset)
        for update in updates:
            update_id = update["update_id"]
            offset = update_id + 1
            asyncio.create_task(process_update(token, update))

        # 태스크가 쌓이지 않도록 짧게 양보
        await asyncio.sleep(0.1)


async def main_once() -> None:
    """테스트: 수집·요약 결과를 터미널에 출력."""
    channels = _load_channels()
    if not channels:
        print("⚠️ MONITOR_CHANNELS 미설정")
        return

    print(f"채널: {', '.join(channels)}")
    all_messages = await collect_all_messages(channels)
    print(f"수집: {len(all_messages)}개")

    date_str = _date_str()
    us_text = await summarize_topic(all_messages, "us_stocks", "🇺🇸", date_str)
    crypto_text = await summarize_topic(all_messages, "crypto", "₿", date_str)

    print(f"\n{'━'*20}\n{us_text}\n")
    print(f"{'━'*20}\n{crypto_text}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="요약 출력만 (봇 전송 X)")
    args = parser.parse_args()

    if args.once:
        asyncio.run(main_once())
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        print("❌ TELEGRAM_BOT_TOKEN 미설정", file=sys.stderr)
        sys.exit(1)

    asyncio.run(poll(token))


if __name__ == "__main__":
    main()
