"""
장 시작 전 프리뷰 브리핑 — 매일 08:00 KST 자동 실행 (launchd)

  · 미국 선물 (S&P500 선물, 나스닥 선물, 다우 선물)
  · 야간 BTC/ETH 가격 동향
  · 주요 환율 (USD/KRW, USD/JPY)
  · 오늘 주목할 경제 지표·이벤트
  → 텔레그램 전송 (2~3분 소요)

실행:
  .venv/bin/python premarket_briefing.py            # 생성 + 전송
  .venv/bin/python premarket_briefing.py --no-send  # 출력만
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

import requests
import pytz

from claude_agent_sdk import ClaudeSDKClient, AssistantMessage, TextBlock
from claude_agent import (build_options, start_watchdog, usage_limit_active,
                          check_generation_text, GenerationError, UsageLimitError,
                          notify_owner, report_usage_limit, generation_lock)
import market_calendar

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

KST = pytz.timezone("Asia/Seoul")


def _build_prompt(date_str: str, events_block: str = "") -> str:
    ev_block = (
        f"\n[이번 주 예정 이벤트 — 확정 일정 데이터 (이 목록만 사용, 추측으로 일정 만들지 말 것)]\n"
        f"{events_block}\n"
    ) if events_block else ""
    ev_section = (
        "\n🗓️ 예정 이벤트\n"
        "위 확정 일정 데이터의 항목을 날짜 순으로 나열 (한 줄씩, 데이터에 없는 일정 금지)\n"
    ) if events_block else ""
    ev_step = (
        "5. 오늘·이번 주 예정 이벤트가 오늘 장에 미칠 영향을 주목 포인트에 반영"
        if events_block else ""
    )

    return f"""오늘({date_str}) 국내 장 시작 전 프리뷰를 작성해줘. 간결하고 핵심만.
{ev_block}
[작업 순서]
1. get_us_market_index → S&P500·NASDAQ·Dow 현재값 (선물 또는 전일 마감)
2. get_crypto_market → BTC·ETH 현재가·등락률
3. get_stock_rsi (symbol=KRW=X, market=NASDAQ) → 달러/원 환율
4. 조회한 수치 기반으로 오늘 장 영향 요인 분석
{ev_step}

[형식 규칙]
- ** 볼드 마크다운 절대 사용 금지
- 마크다운 헤더(#) 사용 금지
- 도구 사용 내역·메타 정보 출력 금지
- 전체 300~500자, 짧고 핵심만

[정확히 이 구조로 출력]

🌅 {date_str} 장 시작 전 체크

💵 미국 증시 (전일 마감)
S&P500  X,XXX.XX (▲/▼X.XX%)
NASDAQ  X,XXX.XX (▲/▼X.XX%)
Dow     X,XXX.XX (▲/▼X.XX%)

🪙 크립토 현재
BTC $XX,XXX (▲/▼X.X%)
ETH $X,XXX (▲/▼X.X%)

💱 환율
달러/원 X,XXX.XX원
{ev_section}
📌 오늘 주목 포인트
• 포인트 1 (오늘 장에 영향 줄 요소)
• 포인트 2
• 포인트 3

반드시 도구 호출로 실제 수치 확인. 추측 금지."""


async def generate_preview(date_str: str, events_block: str = "") -> str:
    prompt = _build_prompt(date_str, events_block)
    options = build_options(model="haiku")  # 빠른 응답용 haiku
    chunks = []

    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for msg in client.receive_response():
            if not isinstance(msg, AssistantMessage):
                continue
            has_tool = any(hasattr(b, "name") and hasattr(b, "input") for b in msg.content)
            for block in msg.content:
                if isinstance(block, TextBlock) and not has_tool:
                    chunks.append(block.text)
                elif hasattr(block, "name"):
                    print(f"  🔧 {getattr(block, 'name', '?')}", flush=True)

    text = "".join(chunks).strip()
    check_generation_text(text, require_markers=("🌅", "💵", "🪙", "💱", "📌"), min_markers=3)
    for marker in ["🌅", "💵", "━"]:
        idx = text.find(marker)
        if idx > 0:
            text = text[idx:]
            break
    return text


def send_telegram(text: str, token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok = True
    for cid in chat_id.split(","):
        cid = cid.strip()
        if not cid:
            continue
        r = requests.post(url, data={
            "chat_id": cid,
            "text": text,
            "disable_web_page_preview": "true",
        })
        if not r.ok:
            print(f"❌ 전송 실패 ({cid}): {r.text}", file=sys.stderr)
            ok = False
    return ok


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-send", action="store_true")
    args = parser.parse_args()

    now_kst = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    date_str = f"{now_kst.strftime('%Y-%m-%d')} ({weekdays[now_kst.weekday()]})"

    print(f"🌅 장 시작 전 프리뷰 생성 ({now_kst.strftime('%Y-%m-%d %H:%M')})", flush=True)
    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        sys.exit(0)
    # asyncio 타임아웃이 SDK 취소 흡수로 무력화될 수 있어 프로세스 데드라인 별도 설치
    start_watchdog(
        1800, "프리마켓 프리뷰 파이프라인 30분 초과",
        notify=lambda: notify_owner("❌ 프리마켓 프리뷰가 30분을 초과해 강제 종료되었습니다 (워치독)."),
    )


    print("🗓️ 예정 이벤트 조회 중...", flush=True)
    try:
        events = market_calendar.events_block(days=7)
        print(f"  → {len(events.splitlines()) if events else 0}건", flush=True)
    except Exception as e:
        events = ""
        print(f"  ⚠️ 캘린더 조회 실패 (이벤트 없이 진행): {e}", flush=True)

    try:
        # 다른 스케줄 브리핑과 동시에 돌며 사용량을 몰아 쓰는 것을 방지
        with generation_lock():
            text = await asyncio.wait_for(generate_preview(date_str, events), timeout=540)
    except TimeoutError as e:
        print(f"❌ {e}", file=sys.stderr, flush=True)
        notify_owner(f"⚠️ 프리마켓 프리뷰: 선행 생성 작업이 끝나지 않아 대기 중 타임아웃됐습니다.\n{str(e)[:150]}")
        sys.exit(1)
    except asyncio.TimeoutError:
        print("❌ 생성 시간 초과(9분) — 중단", file=sys.stderr, flush=True)
        notify_owner("⚠️ 프리마켓 프리뷰 생성이 9분을 초과해 중단되었습니다.")
        sys.exit(1)
    except UsageLimitError as e:
        # 마커를 남겨야 이후 09~15시 krsurge 등 다른 스케줄 작업들이 헛되이 재시도하지 않는다
        print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr, flush=True)
        report_usage_limit("프리마켓 프리뷰")
        sys.exit(1)
    except GenerationError as e:
        print(f"❌ 생성 실패(오류 응답·구조 붕괴): {e}", file=sys.stderr, flush=True)
        notify_owner(f"⚠️ 프리마켓 프리뷰 생성 실패 — 공개 발송 건너뜀\n{str(e)[:200]}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 생성 실패: {e}", file=sys.stderr, flush=True)
        notify_owner(f"⚠️ 프리마켓 프리뷰 생성 실패 — 발송 건너뜀\n{str(e)[:150]}")
        sys.exit(1)

    if not text.strip():
        print("❌ 빈 응답", file=sys.stderr, flush=True)
        sys.exit(1)

    print("✅ 생성 완료", flush=True)

    if args.no_send:
        print("\n" + text)
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("⚠️  TELEGRAM 환경변수 없음", flush=True)
        print(text)
        return

    if send_telegram(text, token, chat_id):
        print("✅ 전송 완료", flush=True)
    else:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
