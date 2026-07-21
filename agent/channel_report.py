"""
텔레그램 채널 메시지 수집 → Claude 요약 → 봇 전송.

전송 구조:
  1) 헤더 메시지: "📡 채널 브리핑 날짜"
  2) 채널별 개별 메시지: "📢 채널명 + 핵심 내용"
  3) 종합 메시지: "💡 전체 종합"

실행:
  .venv/bin/python channel_report.py            # 수집 + 요약 + 전송
  .venv/bin/python channel_report.py --no-send  # 터미널 출력만
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests
import pytz
from telethon import TelegramClient
from telethon.tl.types import Channel, Chat
from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, TextBlock
from claude_agent import (UsageLimitError, GenerationError, is_usage_limit_text,
                          check_generation_text, usage_limit_active,
                          report_usage_limit, report_generation_error)

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

KST = pytz.timezone("Asia/Seoul")
SESSION_PATH = "/Users/kms/Documents/claude/telegram-blog-bot/session_telegram_bot"


def _load_channels() -> list[str]:
    raw = os.environ.get("MONITOR_CHANNELS", "")
    return [c.strip() for c in raw.split(",") if c.strip()]


async def collect_messages(channels: list[str]) -> dict[str, list[str]]:
    """지정된 채널에서 최근 24시간 메시지 수집."""
    api_id = int(os.environ.get("TELEGRAM_API_ID", "0"))
    api_hash = os.environ.get("TELEGRAM_API_HASH", "")
    phone = os.environ.get("TELEGRAM_PHONE", "")

    result: dict[str, list[str]] = {}
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)

    target_set = {c.lstrip("@").lower() for c in channels}
    target_names = {c.lstrip("@") for c in channels}

    async with TelegramClient(SESSION_PATH, api_id, api_hash) as client:
        await client.start(phone=phone)

        async for dialog in client.iter_dialogs():
            entity = dialog.entity
            if not isinstance(entity, (Channel, Chat)):
                continue

            name = dialog.name or ""
            username = getattr(entity, "username", None) or ""

            matched = (
                username.lower() in target_set
                or name in target_names
                or name.lower() in target_set
            )
            if not matched:
                continue

            messages = []
            try:
                async for msg in client.iter_messages(entity, limit=100):
                    if not msg.date:
                        continue
                    msg_dt = msg.date if msg.date.tzinfo else msg.date.replace(tzinfo=timezone.utc)
                    if msg_dt < cutoff:
                        break
                    if msg.text and msg.text.strip():
                        messages.append(msg.text.strip())
            except Exception as e:
                print(f"  ⚠️  '{name}' 수집 실패: {e}", file=sys.stderr)
                continue

            if messages:
                result[name] = messages
                print(f"  📥 '{name}': {len(messages)}개 메시지")

    return result


async def _ask_claude(prompt: str) -> str:
    options = ClaudeAgentOptions(
        model="sonnet",
        permission_mode="bypassPermissions",
        max_turns=1,
    )

    async def _run() -> str:
        chunks = []
        async with ClaudeSDKClient(options=options) as client:
            await client.query(prompt)
            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        if isinstance(block, TextBlock) and block.text:
                            chunks.append(block.text)
        out = "".join(chunks).strip()
        check_generation_text(out)
        return out

    # 스트림 정지(한도·네트워크) 시 무한 대기 방지
    return await asyncio.wait_for(_run(), timeout=300)


async def summarize_channel(name: str, messages: list[str]) -> str:
    """채널 하나의 메시지를 요약. 반환값: 불릿 포인트 텍스트만."""
    msgs_text = "\n".join(f"{i}. {m}" for i, m in enumerate(messages[:20], 1))
    prompt = (
        f"아래는 텔레그램 채널 '{name}'의 오늘 메시지들이다.\n"
        f"투자/시장 관점에서 중요한 내용만 3~5개 불릿으로 요약해줘.\n\n"
        f"[규칙]\n"
        f"- 불릿 포인트(•)만 출력. 제목·헤더 없음\n"
        f"- *별표*로 핵심 수치나 종목명 강조\n"
        f"- 광고·무의미·중복 메시지 제외\n"
        f"- 한 줄이 모바일 화면 너비 초과하지 않게\n"
        f"- 요약할 내용이 없으면 '• 특이사항 없음' 한 줄만\n\n"
        f"[메시지]\n{msgs_text}"
    )
    return await _ask_claude(prompt)


async def summarize_overall(summaries: dict[str, str]) -> str:
    """전체 채널 요약을 종합해 오늘의 핵심 메시지 생성."""
    combined = "\n".join(f"[{ch}]\n{s}" for ch, s in summaries.items())
    prompt = (
        f"아래는 오늘 여러 채널의 요약이다.\n"
        f"투자자 관점에서 오늘 꼭 알아야 할 핵심 메시지를 2~3줄로 종합해줘.\n\n"
        f"[규칙]\n"
        f"- 불릿 없이 짧은 문장으로\n"
        f"- *별표*로 핵심 강조\n"
        f"- 모바일 가독성 유지\n\n"
        f"[채널별 요약]\n{combined}"
    )
    return await _ask_claude(prompt)


def _send_one(text: str, token: str, chat_id: str) -> bool:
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


def send_to_all(text: str, token: str, chat_ids: list[str]) -> bool:
    ok = True
    for cid in chat_ids:
        if not _send_one(text, token, cid):
            print(f"❌ {cid} 전송 실패", file=sys.stderr)
            ok = False
    return ok


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-send", action="store_true")
    args = parser.parse_args()

    channels = _load_channels()
    if not channels:
        print("⚠️  MONITOR_CHANNELS 가 비어 있습니다.")
        sys.exit(0)

    now_kst = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    date_str = f"{now_kst.strftime('%Y-%m-%d')} ({weekdays[now_kst.weekday()]})"

    print(f"📡 채널 브리핑 시작 ({now_kst.strftime('%Y-%m-%d %H:%M')})")
    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        sys.exit(0)
    print(f"   대상: {', '.join(channels)}")

    messages_by_channel = await collect_messages(channels)
    if not messages_by_channel:
        print("⚠️  수집된 메시지 없음 (채널명 확인 필요)")
        sys.exit(0)

    # 채널별 개별 요약
    try:
        summaries: dict[str, str] = {}
        for name, msgs in messages_by_channel.items():
            print(f"  🤖 '{name}' 요약 중...")
            summaries[name] = await summarize_channel(name, msgs)

        # 전체 종합
        print("  🤖 종합 요약 중...")
        overall = await summarize_overall(summaries)
    except UsageLimitError as e:
        print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr)
        report_usage_limit("채널 브리핑")
        sys.exit(1)
    except GenerationError as e:
        print(f"❌ API/인증 오류 감지: {e}", file=sys.stderr)
        report_generation_error("채널 브리핑", str(e))
        sys.exit(1)

    # 출력 구성
    header = f"📡 *채널 브리핑*\n{date_str}"
    channel_blocks = {
        name: summary
        for name, summary in summaries.items()
    }
    footer = f"💡 *종합*\n{overall}"

    if args.no_send:
        print(f"\n{header}\n")
        for block in channel_blocks.values():
            print(f"{'━'*20}\n{block}\n")
        print(f"{'━'*20}\n{footer}")
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]
    if not token or not chat_ids:
        print("⚠️  TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 없음")
        sys.exit(1)

    print(f"📤 텔레그램 전송 중... ({len(chat_ids)}개 대상)")
    send_to_all(header, token, chat_ids)
    for name, block in channel_blocks.items():
        send_to_all(block, token, chat_ids)
        print(f"  ✅ '{name}' 전송")
    send_to_all(footer, token, chat_ids)
    print("✅ 채널 브리핑 전송 완료")


if __name__ == "__main__":
    asyncio.run(main())
