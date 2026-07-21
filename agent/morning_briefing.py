"""
새벽 미국 증시 + 크립토 뉴스 브리핑.

수집된 채널 메시지 전체에서 Claude가 토픽별로 분류:
  🇺🇸 미국 증시 브리핑 (1개 메시지)
  ₿  크립토 브리핑    (1개 메시지)

실행:
  .venv/bin/python morning_briefing.py            # 전송
  .venv/bin/python morning_briefing.py --no-send  # 터미널 출력만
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
from telethon.tl.types import Channel, Chat, MessageEntityUrl, MessageEntityTextUrl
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


async def collect_all_messages(channels: list[str], per_channel: int = 25, hours: int = 24,
                               timestamp: bool = True) -> list[str]:
    """모든 채널 메시지를 시간순으로 합쳐서 반환. hours로 수집 범위 조절(주말 정리는 48h)."""
    api_id = int(os.environ.get("TELEGRAM_API_ID", "0"))
    api_hash = os.environ.get("TELEGRAM_API_HASH", "")
    phone = os.environ.get("TELEGRAM_PHONE", "")

    all_messages = []
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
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

            count = 0
            try:
                async for msg in client.iter_messages(entity, limit=per_channel * 3):
                    if not msg.date:
                        continue
                    msg_dt = msg.date if msg.date.tzinfo else msg.date.replace(tzinfo=timezone.utc)
                    if msg_dt < cutoff:
                        break
                    if msg.text and msg.text.strip():
                        # 작성 시각(KST) prefix — 블로그 브리핑은 전날 회고 구분에 사용.
                        # 아침 한줄요약(morning_briefing)은 timestamp=False로 원본 그대로 사용.
                        if timestamp:
                            ts = msg_dt.astimezone(KST).strftime("%m-%d %H:%M")
                            text = f"[{ts}] {msg.text.strip()}"
                        else:
                            text = msg.text.strip()
                        # 엔티티에서 URL 추출 (텍스트에 없는 하이퍼링크)
                        if msg.entities:
                            extra_urls = []
                            for ent in msg.entities:
                                if isinstance(ent, MessageEntityUrl):
                                    url = msg.text[ent.offset:ent.offset + ent.length]
                                    if url not in text:
                                        extra_urls.append(url)
                                elif isinstance(ent, MessageEntityTextUrl):
                                    if ent.url not in text:
                                        extra_urls.append(ent.url)
                            if extra_urls:
                                text += "\n" + " ".join(extra_urls)
                        all_messages.append(text)
                        count += 1
                        if count >= per_channel:
                            break
            except Exception as e:
                print(f"  ⚠️  '{name}' 수집 실패: {e}", file=sys.stderr)
            if count:
                print(f"  📥 '{name}': {count}개")

    return all_messages


def dedup_messages(msgs: list[str]) -> list[str]:
    """채널 간 포워딩으로 중복된 메시지 제거 — 공백 정규화한 앞 120자 기준.
    앞의 [MM-DD HH:MM] 타임스탬프는 채널마다 달라지므로 키에서 제외."""
    import re
    seen: set[str] = set()
    out: list[str] = []
    for m in msgs:
        body = re.sub(r"^\[\d{2}-\d{2} \d{2}:\d{2}\]\s*", "", m)
        key = " ".join(body.split())[:120].lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out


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


async def summarize_topic(all_messages: list[str], topic: str, emoji: str, date_str: str) -> str:
    """전체 메시지에서 특정 토픽만 추려 요약."""
    msgs_text = "\n".join(f"- {m}" for m in all_messages)

    if topic == "us_stocks":
        topic_desc = "미국 주식 시장 (나스닥, S&P500, 개별 종목, 금리, 경제지표, 연준 등)"
        header = f"🇺🇸 *미국 증시 브리핑*"
    else:
        topic_desc = "암호화폐·크립토 (비트코인, 이더리움, 알트코인, ETF, 규제 등)"
        header = f"₿ *크립토 브리핑*"

    prompt = (
        f"아래 메시지들에서 [{topic_desc}] 관련 내용만 추려 요약해줘.\n\n"
        f"[출력 규칙]\n"
        f"- 첫 줄: {header}\n"
        f"  {date_str}\n"
        f"  (이 두 줄만 고정, 나머지는 아래 형식)\n"
        f"- 빈 줄 하나 후 불릿 포인트(•)로 핵심 5~7개\n"
        f"- *별표*로 핵심 수치·종목·코인명 강조\n"
        f"- 메시지에 URL이 포함돼 있으면 관련 불릿 끝에 [링크](url) 형식으로 추가\n"
        f"- 표(table) 절대 금지, 마크다운 헤더(#) 금지\n"
        f"- 모바일 한 줄 너비 준수\n"
        f"- 해당 토픽 내용이 없으면 '• 관련 소식 없음' 한 줄\n\n"
        f"[메시지 전체]\n{msgs_text}"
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

    print(f"🌅 모닝 브리핑 시작 ({now_kst.strftime('%Y-%m-%d %H:%M')})")
    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        sys.exit(0)
    print(f"   채널: {', '.join(channels)}")

    # 아침 한줄요약은 24h 요약이라 세션 구분이 불필요 → 타임스탬프 prefix 없이 원본 그대로
    all_messages = await collect_all_messages(channels, timestamp=False)
    if not all_messages:
        print("⚠️  수집된 메시지 없음")
        sys.exit(0)

    print(f"   총 {len(all_messages)}개 메시지 수집")

    try:
        print("  🤖 미국 증시 요약 중...")
        us_text = await summarize_topic(all_messages, "us_stocks", "🇺🇸", date_str)

        print("  🤖 크립토 요약 중...")
        crypto_text = await summarize_topic(all_messages, "crypto", "₿", date_str)
    except UsageLimitError as e:
        print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr)
        report_usage_limit("모닝 브리핑")
        sys.exit(1)
    except GenerationError as e:
        print(f"❌ API/인증 오류 감지: {e}", file=sys.stderr)
        report_generation_error("모닝 브리핑", str(e))
        sys.exit(1)

    if args.no_send:
        print(f"\n{'━'*20}\n{us_text}\n")
        print(f"{'━'*20}\n{crypto_text}")
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]
    if not token or not chat_ids:
        print("⚠️  TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 없음")
        sys.exit(1)

    print(f"📤 전송 중... ({len(chat_ids)}개 대상)")
    send_to_all(us_text, token, chat_ids)
    print("  ✅ 미국 증시 브리핑 전송")
    send_to_all(crypto_text, token, chat_ids)
    print("  ✅ 크립토 브리핑 전송")
    print("✅ 모닝 브리핑 완료")


if __name__ == "__main__":
    asyncio.run(main())
