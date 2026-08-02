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
import subprocess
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

# --once 테스트 모드에서만 직접 호출
from morning_briefing import collect_all_messages, summarize_topic, _load_channels

VENV_PYTHON = Path(__file__).parent / ".venv/bin/python"
MORNING_BRIEFING_SCRIPT = Path(__file__).parent / "morning_briefing.py"
KOSPI_BRIEFING_SCRIPT = Path(__file__).parent / "kospi_briefing.py"
US_BRIEFING_SCRIPT = Path(__file__).parent / "us_briefing.py"
CRYPTO_BRIEFING_SCRIPT = Path(__file__).parent / "crypto_briefing.py"
WEEKLY_BRIEFING_SCRIPT = Path(__file__).parent / "weekly_briefing.py"

# 동시 뉴스 요청 방지 (세션 충돌 예방)
_NEWS_LOCK = asyncio.Lock()

KST = pytz.timezone("Asia/Seoul")

BASE_URL = "http://localhost:8001/api/v1"

REPORT_DIR = Path(__file__).parent / "reports"
BLOG_DIR = Path(__file__).parent / "blog_drafts"
US_BLOG_DIR = Path(__file__).parent / "blog_drafts_us"
CRYPTO_BLOG_DIR = Path(__file__).parent / "blog_drafts_crypto"
WEEKLY_BLOG_DIR = Path(__file__).parent / "blog_drafts_weekly"

HELP_TEXT = (
    "📋 사용 가능한 명령어\n\n"
    "🔬 종목 심층 분석\n"
    "• /분석 <종목> — 기술적 차트 + 기술·기본·뉴스·전망 종합 분석\n"
    "  예) /분석 삼성전자   /분석 AAPL   /분석 BTC\n\n"
    "🇰🇷 국내 증시 (매일 17:00 자동)\n"
    "• /블로그 — KOSPI 채널 수집 → 블로그 초안 + 카드 이미지 생성 → 전송\n"
    "• /블로그수정 <내용> — 최신 국내 초안을 지시에 맞게 수정 → 카드 재생성\n"
    "• /카드재생성 — 기존 국내 초안으로 카드만 다시 생성\n\n"
    "🇺🇸 미국 증시 (매일 07:00 자동)\n"
    "• /미국블로그 — 미국 채널 수집 → 블로그 초안 + 카드 생성 → 전송\n"
    "• /미국블로그수정 <내용> — 최신 미국 초안 수정 → 카드 재생성\n"
    "• /미국카드재생성 — 기존 미국 초안으로 카드만 다시 생성\n\n"
    "🪙 암호화폐 (매일 06:30 자동)\n"
    "• /암호화폐 — 크립토 채널 수집 → 블로그 초안 + 카드 생성 → 전송\n"
    "• /암호화폐수정 <내용> — 최신 크립토 초안 수정 → 카드 재생성\n"
    "• /암호화폐카드 — 기존 크립토 초안으로 카드만 다시 생성\n\n"
    "📆 주간 요약 (매주 월요일 09:30 자동)\n"
    "• /주간브리핑 — 지난주 KR·US·Crypto 흐름 주간 요약 생성 → 전송\n\n"
    "📰 뉴스 브리핑 (수동)\n"
    "• /뉴스 — 미국 증시 + 크립토 통합 브리핑\n"
    "• /주식 — 미국 증시 브리핑만\n"
    "• /크립토 — 크립토 브리핑만\n\n"
    "🔍 종목 조회\n"
    "• /종목 <검색어> — RSI·현재가·뉴스 즉시 조회\n"
    "  예) /종목 삼성전자   /종목 AAPL\n\n"
    "📊 기타\n"
    "• /리포트 — 오늘 시장 리포트 재전송\n"
    "• /도움 — 이 안내 메시지\n\n"
    "⏱ 분석: 1~3분 | 뉴스: 1~2분 | 블로그: 3~5분"
)


def _date_str() -> str:
    now = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    return f"{now.strftime('%Y-%m-%d')} ({weekdays[now.weekday()]})"


def _send_cards(token: str, chat_id: int, png_paths: list, default_caption: str = "📊 브리핑") -> None:
    """카드 목록 순서대로 전송. combined 이미지는 건너뜀."""
    if not png_paths:
        return
    individual = [p for p in png_paths if not p.stem.endswith("combined")]
    total = len(individual)
    for i, png in enumerate(individual):
        if i == 0:
            label = default_caption
        else:
            label = f"⭐ 특징주 {i}/{total - 1}"
        send_photo(token, chat_id, png, label)


def send_photo(token: str, chat_id: int, png_path: Path, caption: str = "") -> bool:
    """PNG 파일을 텔레그램 이미지로 전송."""
    url = f"https://api.telegram.org/bot{token}/sendDocument"
    try:
        with open(png_path, "rb") as f:
            r = requests.post(url, data={"chat_id": chat_id, "caption": caption}, files={"document": f}, timeout=30)
        return r.ok
    except Exception as e:
        print(f"⚠️ 사진 전송 실패: {e}", file=sys.stderr)
        return False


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


def _parse_morning_output(stdout: str) -> tuple[str, str]:
    """morning_briefing --no-send 출력에서 증시·크립토 섹션 추출."""
    sep = "━" * 20
    us_text = ""
    crypto_text = ""
    for part in stdout.split(sep):
        stripped = part.strip()
        if not stripped:
            continue
        if "미국 증시 브리핑" in stripped or stripped.startswith("🇺🇸"):
            us_text = stripped
        elif "크립토 브리핑" in stripped or stripped.startswith("₿"):
            crypto_text = stripped
    return us_text, crypto_text


def _news_channels(mode: str) -> str:
    """mode별 채널 문자열 반환. MONITOR_CHANNELS 폴백."""
    fallback = os.environ.get("MONITOR_CHANNELS", "")
    us_raw = os.environ.get("US_CHANNELS") or fallback
    crypto_raw = os.environ.get("CRYPTO_CHANNELS") or fallback
    if mode == "stock":
        return us_raw
    if mode == "crypto":
        return crypto_raw
    # "all": 두 채널 합집합 (중복 제거)
    seen, merged = set(), []
    for ch in (us_raw + "," + crypto_raw).split(","):
        ch = ch.strip()
        if ch and ch not in seen:
            seen.add(ch)
            merged.append(ch)
    return ",".join(merged)


async def handle_news(token: str, chat_id: int, mode: str) -> None:
    """뉴스 수집·요약 후 응답. mode: 'all' | 'stock' | 'crypto'"""
    channels_str = _news_channels(mode)
    if not channels_str:
        send_message(token, chat_id, "⚠️ 채널이 설정되지 않았습니다.\n`.env`의 `US_CHANNELS` / `CRYPTO_CHANNELS`를 확인하세요.")
        return

    if _NEWS_LOCK.locked():
        send_message(token, chat_id, "⏳ 이미 다른 뉴스 요청을 처리 중입니다. 잠시 후 다시 시도해주세요.")
        return

    async with _NEWS_LOCK:
        send_message(token, chat_id, "⏳ 채널 메시지 수집 중... (1~2분 소요)")

        # MONITOR_CHANNELS를 mode별 채널로 덮어써서 subprocess에 전달
        sub_env = os.environ.copy()
        sub_env["MONITOR_CHANNELS"] = channels_str

        loop = asyncio.get_event_loop()
        try:
            # 별도 프로세스로 실행 → Telethon 세션 충돌 방지
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        [str(VENV_PYTHON), "-u", str(MORNING_BRIEFING_SCRIPT), "--no-send"],
                        capture_output=True,
                        text=True,
                        cwd=str(Path(__file__).parent),
                        env=sub_env,
                    ),
                ),
                timeout=180.0,
            )
        except asyncio.TimeoutError:
            send_message(token, chat_id, "⏰ 수집 시간 초과 (3분). 잠시 후 다시 시도해주세요.")
            return
        except Exception as e:
            send_message(token, chat_id, f"❌ 실행 오류: {e}")
            return

        us_text, crypto_text = _parse_morning_output(result.stdout)

        if not us_text and not crypto_text:
            err = (result.stderr or "").strip()
            detail = f"\n{err[:300]}" if err else ""
            send_message(token, chat_id, f"⚠️ 브리핑 내용을 가져오지 못했습니다.{detail}")
            return

        if mode in ("all", "stock"):
            if us_text:
                send_message(token, chat_id, us_text)
            else:
                send_message(token, chat_id, "⚠️ 미국 증시 브리핑 내용이 없습니다.")

        if mode in ("all", "crypto"):
            if crypto_text:
                send_message(token, chat_id, crypto_text)
            else:
                send_message(token, chat_id, "⚠️ 크립토 브리핑 내용이 없습니다.")


_BLOG_LOCK = asyncio.Lock()


async def handle_blog(token: str, chat_id: int) -> None:
    """국내 시장 블로그 초안 생성 → 해당 채팅으로 전송."""
    if _BLOG_LOCK.locked():
        send_message(token, chat_id, "⏳ 이미 블로그 초안 생성 중입니다. 잠시 후 다시 시도해주세요.")
        return

    async with _BLOG_LOCK:
        send_message(token, chat_id, "📝 국내 시장 블로그 초안 생성 중... (3~5분 소요)")

        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        [str(VENV_PYTHON), "-u", str(KOSPI_BRIEFING_SCRIPT), "--no-send"],
                        capture_output=True,
                        text=True,
                        cwd=str(Path(__file__).parent),
                    ),
                ),
                timeout=360.0,
            )
        except asyncio.TimeoutError:
            send_message(token, chat_id, "⏰ 생성 시간 초과 (6분). 나중에 다시 시도해주세요.")
            return
        except Exception as e:
            send_message(token, chat_id, f"❌ 실행 오류: {e}")
            return

        # stdout에서 블로그 본문 추출
        output = result.stdout
        marker = "--- 블로그 초안 ---"
        idx = output.find(marker)
        blog_text = output[idx + len(marker):].strip() if idx >= 0 else ""

        if not blog_text:
            err = (result.stderr or "").strip()
            send_message(token, chat_id, f"⚠️ 초안 생성 실패\n{err[:300] if err else '알 수 없는 오류'}")
            return

        # 카드 이미지 생성 및 전송
        try:
            from kospi_card import generate_cards
            send_message(token, chat_id, "🎨 카드 이미지 생성 중...")
            png_paths = await generate_cards(blog_text, _date_str(), BLOG_DIR)
            _send_cards(token, chat_id, png_paths, "📊 국내 증시 마감 브리핑")
        except Exception as e:
            send_message(token, chat_id, f"⚠️ 카드 생성 실패 (텍스트는 정상): {e}")

        # 텍스트 분할 전송
        MAX = 3800
        for i in range(0, len(blog_text), MAX):
            send_message(token, chat_id, blog_text[i:i + MAX])


async def _revise_with_claude(original: str, instruction: str) -> str:
    """Claude SDK로 블로그 텍스트 수정. 수정된 전문 반환.

    KR/US/크립토 수정 명령이 전부 이 함수 하나를 거치므로, 사용량 한도 감지·
    스케줄 브리핑과의 동시 실행 방지를 여기 한 곳에만 넣으면 셋 다 커버된다.
    """
    from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, TextBlock
    from claude_agent import (usage_limit_active, check_generation_text, UsageLimitError,
                              report_usage_limit, generation_lock)

    # 스케줄 브리핑이 방금 한도를 쳤으면(마커 2시간 이내) 여기서도 바로 건너뛴다.
    if usage_limit_active():
        raise UsageLimitError("클로드 사용량 한도로 수정을 건너뛰었습니다. 잠시 후(최대 2시간) 다시 시도해주세요.")

    options = ClaudeAgentOptions(
        permission_mode="bypassPermissions",
        max_turns=5,
    )
    prompt = (
        f"아래 블로그 초안을 다음 지시에 따라 수정해줘.\n\n"
        f"[수정 지시]\n{instruction}\n\n"
        f"[원본 초안]\n{original}\n\n"
        f"수정된 전체 텍스트만 출력해. 설명·부연·머리말 없이 블로그 본문만."
    )
    async def _run() -> str:
        chunks = []
        async with ClaudeSDKClient(options=options) as client:
            await client.query(prompt)
            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        if isinstance(block, TextBlock):
                            chunks.append(block.text)
        return "".join(chunks).strip()

    try:
        # 스케줄 브리핑과 동시에 돌며 사용량을 몰아 쓰는 것을 방지 — 선행 생성이 있으면 대기
        with generation_lock(timeout_sec=420):
            # CLI 스트림이 멈추면(사용량 한도·네트워크) 락을 쥔 채 무한 대기 → 봇 먹통.
            # 반드시 시간 제한으로 끊는다.
            text = await asyncio.wait_for(_run(), timeout=420)
    except TimeoutError as e:
        # generation_lock 대기 타임아웃 — Claude는 호출되지 않았으므로 한도 소모 없음
        raise RuntimeError("다른 생성 작업이 밀려 있어 대기 중 시간 초과됐습니다. 잠시 후 다시 시도해주세요.") from e

    try:
        check_generation_text(text)
    except UsageLimitError:
        report_usage_limit("블로그 수정")
        raise
    return text


async def handle_blog_revise(token: str, chat_id: int, instruction: str) -> None:
    """최신 블로그 초안 수정 → 카드 재생성 → 전송."""
    drafts = sorted(BLOG_DIR.glob("**/*.txt"), reverse=True) if BLOG_DIR.exists() else []
    if not drafts:
        send_message(token, chat_id, "❌ 수정할 블로그 초안이 없습니다. 먼저 /블로그 로 생성해주세요.")
        return

    if _BLOG_LOCK.locked():
        send_message(token, chat_id, "⏳ 다른 블로그 작업이 진행 중입니다. 잠시 후 다시 시도해주세요.")
        return

    async with _BLOG_LOCK:
        latest = drafts[0]
        original = latest.read_text(encoding="utf-8")
        send_message(token, chat_id, f"✏️ 블로그 수정 중...\n📋 {instruction[:80]}")

        try:
            revised = await _revise_with_claude(original, instruction)
        except Exception as e:
            send_message(token, chat_id, f"❌ 수정 실패: {e}")
            return

        if not revised:
            send_message(token, chat_id, "❌ Claude가 수정 결과를 반환하지 않았습니다.")
            return

        # 수정본 저장
        ts = datetime.now(KST).strftime("%Y-%m-%d_%H%M")
        new_path = BLOG_DIR / f"{ts}_revised.txt"
        BLOG_DIR.mkdir(exist_ok=True)
        new_path.write_text(revised, encoding="utf-8")

        # 카드 재생성
        send_message(token, chat_id, "🎨 카드 이미지 재생성 중...")
        try:
            from kospi_card import generate_cards
            png_paths = await generate_cards(revised, _date_str(), BLOG_DIR)
            _send_cards(token, chat_id, png_paths, "📊 국내 증시 마감 브리핑")
        except Exception as e:
            send_message(token, chat_id, f"⚠️ 카드 재생성 실패: {e}")

        # 수정된 텍스트 전송
        MAX = 3800
        for i in range(0, len(revised), MAX):
            send_message(token, chat_id, revised[i:i + MAX])


async def handle_blog_cards(token: str, chat_id: int) -> None:
    """최신 블로그 초안으로 카드 이미지만 재생성 → 전송."""
    drafts = sorted(BLOG_DIR.glob("**/*.txt"), reverse=True) if BLOG_DIR.exists() else []
    if not drafts:
        send_message(token, chat_id, "❌ 블로그 초안이 없습니다. 먼저 /블로그 로 생성해주세요.")
        return

    latest = drafts[0]
    text = latest.read_text(encoding="utf-8")
    send_message(token, chat_id, f"🎨 카드 재생성 중...\n📋 기준 파일: `{latest.stem}`")

    try:
        from kospi_card import generate_cards
        png_paths = await generate_cards(text, _date_str(), BLOG_DIR)
    except Exception as e:
        send_message(token, chat_id, f"❌ 카드 생성 실패: {e}")
        return

    if not png_paths:
        send_message(token, chat_id, "❌ 카드를 생성하지 못했습니다.")
        return

    _send_cards(token, chat_id, png_paths, "📊 국내 증시 마감 브리핑")
    send_message(token, chat_id, f"✅ 카드 전송 완료")


_US_BLOG_LOCK = asyncio.Lock()


async def handle_us_blog(token: str, chat_id: int) -> None:
    """미국 시장 블로그 초안 생성 → 카드 + 텍스트 전송."""
    if _US_BLOG_LOCK.locked():
        send_message(token, chat_id, "⏳ 미국 블로그 생성 중입니다. 잠시 후 다시 시도해주세요.")
        return

    async with _US_BLOG_LOCK:
        send_message(token, chat_id, "📝 미국 시장 블로그 초안 생성 중... (3~5분 소요)")

        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        [str(VENV_PYTHON), "-u", str(US_BRIEFING_SCRIPT), "--no-send"],
                        capture_output=True,
                        text=True,
                        cwd=str(Path(__file__).parent),
                    ),
                ),
                timeout=360.0,
            )
        except asyncio.TimeoutError:
            send_message(token, chat_id, "⏰ 생성 시간 초과 (6분). 나중에 다시 시도해주세요.")
            return
        except Exception as e:
            send_message(token, chat_id, f"❌ 실행 오류: {e}")
            return

        output = result.stdout
        marker = "--- 블로그 초안 ---"
        idx = output.find(marker)
        blog_text = output[idx + len(marker):].strip() if idx >= 0 else ""

        if not blog_text:
            err = (result.stderr or "").strip()
            send_message(token, chat_id, f"⚠️ 초안 생성 실패\n{err[:300] if err else '알 수 없는 오류'}")
            return

        try:
            from kospi_card import generate_cards
            send_message(token, chat_id, "🎨 카드 이미지 생성 중...")
            US_BLOG_DIR.mkdir(exist_ok=True)
            png_paths = await generate_cards(blog_text, _date_str(), US_BLOG_DIR, market="us")
            _send_cards(token, chat_id, png_paths, "📊 미국 증시 마감 브리핑")
        except Exception as e:
            send_message(token, chat_id, f"⚠️ 카드 생성 실패: {e}")

        MAX = 3800
        for i in range(0, len(blog_text), MAX):
            send_message(token, chat_id, blog_text[i:i + MAX])


async def handle_us_blog_revise(token: str, chat_id: int, instruction: str) -> None:
    """최신 미국 블로그 초안 수정 → 카드 재생성 → 전송."""
    US_BLOG_DIR.mkdir(exist_ok=True)
    drafts = sorted(US_BLOG_DIR.glob("**/*.txt"), reverse=True)
    if not drafts:
        send_message(token, chat_id, "❌ 수정할 미국 블로그 초안이 없습니다. 먼저 /미국블로그 로 생성해주세요.")
        return

    if _US_BLOG_LOCK.locked():
        send_message(token, chat_id, "⏳ 다른 미국 블로그 작업이 진행 중입니다.")
        return

    async with _US_BLOG_LOCK:
        original = drafts[0].read_text(encoding="utf-8")
        send_message(token, chat_id, f"✏️ 미국 블로그 수정 중...\n📋 {instruction[:80]}")

        try:
            revised = await _revise_with_claude(original, instruction)
        except Exception as e:
            send_message(token, chat_id, f"❌ 수정 실패: {e}")
            return

        if not revised:
            send_message(token, chat_id, "❌ Claude가 수정 결과를 반환하지 않았습니다.")
            return

        ts = datetime.now(KST).strftime("%Y-%m-%d_%H%M")
        (US_BLOG_DIR / f"{ts}_revised.txt").write_text(revised, encoding="utf-8")

        send_message(token, chat_id, "🎨 카드 이미지 재생성 중...")
        try:
            from kospi_card import generate_cards
            png_paths = await generate_cards(revised, _date_str(), US_BLOG_DIR, market="us")
            _send_cards(token, chat_id, png_paths, "📊 미국 증시 마감 브리핑")
        except Exception as e:
            send_message(token, chat_id, f"⚠️ 카드 재생성 실패: {e}")

        MAX = 3800
        for i in range(0, len(revised), MAX):
            send_message(token, chat_id, revised[i:i + MAX])


async def handle_us_blog_cards(token: str, chat_id: int) -> None:
    """최신 미국 블로그 초안으로 카드 이미지만 재생성."""
    US_BLOG_DIR.mkdir(exist_ok=True)
    drafts = sorted(US_BLOG_DIR.glob("**/*.txt"), reverse=True)
    if not drafts:
        send_message(token, chat_id, "❌ 미국 블로그 초안이 없습니다. 먼저 /미국블로그 로 생성해주세요.")
        return

    text = drafts[0].read_text(encoding="utf-8")
    send_message(token, chat_id, f"🎨 미국 카드 재생성 중...\n📋 기준: `{drafts[0].stem}`")

    try:
        from kospi_card import generate_cards
        png_paths = await generate_cards(text, _date_str(), US_BLOG_DIR, market="us")
    except Exception as e:
        send_message(token, chat_id, f"❌ 카드 생성 실패: {e}")
        return

    if not png_paths:
        send_message(token, chat_id, "❌ 카드를 생성하지 못했습니다.")
        return

    _send_cards(token, chat_id, png_paths, "📊 미국 증시 마감 브리핑")
    send_message(token, chat_id, "✅ 카드 전송 완료")


_CRYPTO_BLOG_LOCK = asyncio.Lock()


async def handle_crypto_blog(token: str, chat_id: int) -> None:
    """암호화폐 블로그 초안 생성 → 카드 + 텍스트 전송."""
    if _CRYPTO_BLOG_LOCK.locked():
        send_message(token, chat_id, "⏳ 암호화폐 블로그 생성 중입니다. 잠시 후 다시 시도해주세요.")
        return

    async with _CRYPTO_BLOG_LOCK:
        send_message(token, chat_id, "🪙 암호화폐 블로그 초안 생성 중... (3~5분 소요)")

        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        [str(VENV_PYTHON), "-u", str(CRYPTO_BRIEFING_SCRIPT), "--no-send"],
                        capture_output=True,
                        text=True,
                        cwd=str(Path(__file__).parent),
                    ),
                ),
                timeout=360.0,
            )
        except asyncio.TimeoutError:
            send_message(token, chat_id, "⏰ 생성 시간 초과 (6분). 나중에 다시 시도해주세요.")
            return
        except Exception as e:
            send_message(token, chat_id, f"❌ 실행 오류: {e}")
            return

        output = result.stdout
        marker = "--- 블로그 초안 ---"
        idx = output.find(marker)
        blog_text = output[idx + len(marker):].strip() if idx >= 0 else ""

        if not blog_text:
            err = (result.stderr or "").strip()
            send_message(token, chat_id, f"⚠️ 초안 생성 실패\n{err[:300] if err else '알 수 없는 오류'}")
            return

        try:
            from kospi_card import generate_cards
            send_message(token, chat_id, "🎨 카드 이미지 생성 중...")
            CRYPTO_BLOG_DIR.mkdir(exist_ok=True)
            png_paths = await generate_cards(blog_text, _date_str(), CRYPTO_BLOG_DIR, market="crypto")
            _send_cards(token, chat_id, png_paths, "🪙 암호화폐 마감 브리핑")
        except Exception as e:
            send_message(token, chat_id, f"⚠️ 카드 생성 실패: {e}")

        MAX = 3800
        for i in range(0, len(blog_text), MAX):
            send_message(token, chat_id, blog_text[i:i + MAX])


async def handle_crypto_blog_revise(token: str, chat_id: int, instruction: str) -> None:
    """최신 암호화폐 블로그 초안 수정 → 카드 재생성 → 전송."""
    CRYPTO_BLOG_DIR.mkdir(exist_ok=True)
    drafts = sorted(CRYPTO_BLOG_DIR.glob("**/*.txt"), reverse=True)
    if not drafts:
        send_message(token, chat_id, "❌ 수정할 암호화폐 블로그 초안이 없습니다. 먼저 /암호화폐 로 생성해주세요.")
        return

    if _CRYPTO_BLOG_LOCK.locked():
        send_message(token, chat_id, "⏳ 다른 암호화폐 블로그 작업이 진행 중입니다.")
        return

    async with _CRYPTO_BLOG_LOCK:
        original = drafts[0].read_text(encoding="utf-8")
        send_message(token, chat_id, f"✏️ 암호화폐 블로그 수정 중...\n📋 {instruction[:80]}")

        try:
            revised = await _revise_with_claude(original, instruction)
        except Exception as e:
            send_message(token, chat_id, f"❌ 수정 실패: {e}")
            return

        if not revised:
            send_message(token, chat_id, "❌ Claude가 수정 결과를 반환하지 않았습니다.")
            return

        ts = datetime.now(KST).strftime("%Y-%m-%d_%H%M")
        (CRYPTO_BLOG_DIR / f"{ts}_revised.txt").write_text(revised, encoding="utf-8")

        send_message(token, chat_id, "🎨 카드 이미지 재생성 중...")
        try:
            from kospi_card import generate_cards
            png_paths = await generate_cards(revised, _date_str(), CRYPTO_BLOG_DIR, market="crypto")
            _send_cards(token, chat_id, png_paths, "🪙 암호화폐 마감 브리핑")
        except Exception as e:
            send_message(token, chat_id, f"⚠️ 카드 재생성 실패: {e}")

        MAX = 3800
        for i in range(0, len(revised), MAX):
            send_message(token, chat_id, revised[i:i + MAX])


async def handle_crypto_blog_cards(token: str, chat_id: int) -> None:
    """최신 암호화폐 블로그 초안으로 카드 이미지만 재생성."""
    CRYPTO_BLOG_DIR.mkdir(exist_ok=True)
    drafts = sorted(CRYPTO_BLOG_DIR.glob("**/*.txt"), reverse=True)
    if not drafts:
        send_message(token, chat_id, "❌ 암호화폐 블로그 초안이 없습니다. 먼저 /암호화폐 로 생성해주세요.")
        return

    text = drafts[0].read_text(encoding="utf-8")
    send_message(token, chat_id, f"🎨 암호화폐 카드 재생성 중...\n📋 기준: `{drafts[0].stem}`")

    try:
        from kospi_card import generate_cards
        png_paths = await generate_cards(text, _date_str(), CRYPTO_BLOG_DIR, market="crypto")
    except Exception as e:
        send_message(token, chat_id, f"❌ 카드 생성 실패: {e}")
        return

    if not png_paths:
        send_message(token, chat_id, "❌ 카드를 생성하지 못했습니다.")
        return

    _send_cards(token, chat_id, png_paths, "🪙 암호화폐 마감 브리핑")
    send_message(token, chat_id, "✅ 카드 전송 완료")


_WEEKLY_BLOG_LOCK = asyncio.Lock()


async def handle_weekly_blog(token: str, chat_id: int) -> None:
    """주간 시장 요약 블로그 초안 생성 → 전송."""
    if _WEEKLY_BLOG_LOCK.locked():
        send_message(token, chat_id, "⏳ 이미 주간 브리핑 생성 중입니다. 잠시 후 다시 시도해주세요.")
        return

    async with _WEEKLY_BLOG_LOCK:
        send_message(token, chat_id, "📆 주간 시장 요약 생성 중... (3~5분 소요)")

        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        [str(VENV_PYTHON), "-u", str(WEEKLY_BRIEFING_SCRIPT), "--no-send"],
                        capture_output=True,
                        text=True,
                        cwd=str(Path(__file__).parent),
                    ),
                ),
                timeout=360.0,
            )
        except asyncio.TimeoutError:
            send_message(token, chat_id, "⏰ 생성 시간 초과 (6분). 잠시 후 다시 시도해주세요.")
            return
        except Exception as e:
            send_message(token, chat_id, f"❌ 실행 오류: {e}")
            return

        if result.returncode != 0:
            err = (result.stderr or "").strip()
            send_message(token, chat_id, f"❌ 생성 실패\n{err[:300]}")
            return

        WEEKLY_BLOG_DIR.mkdir(exist_ok=True)
        drafts = sorted(WEEKLY_BLOG_DIR.glob("**/*.txt"), reverse=True)
        if not drafts:
            send_message(token, chat_id, "❌ 초안 파일을 찾을 수 없습니다.")
            return

        text = drafts[0].read_text(encoding="utf-8")
        if not text.strip():
            send_message(token, chat_id, "❌ 빈 초안이 반환됐습니다.")
            return

        MAX = 3800
        for i in range(0, len(text), MAX):
            send_message(token, chat_id, text[i:i + MAX])
        send_message(token, chat_id, f"✅ 주간 요약 전송 완료\n📁 {drafts[0].name}")


_REPORT_SOURCES = (
    "━━━━━━━━━━━━━━━━━━\n"
    "🗂 *데이터 출처*\n\n"
    "📈 *주가·RSI·차트*\n"
    "• 한국: FinanceDataReader (KRX 공식) + yfinance\n"
    "• 미국: yfinance (Yahoo Finance, 최대 15분 지연)\n\n"
    "📋 *재무지표 (PER·PBR·ROE)*\n"
    "• 한국: yfinance + 네이버 WISEfn 보완\n"
    "• 미국: yfinance\n\n"
    "📰 *뉴스*\n"
    "• 한국: 네이버 금융 (finance.naver.com)\n"
    "• 미국: Yahoo Finance (finance.yahoo.com)\n\n"
    "🤖 *분석·요약*\n"
    "• Claude Sonnet (Anthropic) — 실제 수치 기반\n"
    "  추측·예측 없음, 조회 데이터만 인용"
)


def handle_resend_report(token: str, chat_id: int) -> None:
    """최신 저장 리포트를 텔레그램으로 재전송."""
    files = sorted(REPORT_DIR.glob("**/*.txt"), reverse=True) if REPORT_DIR.exists() else []
    if not files:
        send_message(token, chat_id, "❌ 저장된 리포트가 없습니다.")
        return

    latest = files[0]
    date_label = latest.stem.replace("_", " ")
    text = latest.read_text().strip()

    if not text or not text.startswith("📊"):
        send_message(token, chat_id, f"⚠️ 리포트 형식이 올바르지 않습니다: {latest.name}")
        return

    send_message(token, chat_id, f"📁 *{date_label}* 리포트를 재전송합니다.")

    from daily_report import send_telegram
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]
    for cid in chat_ids:
        send_telegram(text, token, cid)

    # 데이터 출처 안내
    send_message(token, chat_id, _REPORT_SOURCES)


def _fmt_price(price, currency: str) -> str:
    if price is None:
        return "N/A"
    if currency == "USD":
        return f"${price:,.2f}"
    return f"{price:,.0f}원"


def _get_with_retry(url: str, params: dict, timeout: int, retries: int = 2) -> requests.Response:
    """타임아웃 시 재시도 포함 GET 요청."""
    last_exc = None
    for attempt in range(retries):
        try:
            return requests.get(url, params=params, timeout=timeout)
        except requests.exceptions.Timeout as e:
            last_exc = e
            if attempt < retries - 1:
                time.sleep(1)
    raise last_exc


_ANALYSIS_LOCK = asyncio.Lock()


async def handle_analysis(token: str, chat_id: int, query: str) -> None:
    """개별 종목 심층 분석 (기술적 차트 + 기술·기본·뉴스·전망)."""
    if _ANALYSIS_LOCK.locked():
        send_message(token, chat_id, "⏳ 다른 분석이 진행 중입니다. 잠시 후 다시 시도해주세요.")
        return

    async with _ANALYSIS_LOCK:
        send_message(token, chat_id, f"🔍 *{query}* 심층 분석 생성 중... (차트+분석, 1~3분 소요)")
        try:
            import stock_analysis
            rc = await stock_analysis.run(query, send=True, token=token, chat_id=str(chat_id))
            if rc != 0:
                send_message(token, chat_id, f"⚠️ '{query}' 분석에 실패했습니다.")
        except Exception as e:
            print(f"⚠️ 분석 오류: {e}", file=sys.stderr, flush=True)
            send_message(token, chat_id, f"⚠️ 분석 중 오류: {e}")


def handle_stock_lookup(query: str) -> str:
    """종목 검색 → RSI·재무·뉴스 블록 반환."""
    try:
        # 1. 종목 검색
        r = _get_with_retry(f"{BASE_URL}/stock/search", params={"query": query, "limit": 1}, timeout=15)
        results = r.json().get("results", [])
        if not results:
            return f"❌ *{query}* 검색 결과가 없습니다."

        hit = results[0]
        symbol = hit["symbol"]
        market = hit["market"]
        name = hit.get("name", symbol)

        # 2. 상세 정보 (RSI + 재무)
        r2 = _get_with_retry(
            f"{BASE_URL}/stock/detail/{symbol}",
            params={"market": market, "period": "3mo", "interval": "1d"},
            timeout=30,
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
                title = n.get("title", "")[:45]
                link = n.get("link", "")
                if link:
                    lines.append(f"• [{title}]({link})")
                else:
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
    elif cmd in ("/블로그", "/blog"):
        await handle_blog(token, chat_id)
    elif cmd == "/블로그수정":
        if not args_text:
            send_message(token, chat_id, "사용법: `/블로그수정 HD현대 내용 더 자세히 써줘`")
        else:
            await handle_blog_revise(token, chat_id, args_text)
    elif cmd in ("/카드재생성", "/카드"):
        await handle_blog_cards(token, chat_id)
    elif cmd in ("/미국블로그", "/usblog", "/us블로그"):
        await handle_us_blog(token, chat_id)
    elif cmd in ("/미국블로그수정", "/us블로그수정"):
        if not args_text:
            send_message(token, chat_id, "사용법: `/미국블로그수정 NVDA 내용 더 자세히 써줘`")
        else:
            await handle_us_blog_revise(token, chat_id, args_text)
    elif cmd in ("/미국카드재생성", "/미국카드"):
        await handle_us_blog_cards(token, chat_id)
    elif cmd in ("/암호화폐", "/crypto블로그", "/cryptoblog"):
        await handle_crypto_blog(token, chat_id)
    elif cmd in ("/암호화폐수정", "/crypto블로그수정"):
        if not args_text:
            send_message(token, chat_id, "사용법: `/암호화폐수정 BTC 분석 더 자세히 써줘`")
        else:
            await handle_crypto_blog_revise(token, chat_id, args_text)
    elif cmd in ("/암호화폐카드", "/암호화폐카드재생성"):
        await handle_crypto_blog_cards(token, chat_id)
    elif cmd in ("/주간브리핑", "/weekly", "/주간"):
        await handle_weekly_blog(token, chat_id)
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
    elif cmd in ("/분석", "/analyze", "/analysis"):
        if not args_text:
            send_message(token, chat_id, "사용법: `/분석 삼성전자` `/분석 AAPL` `/분석 BTC`")
        else:
            await handle_analysis(token, chat_id, args_text)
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
    parser.add_argument("--token-env", default="TELEGRAM_BOT_TOKEN",
                        help="사용할 봇 토큰 환경변수명 (기본 TELEGRAM_BOT_TOKEN, 브리핑봇=BRIEFING_BOT_TOKEN)")
    args = parser.parse_args()

    if args.once:
        asyncio.run(main_once())
        return

    token = os.environ.get(args.token_env)
    if not token:
        print(f"❌ {args.token_env} 미설정", file=sys.stderr)
        sys.exit(1)

    print(f"🔑 토큰 소스: {args.token_env}")
    asyncio.run(poll(token))


if __name__ == "__main__":
    main()
