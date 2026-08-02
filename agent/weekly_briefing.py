"""
주간 시장 요약 브리핑 — 블로그 초안 생성.

매주 월요일 09:30 KST 자동 실행 (launchd)
  · 지난 한 주(월~금) KR/US/Crypto 주요 흐름 정리
  · 지난주 blog_drafts / blog_drafts_us / blog_drafts_crypto 에서 컨텍스트 수집
  · Claude 주간 블로그 초안 → blog_drafts_weekly/ 저장 + 텔레그램 전송

실행:
  .venv/bin/python weekly_briefing.py            # 생성 + 전송
  .venv/bin/python weekly_briefing.py --no-send  # 파일만 저장
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests
import pytz

from claude_agent_sdk import ClaudeSDKClient, AssistantMessage, TextBlock
from claude_agent import (build_options, start_watchdog, usage_limit_active, check_generation_text,
                          UsageLimitError, report_usage_limit)

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

KST = pytz.timezone("Asia/Seoul")
BLOG_DIR     = Path(__file__).parent / "blog_drafts_weekly"
KR_DIR       = Path(__file__).parent / "blog_drafts"
US_DIR       = Path(__file__).parent / "blog_drafts_us"
CRYPTO_DIR   = Path(__file__).parent / "blog_drafts_crypto"
BLOG_DIR.mkdir(exist_ok=True)


def _last_week_range() -> tuple[datetime, datetime]:
    """지난주 월요일~금요일 범위 반환."""
    today = datetime.now(KST)
    last_monday = today - timedelta(days=today.weekday() + 7)
    last_friday = last_monday + timedelta(days=4)
    return last_monday, last_friday


def _collect_drafts(directory: Path, since: datetime, until: datetime) -> str:
    """지정 기간 내 txt/md 초안 파일들을 합쳐 반환."""
    texts = []
    for p in sorted(directory.glob("**/*.txt")) + sorted(directory.glob("**/*.md")):
        try:
            date_part = p.stem[:10]  # "2026-06-22"
            file_date = datetime.strptime(date_part, "%Y-%m-%d").replace(tzinfo=KST)
        except ValueError:
            continue
        if since.date() <= file_date.date() <= until.date():
            content = p.read_text(encoding="utf-8").strip()
            if content:
                texts.append(f"[{date_part}]\n{content[:2000]}")
    return "\n\n---\n\n".join(texts)


def _load_prev_outlook() -> str:
    """직전 주간 브리핑에서 '다음 주 주목 포인트' 섹션 본문 추출. 없으면 ""."""
    today = datetime.now(KST).strftime("%Y-%m-%d")
    files = [p for p in sorted(BLOG_DIR.glob("**/*.txt")) if p.stem[:10] < today]
    if not files:
        return ""
    try:
        text = files[-1].read_text(encoding="utf-8")
    except Exception:
        return ""
    marker = "💬 다음 주 주목 포인트"
    idx = text.find(marker)
    if idx == -1:
        return ""
    seg = text[idx + len(marker):]
    end = seg.find("━━")
    if end != -1:
        seg = seg[:end]
    return seg.strip()[:1500]


def _build_prompt(week_str: str, kr_ctx: str, us_ctx: str, crypto_ctx: str, prev_outlook: str = "") -> str:
    now_kst = datetime.now(KST)
    short_date = now_kst.strftime("%y.%m.%d.")
    fixed_title = f"[잡다한정보들] 주간 시장 이슈 정리 {short_date}"

    sections = []
    if kr_ctx:
        sections.append(f"[국내 증시 — 지난주 일별 요약]\n{kr_ctx[:3000]}")
    if us_ctx:
        sections.append(f"[미국 증시 — 지난주 일별 요약]\n{us_ctx[:3000]}")
    if crypto_ctx:
        sections.append(f"[암호화폐 — 지난주 일별 요약]\n{crypto_ctx[:3000]}")

    context_block = "\n\n━━━━━━━━━━━━━━━━━━\n".join(sections) if sections else ""
    has_context = bool(context_block)

    data_instruction = (
        "아래 지난주 일별 요약을 참고해 실제 흐름을 기반으로 작성할 것."
        if has_context else
        "도구를 호출해 지수 데이터를 확인하고 작성할 것."
    )

    prev_block = (
        f"\n[지난주 브리핑에서 제시했던 '다음 주 주목 포인트']\n{prev_outlook}\n"
    ) if prev_outlook else ""
    review_section = ("""🔍 지난주 전망 복기
지난주 브리핑의 주목 포인트가 실제로 어떻게 됐는지 항목별 평가
✅ 맞음 / ❌ 빗나감 / ➖ 확인 불가·아직 진행 중
각 항목 한 줄: 전망 요약 → 실제 결과 (일별 요약에 근거한 사실만, 추측 금지)

━━━━━━━━━━━━━━━━━━

""") if prev_outlook else ""

    return f"""지난 한 주({week_str}) 시장 주간 요약 블로그 초안을 작성해줘.

{data_instruction}
{prev_block}
{'━━━━━━━━━━━━━━━━━━' if has_context else ''}
{context_block}
{'━━━━━━━━━━━━━━━━━━' if has_context else ''}

[형식 규칙 — 네이버 블로그 복붙용]
- 한국어, 친근하고 읽기 편한 말투
- 실제 수치·사건만 사용 (추측 금지)
- 분량 1200~1800자
- 마크다운 헤더(#) 사용 금지, 이모지 적극 활용
- ** 볼드 마크다운 절대 사용 금지
- 도구 사용 내역·메타 정보 출력 금지 (본문만 출력)

[정확히 이 구조로 출력]

📅 {fixed_title}

━━━━━━━━━━━━━━━━━━

📊 이번 주 지수 요약
KOSPI  시작 X,XXX → 마감 X,XXX (주간 +X.XX%)
NASDAQ 시작 X,XXX → 마감 X,XXX (주간 +X.XX%)
BTC    시작 $XX,XXX → 마감 $XX,XXX (주간 +X.XX%)
한 줄 시장 전반 분위기

━━━━━━━━━━━━━━━━━━

🔥 이번 주 핵심 이슈
지난주를 관통한 주요 테마·이슈·사건 불릿 정리
• 이슈 1
• 이슈 2
(5~7개)

━━━━━━━━━━━━━━━━━━

🇰🇷 국내 증시 주간 흐름
이번 주 KOSPI·KOSDAQ 흐름 + 주목 섹터·종목 2~3개 (수치 포함)

━━━━━━━━━━━━━━━━━━

🇺🇸 미국 증시 주간 흐름
이번 주 나스닥·S&P500 흐름 + 주목 섹터·종목 2~3개 (수치 포함)

━━━━━━━━━━━━━━━━━━

🪙 암호화폐 주간 흐름
이번 주 BTC·ETH + 주목 알트코인 흐름 (수치 포함)

━━━━━━━━━━━━━━━━━━

{review_section}💬 다음 주 주목 포인트
다음 주 시장에서 체크해야 할 이벤트·변수 3~4개

━━━━━━━━━━━━━━━━━━

🏷️ 태그
이번 주 키워드 기반 태그 30개 (공백 구분, 한 줄)

━━━━━━━━━━━━━━━━━━

⚠️ 본 글은 단순 시장 정보 정리 목적이며, 특정 종목·코인에 대한 투자 추천이나 매수·매도 권유가 아닙니다. 투자 판단과 책임은 본인에게 있습니다."""


async def generate_blog(week_str: str, kr_ctx: str, us_ctx: str, crypto_ctx: str, prev_outlook: str = "") -> tuple[str, int]:
    prompt = _build_prompt(week_str, kr_ctx, us_ctx, crypto_ctx, prev_outlook)
    options = build_options(model="sonnet")
    chunks, tool_count = [], 0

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
                    tool_count += 1
                    print(f"  🔧 {getattr(block, 'name', '?')}", flush=True)

    text = "".join(chunks).strip()
    check_generation_text(text)
    for marker in ["📅", "━"]:
        idx = text.find(marker)
        if idx > 0:
            text = text[idx:]
            break
    return text, tool_count


def _send_chunks(text: str, token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    MAX = 3800
    for i in range(0, len(text), MAX):
        r = requests.post(url, data={
            "chat_id": chat_id,
            "text": text[i:i + MAX],
            "disable_web_page_preview": "true",
        })
        if not r.ok:
            print(f"❌ 전송 실패 ({chat_id}): {r.text}", file=sys.stderr)
            return False
    return True


def send_telegram(text: str, token: str, chat_id: str) -> bool:
    return all(_send_chunks(text, token, cid) for cid in chat_id.split(",") if cid.strip())


def notify_failure(reason: str) -> None:
    # 실패 알림은 구독자들이 보는 공개 봇이 아닌 개인 브리핑 봇으로
    token = os.environ.get("BRIEFING_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    msg = (
        f"❌ 주간 브리핑 생성 실패\n\n"
        f"사유: {reason[:200]}\n\n"
        f"👉 /주간브리핑 명령어로 재시도할 수 있습니다."
    )
    for cid in chat_id.split(","):
        if not cid.strip():
            continue
        try:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": cid.strip(), "text": msg},
                timeout=10,
            )
        except Exception as e:
            # 실패 알림이 실패해도(네트워크 등) 크래시하지 않는다
            import sys
            print(f"  ⚠️ 실패 알림 전송 실패 ({cid.strip()}): {e}", file=sys.stderr)


def save_draft(text: str) -> Path:
    now = datetime.now(KST)
    path = BLOG_DIR / f"{now.strftime('%Y-%m-%d_%H%M')}.txt"
    path.write_text(text, encoding="utf-8")
    return path


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-send", action="store_true")
    args = parser.parse_args()

    now_kst = datetime.now(KST)
    monday, friday = _last_week_range()
    week_str = f"{monday.strftime('%Y.%m.%d')} ~ {friday.strftime('%m.%d')}"

    print(f"📆 주간 브리핑 시작 ({now_kst.strftime('%Y-%m-%d %H:%M')})", flush=True)
    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        sys.exit(0)
    # asyncio 타임아웃이 SDK 취소 흡수로 무력화될 수 있어 프로세스 데드라인 별도 설치
    start_watchdog(1800, "주간 브리핑 파이프라인 30분 초과", notify=lambda: notify_failure("주간 브리핑 전체가 30분을 초과해 강제 종료되었습니다 (워치독)"))

    print(f"   대상 기간: {week_str}", flush=True)

    print("📂 지난주 초안 수집 중...", flush=True)
    kr_ctx     = _collect_drafts(KR_DIR, monday, friday)
    us_ctx     = _collect_drafts(US_DIR, monday, friday)
    crypto_ctx = _collect_drafts(CRYPTO_DIR, monday, friday)
    total = sum(1 for c in [kr_ctx, us_ctx, crypto_ctx] if c)
    print(f"  → {total}개 카테고리 초안 수집됨", flush=True)

    prev_outlook = _load_prev_outlook()
    print(f"🔍 지난주 전망 복기: {'있음' if prev_outlook else '이전 브리핑 없음 — 생략'}", flush=True)

    print("🤖 주간 블로그 초안 생성 중...", flush=True)
    try:
        blog_text, tool_count = await asyncio.wait_for(
            generate_blog(week_str, kr_ctx, us_ctx, crypto_ctx, prev_outlook), timeout=540
        )
    except asyncio.TimeoutError:
        print("❌ 생성 시간 초과(9분) — 중단", file=sys.stderr, flush=True)
        if not args.no_send:
            notify_failure("주간 브리핑 생성이 9분을 초과해 중단되었습니다 (생성 단계 hang).")
        sys.exit(1)
    except UsageLimitError as e:
        # 마커를 남겨야 같은 날 이후 스케줄 작업들이 헛되이 재시도하지 않는다
        print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr, flush=True)
        report_usage_limit("주간 브리핑")
        sys.exit(1)
    except Exception as e:
        err = str(e)
        print(f"❌ 생성 실패: {err}", file=sys.stderr, flush=True)
        if not args.no_send:
            notify_failure(err)
        sys.exit(1)

    if not blog_text.strip():
        print("❌ 빈 초안 반환됨", file=sys.stderr, flush=True)
        if not args.no_send:
            notify_failure("Claude가 빈 응답을 반환했습니다.")
        sys.exit(1)

    print(f"✅ 초안 생성 완료 (도구 {tool_count}회 호출)", flush=True)

    path = save_draft(blog_text)
    print(f"📁 저장: {path}", flush=True)

    if args.no_send:
        print("\n--- 주간 블로그 초안 ---")
        print(blog_text)
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("⚠️  TELEGRAM 환경변수 없음 — 전송 건너뜀", flush=True)
        print(blog_text)
        return

    print("📤 텔레그램 전송 중...", flush=True)
    if send_telegram(blog_text, token, chat_id):
        print("✅ 전송 완료", flush=True)
    else:
        notify_failure("텔레그램 전송에 실패했습니다.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
