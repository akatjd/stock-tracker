"""
국내 증시 인트라데이 이슈 정리 푸시 (텔레그램).

  · 오전(12:30): 오전장 이슈 정리
  · 오후(16:00): 오후장 마감 이슈 정리

데이터: 지수(KOSPI/KOSDAQ) + 시총 100위 ±3% 급등락 + 텔레그램 채널 메시지
요약: Claude (도구 없이 제공 데이터만) → 간결한 텔레그램 메시지
대상 봇: BRIEFING_BOT_TOKEN (없으면 TELEGRAM_BOT_TOKEN)

실행:
  .venv/bin/python kr_intraday.py --session morning
  .venv/bin/python kr_intraday.py --session afternoon --no-send
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

import requests
import pytz

from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, TextBlock
from claude_agent import (start_watchdog, UsageLimitError, GenerationError,
                          check_generation_text, usage_limit_active,
                          report_usage_limit, generation_lock)
from morning_briefing import collect_all_messages, dedup_messages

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


def _bot_creds() -> tuple[str | None, str | None]:
    # 오전/오후 인트라데이 정리는 기존 봇(급등락 알림과 동일)으로 발송
    return os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")


def _notify_owner(msg: str) -> None:
    """오류·상태 알림은 구독자용 공개 봇이 아닌 개인 브리핑 봇으로만 전송."""
    token = os.environ.get("BRIEFING_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID")
    if not token or not chat_id:
        return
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
            print(f"  ⚠️ 오너 알림 전송 실패: {e}", file=sys.stderr)


def _load_channels() -> list[str]:
    raw = os.environ.get("KOSPI_CHANNELS") or os.environ.get("MONITOR_CHANNELS", "")
    return [c.strip() for c in raw.split(",") if c.strip()]


def fetch_index(symbol: str, market: str) -> dict | None:
    try:
        r = requests.get(f"{BASE_URL}/stock/detail/{symbol}",
                         params={"market": market, "period": "1mo", "interval": "1d"}, timeout=20)
        d = r.json()
        return None if "error" in d else d
    except Exception:
        return None


def fetch_movers() -> tuple[str | None, list[dict]]:
    try:
        r = requests.get(f"{BASE_URL}/stocks/top-kr-change",
                         params={"limit": 100, "change_threshold": 3.0}, timeout=60)
        d = r.json()
        return d.get("as_of"), sorted(d.get("stocks", []), key=lambda s: s["change_pct"], reverse=True)
    except Exception:
        return None, []


def _send(text: str, token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok = True
    for cid in chat_id.split(","):
        cid = cid.strip()
        if not cid:
            continue
        for i in range(0, len(text), 3800):
            r = requests.post(url, data={"chat_id": cid, "text": text[i:i + 3800],
                                         "disable_web_page_preview": "true"})
            if not r.ok:
                print(f"❌ 전송 실패 ({cid}): {r.text}", file=sys.stderr)
                ok = False
    return ok


def _build_prompt(session_label: str, idx_line: str, movers: list[dict], channel_ctx: str) -> str:
    movers_txt = "\n".join(
        f"- {s['name']} {s['change_pct']:+.1f}% ({s['price']:,.0f}원)" for s in movers[:25]
    ) or "- 해당 없음"
    return f"""오늘 {session_label} 국내 증시 이슈를 간결하게 정리해줘. 아래 제공 데이터만 사용하고 추측 금지.

[지수]
{idx_line}

[시총 100위 중 전일 종가 대비 ±3% 급등락 종목]
{movers_txt}

[텔레그램 채널 메시지 — 오늘 많이 언급된 이슈 파악용]
(각 메시지 앞 [MM-DD HH:MM]은 작성 시각(KST). 전날 내용이 섞여 있으니 오늘 장중 메시지 위주로 채택)
{channel_ctx[:8000]}

[작성 규칙]
- 텔레그램 메시지용, 700~1200자
- 마크다운 헤더(#)·볼드(**) 금지, 이모지로 섹션 구분
- 추측 금지, 제공 데이터 기반으로만
- 아래 구조로 출력 (지수 줄은 넣지 마 — 헤더에서 따로 표시함)

🔥 핵심 이슈
채널에서 많이 다룬 이슈·테마 3~5개. 각 항목: 한 줄 요약 + → 한 줄 해석(왜 중요한지)

📊 특징주
급등락 종목 중 대표 3~5개를 골라 한 줄 이유 (예: 'OO +12% — 수주 공시 기대')

💬 한줄 코멘트
{session_label} 분위기 한 줄 (단정 종결어, 슬랭·댓글유도 금지)"""


async def generate(session_label: str, idx_line: str, movers: list[dict], channel_ctx: str) -> str:
    options = ClaudeAgentOptions(model="sonnet", permission_mode="bypassPermissions", max_turns=3)
    prompt = _build_prompt(session_label, idx_line, movers, channel_ctx)
    chunks = []
    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for msg in client.receive_response():
            if isinstance(msg, AssistantMessage):
                for b in msg.content:
                    if isinstance(b, TextBlock):
                        chunks.append(b.text)
    text = "".join(chunks).strip()
    check_generation_text(text)
    for marker in ["🔥", "📊", "💬"]:
        i = text.find(marker)
        if i >= 0:
            return text[i:]
    # 필수 섹션 마커가 하나도 없으면 형식 붕괴 — 발송 금지
    raise RuntimeError(f"형식 붕괴 응답: {text[:120]!r}")


async def run(session: str, send: bool = True) -> int:
    now = datetime.now(KST)
    today = now.strftime("%Y-%m-%d")
    from market_calendar import kr_holiday_name
    holiday = kr_holiday_name()
    if holiday:
        print(f"휴장일({holiday}) — 건너뜀", flush=True)
        return 0

    label, emoji = ("오전장", "🌅") if session == "morning" else ("오후장 마감", "🌆")
    print(f"{emoji} {label} 이슈 정리 시작 ({now.strftime('%H:%M')})", flush=True)
    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        return 0
    # SDK 취소 흡수로 asyncio 타임아웃이 무력화돼도 프로세스는 반드시 종료되게
    start_watchdog(
        1200, f"{label} 이슈 정리 파이프라인 20분 초과",
        notify=lambda: _notify_owner(f"⚠️ {label} 이슈 정리가 20분을 초과해 중단됐습니다. 이번 회차 발송은 건너뜁니다."),
    )

    as_of, movers = fetch_movers()
    if as_of and as_of != today:
        print(f"시세 기준일 {as_of} ≠ 오늘 {today} (휴장) — 건너뜀", flush=True)
        return 0

    # 지수
    idx_parts = []
    for sym, mkt, name in (("^KS11", "KOSPI", "KOSPI"), ("^KQ11", "KOSDAQ", "KOSDAQ")):
        d = fetch_index(sym, mkt)
        if d and d.get("change_percent") is not None:
            c = d["change_percent"]
            v = d.get("current_price")
            vs = f"{v:,.2f} " if v else ""
            idx_parts.append(f"{name} {vs}{'▲' if c >= 0 else '▼'}{abs(c):.2f}%")
    idx_line = "  ·  ".join(idx_parts) if idx_parts else "지수 조회 실패"

    print("📡 채널 메시지 수집 중...", flush=True)
    channel_ctx = ""
    channels = _load_channels()
    if channels:
        try:
            msgs = await asyncio.wait_for(collect_all_messages(channels), timeout=90)
            uniq = dedup_messages(msgs)
            channel_ctx = "\n---\n".join(uniq[:100])
            print(f"  📥 {len(msgs)}개 수집 → 중복 제거 후 {len(uniq)}개", flush=True)
        except Exception as e:
            print(f"  ⚠️ 채널 수집 실패: {e}", flush=True)

    print("🤖 이슈 정리 생성 중...", flush=True)
    body = ""
    with generation_lock():
        for attempt in (1, 2):
            try:
                body = await asyncio.wait_for(generate(label, idx_line, movers, channel_ctx), timeout=300)
                break
            except UsageLimitError as e:
                print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr, flush=True)
                report_usage_limit(f"{label} 이슈 정리")
                return 1
            except asyncio.TimeoutError:
                print(f"❌ 생성 시간 초과(5분) — {attempt}회차", file=sys.stderr, flush=True)
            except Exception as e:
                print(f"❌ 생성 실패 — {attempt}회차: {e}", file=sys.stderr, flush=True)
            if attempt == 1:
                await asyncio.sleep(30)
    if not body.strip():
        print("❌ 재시도 후에도 실패 — 발송하지 않음", file=sys.stderr, flush=True)
        _notify_owner(f"⚠️ {label} 이슈 정리 생성이 재시도 후에도 실패해 이번 회차 발송을 건너뜁니다.")
        return 1

    header = (
        f"{emoji} {label} 국내증시 이슈 정리 ({now.strftime('%m/%d %H:%M')})\n"
        f"📈 {idx_line}\n"
        f"━━━━━━━━━━━━━━"
    )
    msg = f"{header}\n{body}"

    if not send:
        print("\n--- 미리보기 ---\n" + msg)
        return 0

    token, chat_id = _bot_creds()
    if not token or not chat_id:
        print("⚠️ 텔레그램 환경변수 없음", flush=True)
        print(msg)
        return 0
    print("📤 전송 중...", flush=True)
    _send(msg, token, chat_id)
    print("✅ 전송 완료", flush=True)
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", choices=["morning", "afternoon"], required=True)
    p.add_argument("--no-send", action="store_true")
    args = p.parse_args()
    sys.exit(asyncio.run(run(args.session, send=not args.no_send)))


if __name__ == "__main__":
    main()
