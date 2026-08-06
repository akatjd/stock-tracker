"""
미국 주식 시장 마감 브리핑 — 블로그 초안 생성.

매일 07:00 KST 자동 실행 (launchd) — 미국 장 마감(05:00 KST) 후 2시간 후
  · S&P500 / NASDAQ / Dow 마감 지수
  · 텔레그램 미국 증시 채널 뉴스 수집
  · Claude 블로그 초안 → blog_drafts_us/ 저장 + 텔레그램 전송

실행:
  .venv/bin/python us_briefing.py            # 생성 + 전송
  .venv/bin/python us_briefing.py --no-send  # 파일만 저장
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
from claude_agent import (build_options, start_watchdog, recent_openings,
                          UsageLimitError, GenerationError, is_usage_limit_text,
                          check_generation_text, is_bad_generation_text, usage_limit_active,
                          report_usage_limit, report_generation_error, generation_lock)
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
BLOG_DIR = Path(__file__).parent / "blog_drafts_us"
BLOG_DIR.mkdir(exist_ok=True)


def _load_us_channels() -> list[str]:
    """US_CHANNELS 우선, 없으면 MONITOR_CHANNELS 폴백."""
    raw = os.environ.get("US_CHANNELS") or os.environ.get("MONITOR_CHANNELS", "")
    return [c.strip() for c in raw.split(",") if c.strip()]


async def get_channel_context(weekend: bool = False) -> tuple[str, list[str]]:
    """텔레그램 채널 메시지 수집 → (메시지 텍스트, 채널 목록). weekend=True면 48시간치."""
    channels = _load_us_channels()
    if not channels:
        return "", []

    using_fallback = not os.environ.get("US_CHANNELS")
    if using_fallback:
        print("  ⚠️ US_CHANNELS 미설정 → MONITOR_CHANNELS 사용 (미국 전용 채널 설정 권장)", flush=True)

    try:
        msgs = await asyncio.wait_for(
            collect_all_messages(channels, per_channel=40 if weekend else 25,
                                 hours=48 if weekend else 24),
            timeout=120,
        )
        if msgs:
            uniq = dedup_messages(msgs)
            print(f"  📥 채널 메시지 {len(msgs)}개 수집 → 중복 제거 후 {len(uniq)}개 ({', '.join(channels)})", flush=True)
            return "\n---\n".join(uniq[:120]), channels
    except Exception as e:
        print(f"  ⚠️ 채널 수집 실패 (주식 데이터만 진행): {e}", file=sys.stderr, flush=True)
    return "", []


def _build_prompt(date_str: str, channel_ctx: str, channels: list[str], weekend: bool = False) -> str:
    ch_names = ", ".join(channels) if channels else "없음"
    short_date = date_str[:10][2:].replace("-", ".") + "."
    fixed_title = (f"[잡다한정보들] 주말 미국 증시 이슈 정리 {short_date}"
                   if weekend else f"[잡다한정보들] 미국 증시 이슈 정리 {short_date}")

    if channel_ctx:
        ch_block = (
            f"\n\n━━━━━━━━━━━━━━━━━━\n"
            f"[📡 오늘 채널 메시지 — {ch_names}]\n"
            f"아래는 미국 증시 관련 채널 원문 메시지다.\n"
            f"어떤 종목·섹터·이슈가 가장 많이 언급됐는지 파악하고,\n"
            f"URL이 포함된 내용은 출처 링크를 그대로 가져올 것.\n"
            f"특정 종목·섹터가 급등락했다면 채널 메시지 전체를 교차 참조해\n"
            f"원인이 된 뉴스·발언·수급 이벤트를 반드시 찾아 연결할 것.\n"
            f"각 메시지 앞 [MM-DD HH:MM]은 작성 시각(한국시간)이다. 24시간치 수집이라\n"
            f"전날 세션 회고가 섞여 있으니, 마감 지수·등락 관련 주장은 시각을 확인해\n"
            f"오늘 마감 세션 내용만 채택할 것.\n"
            f"채널의 시장 통계·등락 주장('전 종목 하락', '사상 처음' 등)은 반드시\n"
            f"도구로 조회한 수치와 대조하고, 모순되면 채널 주장을 버리고 도구 수치를 따를 것.\n\n"
            f"{channel_ctx[:12000]}"
        )
        step4 = (
            "4. 채널 메시지 분석:\n"
            "   - 가장 많이 언급된 종목·섹터·이슈 추출\n"
            "   - 특징주 파악 → get_stock_rsi + get_news 로 데이터 확인\n"
            "   (채널이 1차 소스, Yahoo 뉴스는 2차 소스)"
        )
    else:
        ch_block = ""
        step4 = "4. 조회한 데이터를 바탕으로 초안 작성"

    if weekend:
        intro = (
            f"지난 주말(토·일) 사이 나온 미국 증시 관련 이슈를 정리하는 블로그 초안을 작성해줘.\n"
            f"오늘({date_str})은 월요일 아침이고 미국 장은 주말 내내 휴장이었다.\n"
            f"지수·종목 가격은 금요일 마감 기준임을 본문에 자연스럽게 명시할 것."
        )
        steps = f"""[작업 순서]
1. get_us_market_index → 금요일 마감 S&P500·NASDAQ·Dow 지수 확인 (참고용)
2. 채널 메시지(최근 48시간)에서 주말 사이 나온 뉴스·발언·이벤트 추출
3. 주말에 언급된 종목 4~5개: get_stock_rsi(금요일 종가) + get_news
{step4}
5. 오늘 밤 미국 개장 전 체크포인트 정리 (실적 발표·경제지표 일정 포함)"""
    else:
        intro = f"오늘({date_str}) 미국 주식 시장 마감 일지 블로그 초안을 작성해줘."
        steps = f"""[작업 순서]
1. get_us_market_index → S&P500·NASDAQ·Dow Jones 마감 지수·등락률 확인
2. 채널 메시지에서 오늘의 주요 이슈·특징주·섹터 파악
3. 특징주로 언급된 종목 + 오늘 눈에 띄는 종목 5~6개:
   - get_stock_rsi → 현재가·등락률 (market=NASDAQ 또는 NYSE)
   - get_news → Yahoo Finance 뉴스 (URL 포함)
{step4}"""

    return f"""{intro}

{steps}

[형식 규칙 — 네이버 블로그 복붙용]
- 한국어, 30대 후반 남성 개인 투자자가 쓴 것처럼 — 친근하고 솔직한 말투
- 실제 조회 수치만 사용 (추측 금지)
- 출처 링크는 URL 전문 (https://...) 반드시 표기
- 분량 1200~1800자 (네이버 SEO 최적화)
- 마크다운 헤더(#) 사용 금지, 이모지 적극 활용
- ** 볼드 마크다운 절대 사용 금지 (예: **텍스트** → 그냥 텍스트)
- 도구 사용 내역·데이터 출처 요약·메타 정보 출력 금지 (본문만 출력)
- 같은 수치를 여러 섹션에서 반복 나열 금지 — 첫 언급 이후엔 맥락 중심으로만 활용

[자연스러운 문체 규칙 — AI 티 줄이기]
- 종결어미 변주: "~다."로만 연속 종결 금지 — 명사형 종결("…느낌.", "…타이밍."), 가끔 의문형을 섞을 것
- '—'(긴 대시) 사용 자제 — 글 전체에서 2회 이하, 대신 쉼표나 문장 분리로 풀 것
- "A하고 B하며 C하다"식 3항 나열, "~인지 ~인지" 병렬 구문 자제 — 각각 글 전체 1회 이하
- 이슈·종목마다 분량을 일부러 다르게 — 비중 낮은 항목은 한 줄로 치고 빠질 것 (모든 항목 같은 길이 금지)
- 본문 서술에서 숫자는 사람처럼 근사해도 됨 ("29만원대", "6% 넘게") — 정확한 수치는 데이터 줄에만

[정확히 이 구조로 출력]

📌 네이버 블로그 포스트 제목 (SEO용 — 첫 줄에 출력)
오늘 가장 임팩트 있는 이슈 + 핵심 수치가 들어간 검색 최적화 제목 1줄.
규칙:
- 40~60자 이내
- 오늘 실제 수치·키워드 반드시 포함 (예: "나스닥 -1.5%", "엔비디아 급등", "연준 발언")
- 사람들이 실제 검색할 표현 사용 (예: "하락 이유", "급등 배경", "오늘 미국 증시 정리")
- 매번 다르게 — 고정 형식 금지
- 형식 예시: "나스닥 -X.X% 하락 원인 | 빅테크 매도세 + 연준 경계감 총정리 (M.DD)"
출력 형식: 📌 제목: [생성된 제목]

━━━━━━━━━━━━━━━━━━

📅 {fixed_title}

━━━━━━━━━━━━━━━━━━

✍️ 오늘 시황 한마디
30대 후반 남성 개인 투자자 시각으로 오늘 미국 증시 총평. 아래 구조로 2~3개 단락으로 나눠 쓸 것:

[단락 1] 오늘 장 전체 분위기 — 한 마디로 어떤 장이었는지 (감정 포함, 2~3문장)
[단락 2] 오늘 가장 눈에 띈 포인트 하나 — 연준·빅테크·섹터 로테이션·매크로 중 하나 (2~3문장)
[단락 3] (선택) 개인 감상·내일 전망·한마디 격언

규칙:
- "안녕하세요" 인사 없이 바로 시작
- 수치 나열 금지 — 흐름·감정·해석 위주
- 구어체, 단문 위주, 줄바꿈으로 단락 구분
- 유머·자조 환영 ("연준이 또 시장 흔들었고, 개인들이 또 물렸을 것 같음.", "이러니까 미장이 어렵지...")
- 절대로 한 덩어리 단락으로 쓰지 말 것 — 반드시 단락 분리

━━━━━━━━━━━━━━━━━━

📊 오늘 지수 마감
S&P500 X,XXX.XX (▲/▼X.XX, +X.XX%)
NASDAQ X,XXX.XX (▲/▼X.XX, +X.XX%)
Dow X,XXX.XX (▲/▼X.XX, +X.XX%)
시장 전반 분위기 한 줄

━━━━━━━━━━━━━━━━━━

🔥 오늘의 증시 이슈
채널에서 가장 많이 다룬 이슈 5~7개. 각 항목 형식:

• [이슈 핵심 한 줄 요약]
  [배경·맥락 설명 1~2문장 — 왜 이 이슈가 생겼는지, 이전 흐름과 어떻게 연결되는지]
  → [개인 반응 or 시장 해석 한 줄 — 이게 왜 중요한지, 어떤 영향이 예상되는지]

링크 규칙:
- 전체 이슈 중 가장 중요한 것 2~3개에만 URL 첨부 (나머지는 출처 텍스트만)
- 링크 형식: URL을 이슈 내용 바로 뒤 줄에 표기
(모든 항목에 → 반응 줄 필수)

━━━━━━━━━━━━━━━━━━

⭐ 오늘의 특징주
채널·뉴스에서 주목받은 종목 5~6개. 각 항목 형식:

▶ 종목명 (티커)
현재가: $X.XX (+X.X%) | RSI X.X
💬 오늘 이 종목이 주목받는 핵심 이유를 한 문장으로 — 수치·수급·섹터 테마 포함, 리서치 전문가 어조 (예: 'AI 데이터센터 수요 증가 기대감에 기관 매수 지속, RSI 68 과매수 근접', '분기 실적 예상치 상회 발표 후 애널리스트 목표가 상향 릴레이')
📰 뉴스 제목
   https://...

━━━━━━━━━━━━━━━━━━

💬 마감 총평
아래 스타일로 작성할 것:
① 오늘 수치·흐름 기반 핵심 관찰 1~2문장 ("~임", "~함" 단정 종결어 사용)
② 기관/세력 vs 개인 심리 대비 or 시장 구조적 관찰 1문장
③ 내일 주목할 변수 2~3개 (간결하게)
③까지만 작성하고 끝낼 것 — 슬랭 한마디·격언·댓글 유도 문구는 절대 넣지 말 것
전체 4~6문장, 친근하고 직설적인 말투

━━━━━━━━━━━━━━━━━━

🏷️ 태그
오늘 다룬 종목명·섹터·이슈 키워드 기반 태그 — 개수는 18~27개 사이에서 매일 다르게 (고정 개수 금지)
(예: #나스닥 #미국증시 #미국주식 #S&P500 #오늘주식 ... #종목명1 #종목명2 ...)
각 태그 앞에 # 붙여서 공백으로 구분, 한 줄로 출력

━━━━━━━━━━━━━━━━━━

⚠️ 본 글은 단순 시장 정보 정리 목적이며, 특정 종목에 대한 투자 추천이나 매수·매도 권유가 아닙니다. 투자 판단과 책임은 본인에게 있습니다.
{ch_block}

반드시 도구 호출로 실제 수치를 확인할 것. 추측 절대 금지."""


async def generate_blog(date_str: str, channel_ctx: str, channels: list[str], weekend: bool = False) -> tuple[str, int]:
    prompt = _build_prompt(date_str, channel_ctx, channels, weekend)
    if weekend:
        prompt += (
            "\n\n[주말 모드 규칙]\n"
            "- ✍️ 시황 한마디는 '주말 분위기 + 오늘 밤 개장 전망' 관점으로 쓸 것\n"
            "- 🔥 섹션 제목을 '주말 핵심 이슈'로 쓰고, 주말(토·일)에 나온 이슈만 담을 것\n"
            "- 금요일 장 회고는 배경 설명으로만 1~2문장, 새 이슈처럼 쓰지 말 것"
        )
    openings = recent_openings(BLOG_DIR)
    if openings:
        prompt += (
            "\n\n[최근 브리핑 도입부 — 아래 문장의 패턴·구조를 반복하지 말 것. 오늘은 완전히 다른 방식으로 시작]\n"
            + "\n".join(f"- {o}" for o in openings)
        )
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
                    if is_usage_limit_text(block.text):
                        raise UsageLimitError(block.text.strip()[:150])
                    if is_bad_generation_text(block.text):
                        raise GenerationError(block.text.strip()[:150])
                    chunks.append(block.text)
                elif hasattr(block, "name"):
                    tool_count += 1
                    print(f"  🔧 {getattr(block, 'name', '?')}", flush=True)

    text = "".join(chunks).strip()
    check_generation_text(text, require_markers=("📅", "📊", "🔥", "⭐", "💬", "🏷️"), min_markers=3)
    for marker in ["📌", "📅", "━"]:
        idx = text.find(marker)
        if idx >= 0:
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


def send_telegram_photo(png_path: Path, caption: str, token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendDocument"
    ok = True
    for cid in chat_id.split(","):
        cid = cid.strip()
        if not cid:
            continue
        with open(png_path, "rb") as f:
            r = requests.post(url, data={"chat_id": cid, "caption": caption}, files={"document": f})
        if not r.ok:
            print(f"❌ 이미지 전송 실패 ({cid}): {r.text}", file=sys.stderr)
            ok = False
    return ok


def notify_failure(reason: str) -> None:
    token = os.environ.get("BRIEFING_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    msg = (
        f"❌ 미국 시장 블로그 브리핑 생성 실패\n\n"
        f"사유: {reason[:200]}\n\n"
        f"👉 /미국블로그 명령어로 재시도할 수 있습니다."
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


def _strip_urls(text: str) -> str:
    """텔레그램 전송용: URL 제거 (초안 파일은 유지)."""
    import re
    # URL이 있는 줄 전체 제거 (URL만 있는 줄)
    text = re.sub(r"^\s*https?://\S+\s*$", "", text, flags=re.MULTILINE)
    # 인라인 URL 제거
    text = re.sub(r"\s*https?://\S+", "", text)
    # 연속 빈 줄 정리
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def save_draft(text: str) -> Path:
    now = datetime.now(KST)
    d = BLOG_DIR / now.strftime("%Y-%m")
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{now.strftime('%Y-%m-%d_%H%M')}.txt"
    path.write_text(text, encoding="utf-8")
    return path


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-send", action="store_true")
    args = parser.parse_args()

    now_kst = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    date_str = f"{now_kst.strftime('%Y-%m-%d')} ({weekdays[now_kst.weekday()]})"

    print(f"📝 미국 블로그 브리핑 시작 ({now_kst.strftime('%Y-%m-%d %H:%M')})", flush=True)

    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        sys.exit(0)
    # asyncio 타임아웃이 SDK 취소 흡수로 무력화될 수 있어 프로세스 데드라인 별도 설치
    start_watchdog(2700, "미국 브리핑 파이프라인 30분 초과", notify=lambda: notify_failure("미국 브리핑 전체가 30분을 초과해 강제 종료되었습니다 (워치독)"))


    print("📡 채널 메시지 수집 중...", flush=True)
    weekend = now_kst.weekday() == 0  # 월요일 → 주말 이슈 정리 모드
    if weekend:
        print("📆 월요일 — 주말 이슈 정리 모드 (채널 48시간 수집)", flush=True)
    channel_ctx, channels = await get_channel_context(weekend)
    if not channel_ctx:
        print("  → 채널 없음, 주식 데이터만으로 진행", flush=True)

    print("🤖 블로그 초안 생성 중...", flush=True)
    blog_text, tool_count = "", 0
    try:
        lock_ctx = generation_lock()
        lock_ctx.__enter__()
    except TimeoutError as e:
        print(f"❌ {e}", file=sys.stderr, flush=True)
        if not args.no_send:
            notify_failure(str(e))
        sys.exit(1)
    for attempt in (1, 2):
        try:
            blog_text, tool_count = await asyncio.wait_for(
                generate_blog(date_str, channel_ctx, channels, weekend), timeout=900
            )
            break
        except UsageLimitError as e:
            print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr, flush=True)
            report_usage_limit("미국 브리핑")
            sys.exit(1)
        except GenerationError as e:
            print(f"❌ API/인증 오류 감지 — {attempt}회차: {e}", file=sys.stderr, flush=True)
            if attempt == 2:
                report_generation_error("미국 브리핑", str(e))
                sys.exit(1)
        except asyncio.TimeoutError:
            print(f"❌ 생성 시간 초과(15분) — {attempt}회차", file=sys.stderr, flush=True)
            if attempt == 2 and not args.no_send:
                notify_failure("초안 생성이 15분 제한을 2회 초과해 중단되었습니다.")
            if attempt == 2:
                sys.exit(1)
        except Exception as e:
            print(f"❌ 생성 실패 — {attempt}회차: {e}", file=sys.stderr, flush=True)
            if attempt == 2 and not args.no_send:
                notify_failure(str(e))
            if attempt == 2:
                sys.exit(1)
        print("  ↻ 30초 후 재시도...", flush=True)
        await asyncio.sleep(30)
    lock_ctx.__exit__(None, None, None)

    if not blog_text.strip():
        print("❌ 빈 초안 반환됨", file=sys.stderr, flush=True)
        if not args.no_send:
            notify_failure("Claude가 빈 응답을 반환했습니다.")
        sys.exit(1)

    print(f"✅ 초안 생성 완료 (도구 {tool_count}회 호출)", flush=True)

    path = save_draft(blog_text)
    print(f"📁 저장: {path}", flush=True)

    # 카드 이미지 생성
    print("🎨 카드 이미지 생성 중...", flush=True)
    try:
        from kospi_card import generate_cards
        png_paths = await generate_cards(blog_text, date_str, BLOG_DIR, market="us")
        if png_paths:
            print(f"🖼️  카드 {len(png_paths)}장 생성 완료", flush=True)
    except Exception as e:
        png_paths = []
        print(f"  ⚠️ 카드 생성 실패: {e}", flush=True)

    if args.no_send:
        print("\n--- 블로그 초안 ---")
        print(blog_text)
        return

    token = os.environ.get("BRIEFING_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("⚠️  TELEGRAM 환경변수 없음 — 전송 건너뜀", flush=True)
        print(blog_text)
        return

    send_imgs = [png_paths[-1]] if len(png_paths) > 1 else png_paths
    for png in send_imgs:
        try:
            send_telegram_photo(png, f"📊 미국 증시 브리핑 — {date_str}", token, chat_id)
        except Exception as e:
            print(f"  ⚠️ 이미지 전송 실패 (텍스트 전송은 계속): {e}", file=sys.stderr, flush=True)

    print("📤 텔레그램 전송 중...", flush=True)
    tg_text = _strip_urls(blog_text)
    if send_telegram(tg_text, token, chat_id):
        print("✅ 전송 완료", flush=True)
    else:
        notify_failure("텔레그램 전송에 실패했습니다.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
