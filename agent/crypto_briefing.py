"""
암호화폐 시장 마감 브리핑 — 블로그 초안 생성.

매일 09:00 KST 자동 실행 (launchd)
  · BTC / ETH 가격·등락률
  · 공포·탐욕 지수 (Alternative.me)
  · 텔레그램 크립토 채널 뉴스 수집
  · Claude 블로그 초안 → blog_drafts_crypto/ 저장 + 텔레그램 전송

실행:
  .venv/bin/python crypto_briefing.py            # 생성 + 전송
  .venv/bin/python crypto_briefing.py --no-send  # 파일만 저장
"""

import argparse
import asyncio
import os
import re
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
import crypto_signals

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

KST = pytz.timezone("Asia/Seoul")
BLOG_DIR = Path(__file__).parent / "blog_drafts_crypto"
BLOG_DIR.mkdir(exist_ok=True)


def _load_crypto_channels() -> list[str]:
    """CRYPTO_CHANNELS 우선, 없으면 MONITOR_CHANNELS 폴백."""
    raw = os.environ.get("CRYPTO_CHANNELS") or os.environ.get("MONITOR_CHANNELS", "")
    return [c.strip() for c in raw.split(",") if c.strip()]


async def get_channel_context() -> tuple[str, list[str]]:
    """텔레그램 채널 메시지 수집 → (메시지 텍스트, 채널 목록)."""
    channels = _load_crypto_channels()
    if not channels:
        return "", []

    using_fallback = not os.environ.get("CRYPTO_CHANNELS")
    if using_fallback:
        print("  ⚠️ CRYPTO_CHANNELS 미설정 → MONITOR_CHANNELS 사용 (크립토 전용 채널 설정 권장)", flush=True)

    try:
        msgs = await asyncio.wait_for(collect_all_messages(channels), timeout=90)
        if msgs:
            uniq = dedup_messages(msgs)
            print(f"  📥 채널 메시지 {len(msgs)}개 수집 → 중복 제거 후 {len(uniq)}개 ({', '.join(channels)})", flush=True)
            return "\n---\n".join(uniq[:120]), channels
    except Exception as e:
        print(f"  ⚠️ 채널 수집 실패 (주식 데이터만 진행): {e}", file=sys.stderr, flush=True)
    return "", []


def _build_prompt(date_str: str, channel_ctx: str, channels: list[str], signals_block: str = "") -> str:
    ch_names = ", ".join(channels) if channels else "없음"
    md = f"{int(date_str[5:7])}.{int(date_str[8:10])}"  # 제목 끝 날짜 표기 "7.4"

    sig_block = (
        f"\n\n━━━━━━━━━━━━━━━━━━\n"
        f"[🚀 핫·신규·밈 시그널 — 실시간 수집 데이터]\n"
        f"{signals_block}\n"
        f"(이 데이터를 아래 '🚀 핫·신규·밈 코인' 섹션 작성에 그대로 활용. 수치 인용, 추측 금지)"
    ) if signals_block else ""

    if channel_ctx:
        ch_block = (
            f"\n\n━━━━━━━━━━━━━━━━━━\n"
            f"[📡 오늘 채널 메시지 — {ch_names}]\n"
            f"아래는 암호화폐 관련 채널 원문 메시지다.\n"
            f"어떤 코인·이슈가 가장 많이 언급됐는지 파악하고,\n"
            f"URL이 포함된 내용은 출처 링크를 그대로 가져올 것.\n"
            f"특정 코인·섹터가 급등락했다면 채널 메시지 전체를 교차 참조해\n"
            f"원인이 된 뉴스·이벤트를 반드시 찾아 연결할 것.\n"
            f"각 메시지 앞 [MM-DD HH:MM]은 작성 시각(한국시간)이다. 24시간치 수집이라\n"
            f"어제 시황 회고가 섞여 있으니 가격·등락 주장은 시각을 확인할 것.\n"
            f"채널의 가격·등락 주장은 반드시 도구로 조회한 수치와 대조하고,\n"
            f"모순되면 채널 주장을 버리고 도구 수치를 따를 것.\n\n"
            f"{channel_ctx[:12000]}"
        )
        step4 = (
            "4. 채널 메시지 분석:\n"
            "   - 가장 많이 언급된 코인·이슈·테마 추출\n"
            "   - 주목 코인 파악 → get_stock_rsi (ticker=BTC-USD 형식) 로 RSI 확인\n"
            "   (채널이 1차 소스, 뉴스는 2차 소스)"
        )
    else:
        ch_block = ""
        step4 = "4. 조회한 데이터를 바탕으로 초안 작성"

    return f"""오늘({date_str}) 암호화폐 시장 마감 일지 블로그 초안을 작성해줘.

[작업 순서]
1. get_crypto_market → BTC·ETH·SOL·XRP·BNB 현재 가격·등락률 확인
2. get_fear_greed_index → 공포·탐욕 지수 확인
3. 채널 메시지 + 가격 데이터에서 오늘의 주요 이슈·주목 코인 파악
4. 주목 코인 4~5개:
   - get_stock_rsi (ticker=BTC-USD, ETH-USD, SOL-USD 등, market=NASDAQ) → 현재가·등락률·RSI
   - get_news (symbol=BTC-USD, market=NASDAQ) → Yahoo Finance 뉴스 (URL 포함)
{step4}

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
- ①②③ 번호는 마감 총평의 '내일 주목할 변수'에서만 사용, 다른 곳 금지
- 본문 서술에서 숫자는 사람처럼 근사해도 됨 ("62,500달러쯤") — 정확한 수치는 가격 현황·주목 코인 데이터 줄에만

[정확히 이 구조로 출력]

오늘의 SEO 제목 ({md})
첫 줄 = 완성된 포스트 제목 한 줄. 규칙:
- 오늘 가장 임팩트 있는 이슈·핵심 수치가 들어간 검색 최적화 제목(40~60자) + 끝에 " ({md})" 날짜
- 오늘 실제 수치·키워드 반드시 포함 (예: "비트코인 -2.5%", "공포탐욕지수 23", "BTC 급락")
- 사람들이 실제 검색할 표현 사용 (예: "하락 이유", "원인 총정리", "오늘 코인 시황")
- 매번 다르게 — 고정 형식 금지
- "📌 제목:" 같은 라벨, 별도 헤더 줄, 제목 주변 구분선 절대 금지 — 제목 텍스트 한 줄만

(제목 다음 빈 줄 하나 두고, 섹션 헤더 없이 바로 시황 한마디 시작)

코인 몇 년 된 30대 후반 남성 개인 투자자 시각으로 오늘 암호화폐 시장 총평:
[흐름 1] 오늘 장 전체 분위기 — 한 마디로 어떤 장이었는지 (감정 포함)
[흐름 2] 오늘 가장 눈에 띈 포인트 하나 — BTC 방향성, 고래 움직임, 특이 알트 중 하나
[흐름 3] (선택) 개인 감상·내일 전망·한마디

규칙:
- "안녕하세요" 인사 없이 바로 시작
- 수치 나열 금지 — 흐름·감정·해석 위주
- 구어체, 단문 위주
- 한 문장(길어야 두 문장) 쓸 때마다 줄바꿈 + 빈 줄로 단락 분리 — 모바일에서 한 호흡씩 읽히게
- 코인판 표현 환영 ("존버", "고래 패턴", "알트 각개전투", "공포 지수 바닥권" 등)

━━━━━━━━━━━━━━━━━━

📊 오늘 가격 현황
BTC $X,XXX,XXX (▲/▼X,XXX, +X.XX%)
ETH $X,XXX (▲/▼X.XX, +X.XX%)
공포탐욕지수: XX (탐욕/공포/중립/극도의탐욕/극도의공포)
시장 분위기 한 줄

━━━━━━━━━━━━━━━━━━

🔥 오늘의 크립토 이슈
채널에서 가장 많이 다룬 이슈 5~7개. 각 항목 형식:

• [이슈 핵심 한 줄 요약]
[배경·맥락 설명 1~2문장 — 왜 이 이슈가 생겼는지, 온체인/규제/거시 흐름과 어떻게 연결되는지]
→ [개인 반응 or 시장 해석 한 줄 — 이게 코인 시장에 왜 중요한지, 어떤 영향이 예상되는지]

링크 규칙:
- 전체 이슈 중 가장 중요한 것 2~3개에만 URL 첨부 (나머지는 출처 텍스트만)
- 링크 형식: URL을 이슈 내용 바로 뒤 줄에 표기
(모든 항목에 → 반응 줄 필수, 본문·URL·→ 줄 모두 들여쓰기 없이 왼쪽 정렬)

━━━━━━━━━━━━━━━━━━

🚀 핫·신규·밈 코인
[🚀 핫·신규·밈 시그널] 데이터를 바탕으로 정리. 시그널 데이터가 없으면 이 섹션 전체를 생략할 것.
🔥 트렌딩(검색 급상승): 종목 3~5개 + 한 줄 해석
🐸 밈 무버(급등·급락): 크게 움직인 밈코인 2~4개. 각 항목은 아래 형식으로 '이유'를 반드시 붙일 것
  · 코인명 등락률 — 움직인 이유 한 줄
  · 이유는 [채널 메시지]에서 해당 코인이 언급된 내용을 우선 찾고, 없으면 get_news(ticker=코인명-USD)로 관련 뉴스를 조회해 근거를 확보할 것
  · 채널·뉴스 어디에도 근거가 없으면 "뚜렷한 촉매 확인 안 됨 — 단순 수급/변동성 추정"이라고 솔직히 표기 (이유를 지어내지 말 것)
  · 급등뿐 아니라 급락한 밈도 반드시 포함해 이유를 설명할 것
📈 거래량 동반 급등 알트: 2~4개 (거래량 동반이라 신뢰도 ↑)
🆕 신규 상장(업비트): 종목명 나열 + 한 줄 코멘트 (한국 수급 촉매)
규칙: 제공 데이터·수치만 사용(추측 금지), 각 줄 간결하게, 신규/밈은 "과열·고변동 주의" 한마디 포함

━━━━━━━━━━━━━━━━━━

⭐ 오늘의 주목 코인
채널·뉴스에서 주목받은 코인 4~5개 (BTC·ETH 포함 필수). 각 항목 형식:

▶ 코인명 (티커)
현재가: $X,XXX (+X.X%) | RSI X.X
💬 오늘 이 코인이 주목받는 핵심 이유를 한 문장으로 — 온체인 데이터·수급·규제·기술 이슈 포함, 리서치 전문가 어조 (예: '분기 옵션 만기 임박 속 내재변동성 하락, 레버리지 청산 완료 후 기관 재매집 관찰', 'MiCA 라이선스 취득으로 유럽 기관 자금 유입 가시화')
📰 뉴스 제목
https://... (들여쓰기 없이)

━━━━━━━━━━━━━━━━━━

💬 마감 총평
아래 스타일로 작성할 것:
① 오늘 수치·흐름 기반 핵심 관찰 1~2문장 ("~임", "~함" 단정 종결어 사용)
② 기관 매집 vs 개인 심리 대비 or 시장 구조적 관찰 1문장 (예: 스트래티지·블랙록 같은 기관 동향 포함)
③ 내일 주목할 매크로·온체인 변수 2~3개 (간결하게)
③까지만 작성하고 끝낼 것 — 슬랭 한마디·격언·댓글 유도 문구는 절대 넣지 말 것
전체 4~6문장, 친근하고 직설적인 말투
여기도 한 문장(길어야 두 문장)마다 빈 줄로 단락 분리

(총평 마지막 단락 뒤 빈 줄 하나 두고, 구분선·"🏷️ 태그" 헤더 없이 바로 해시태그 한 줄)
오늘 다룬 코인명·이슈·테마 키워드 기반 태그 — 개수는 18~27개 사이에서 매일 다르게 (정확히 30개 같은 고정 개수 금지), 각 태그 앞 #, 공백 구분, 한 줄로 출력
(예: #비트코인 #이더리움 #암호화폐 #코인투자 #공포탐욕지수 ... #코인명1 #코인명2 ...)

━━━━━━━━━━━━━━━━━━

⚠️ 본 글은 단순 시장 정보 정리 목적이며, 특정 코인에 대한 투자 추천이나 매수·매도 권유가 아닙니다. 투자 판단과 책임은 본인에게 있습니다.
{ch_block}{sig_block}

반드시 도구 호출로 실제 수치를 확인할 것. 추측 절대 금지."""


async def generate_blog(date_str: str, channel_ctx: str, channels: list[str]) -> tuple[str, int]:
    try:
        signals_block = crypto_signals.signals_context()
    except Exception:
        signals_block = ""
    prompt = _build_prompt(date_str, channel_ctx, channels, signals_block)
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
    check_generation_text(text, require_markers=("📊", "🔥", "⭐", "💬", "🏷️"), min_markers=3)
    # 제목 줄("... (7.4)" 형태)부터 시작하도록 앞의 메타 출력만 제거. 못 찾으면 그대로.
    m = re.search(r"^.{8,80}\(\d{1,2}\.\d{1,2}\)\s*$", text, re.MULTILINE)
    if m and m.start() > 0:
        text = text[m.start():]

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
        f"❌ 암호화폐 블로그 브리핑 생성 실패\n\n"
        f"사유: {reason[:200]}\n\n"
        f"👉 /암호화폐 명령어로 재시도할 수 있습니다."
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

    print(f"🪙 암호화폐 블로그 브리핑 시작 ({now_kst.strftime('%Y-%m-%d %H:%M')})", flush=True)

    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        sys.exit(0)
    # asyncio 타임아웃이 SDK 취소 흡수로 무력화될 수 있어 프로세스 데드라인 별도 설치
    start_watchdog(2700, "암호화폐 브리핑 파이프라인 30분 초과", notify=lambda: notify_failure("암호화폐 브리핑 전체가 30분을 초과해 강제 종료되었습니다 (워치독)"))


    print("📡 채널 메시지 수집 중...", flush=True)
    channel_ctx, channels = await get_channel_context()
    if not channel_ctx:
        print("  → 채널 없음, 가격 데이터만으로 진행", flush=True)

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
                generate_blog(date_str, channel_ctx, channels), timeout=900
            )
            break
        except UsageLimitError as e:
            print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr, flush=True)
            report_usage_limit("암호화폐 브리핑")
            sys.exit(1)
        except GenerationError as e:
            print(f"❌ API/인증 오류 감지 — {attempt}회차: {e}", file=sys.stderr, flush=True)
            if attempt == 2:
                report_generation_error("암호화폐 브리핑", str(e))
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
        png_paths = await generate_cards(blog_text, date_str, BLOG_DIR, market="crypto")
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
        send_telegram_photo(png, f"🪙 암호화폐 브리핑 — {date_str}", token, chat_id)

    print("📤 텔레그램 전송 중...", flush=True)
    tg_text = _strip_urls(blog_text)
    if send_telegram(tg_text, token, chat_id):
        print("✅ 전송 완료", flush=True)
    else:
        notify_failure("텔레그램 전송에 실패했습니다.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
