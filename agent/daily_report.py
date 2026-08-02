"""
일일 시장 리포트 생성 + 텔레그램 전송 스크립트.

실행:
  .venv/bin/python daily_report.py            # 리포트 생성 + 텔레그램 전송
  .venv/bin/python daily_report.py --no-send  # 리포트만 생성 (전송 X)
  .venv/bin/python daily_report.py --dry-run  # 도구 호출 안 함 (Claude 응답 흐름만 확인)

환경변수 (.env 또는 셸):
  TELEGRAM_BOT_TOKEN  봇 토큰
  TELEGRAM_CHAT_ID    수신자 chat_id

스케줄링은 launchd plist 참조: /Users/kms/.../com.stock.dailyreport.plist
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

import requests
import subprocess
from claude_agent_sdk import (
    ClaudeSDKClient,
    AssistantMessage,
    TextBlock,
)

from claude_agent import (build_options, start_watchdog, UsageLimitError, GenerationError,
                          is_usage_limit_text, check_generation_text, usage_limit_active,
                          report_usage_limit, report_generation_error, generation_lock)

# .env 자동 로드 (있으면)
ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

REPORT_DIR = Path(__file__).parent / "reports"
REPORT_DIR.mkdir(exist_ok=True)

REPORT_PROMPT = """오늘의 시장 리포트를 작성해줘. 출력은 텔레그램 메시지로 전송되므로 텔레그램 친화 형식으로 작성해라.

[작업 순서 — 도구 호출 총 20회 이내로 끝낼 것 (초과 금지)]
1. KOSPI 과매도 종목 스캔 1회 (limit=30) → RSI 35 이하 상위 3개 추출
2. 나스닥 과매도 종목 스캔 1회 (limit=30) → RSI 35 이하 상위 3개 추출
3. 선정된 6개 종목에 대해서만:
   - 재무지표 조회 (PER/PBR/ROE)
   - 최신 뉴스 2개 조회
   (스캔 결과에 이미 있는 RSI·가격 재조회 금지 — get_stock_rsi 중복 호출 금지)
4. 종합 판단: 펀더멘털 양호 + 악재 없으면 "관심", 둘 다 충족 + RSI 30 이하면 "매수후보"

[텔레그램 형식 규칙 — 매우 중요]
- 표(table) 절대 사용 금지 (텔레그램에서 깨짐)
- 마크다운 헤더(#, ##) 사용 금지
- *별표* 로 굵게 강조 가능 (1개씩만)
- 섹션 구분은 ━━━━━━━━━━━━ 로
- 종목 한 개당 4~5줄 블록 형식 (모바일 가독성)
- 이모지 적극 활용
- 줄 길이 짧게 (모바일 한 줄에 다 들어오게)

[정확히 이 형식으로 출력]

📊 *일일 시장 리포트*
2026-05-14 (수)

🌡️ 시장 온도: 과매도 / 중립 / 과매수 중 하나
주요 지수 RSI 한 줄 코멘트

━━━━━━━━━━━━━━━━━━

🇰🇷 *KOSPI 과매도 후보*

🔸 *카카오* (035720)
💰 42,950원 (-1.38%)
📉 RSI 30.4 | PER 24.6 | ROE 3.6%
⚠️ 관심
💬 자회사 美상장 모멘텀 존재

🔸 *셀트리온* (068270)
💰 190,500원 (-1.45%)
📉 RSI 39.6 | PER 25.7 | ROE 5.9%
👀 관심
💬 영업이익률 35% 우수

(이런 식으로 3개)

━━━━━━━━━━━━━━━━━━

🇺🇸 *NASDAQ 과매도 후보*

🔸 *Netflix* (NFLX)
💰 $87.66 (+2.59%)
📉 RSI 38.0 | PER 28.3 | ROE 48.5%
🌟 관심+
💬 ROE 48.5% 탁월

(같은 형식으로 3개)

━━━━━━━━━━━━━━━━━━

💡 *오늘의 추천*

🚨 매수후보: 없음 또는 종목명
👀 관심 (KR): 카카오, NAVER
🌟 관심 (US): PYPL, META, NFLX
🚫 회피: 없음 또는 종목명 (사유)

━━━━━━━━━━━━━━━━━━

📰 *핵심 뉴스*

• 카카오: 카카오모빌리티 美상장 추진
• NAVER: 우버-배민 컨소시엄 검토
• NFLX: 콘텐츠 경제효과 $3,250억 발표
(추천 종목 위주, 1줄씩 5~6개)

━━━━━━━━━━━━━━━━━━

📌 *종합 시각*
2~3줄로 오늘 핵심 메시지 정리

━━━━━━━━━━━━━━━━━━

🗂 *데이터 출처*
• 주가·RSI: FinanceDataReader (KRX) + yfinance (Yahoo)
• 재무지표: yfinance + 네이버 WISEfn
• 뉴스 (KR): 네이버 금융
• 뉴스 (US): Yahoo Finance
• 분석: Claude Sonnet — 조회 수치만 인용

반드시 도구를 호출해서 실제 수치를 인용해라. 추측 금지.
표(|---|---|) 절대 쓰지 말 것. 줄 단위 블록 형식 엄수."""


async def generate_report(dry_run: bool = False) -> str:
    """Claude Agent SDK로 리포트 생성. 도구 호출 없는 메시지(최종 답변)만 수집."""
    options = build_options(model="sonnet", max_turns=16)  # 도구 폭식 방지
    chunks = []
    tool_calls = []

    async with ClaudeSDKClient(options=options) as client:
        if dry_run:
            await client.query("간단히 인사만 해줘 (도구 사용 X)")
        else:
            await client.query(REPORT_PROMPT)

        async for msg in client.receive_response():
            if not isinstance(msg, AssistantMessage):
                continue

            # 이 메시지에 도구 호출이 포함됐는지 확인
            has_tool_use = any(
                hasattr(b, "name") and hasattr(b, "input") for b in msg.content
            )

            for block in msg.content:
                if isinstance(block, TextBlock):
                    # 도구와 함께 온 텍스트는 Claude의 "thinking" — 버림
                    # 도구 없는 메시지의 텍스트만 최종 답변으로 수집
                    if not has_tool_use:
                        chunks.append(block.text)
                elif hasattr(block, "name") and hasattr(block, "input"):
                    tool_name = getattr(block, "name", "?")
                    tool_calls.append(tool_name)
                    print(f"  🔧 도구 호출: {tool_name}", flush=True)

    full_text = "".join(chunks)
    check_generation_text(full_text)

    # 리포트 본문(📊) 이전의 진행 narration 제거
    marker_idx = full_text.find("📊")
    if marker_idx > 0:
        full_text = full_text[marker_idx:]

    # 본문 뒤의 코드블록/구분선 잔재 정리
    full_text = full_text.strip()
    # "---" 단독 줄 이후 제거 (Claude가 추가한 작성근거/표 등)
    for sep in ["\n---\n", "\n---"]:
        idx = full_text.find(sep)
        if idx > 0:
            full_text = full_text[:idx].rstrip()
            break

    return full_text, tool_calls


def _send_chunks(text: str, token: str, chat_id: str) -> bool:
    """단일 대상에 ━ 구분선 단위로 분할 전송."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    sections, current = [], []
    for line in text.split("\n"):
        if "━━━" in line and current:
            sections.append("\n".join(current).strip())
            current = []
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())

    chunks, buf = [], ""
    for s in sections:
        if len(buf) + len(s) + 2 <= 4000:
            buf = f"{buf}\n\n{s}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)

    for chunk in chunks:
        r = requests.post(url, data={
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": "Markdown",
            "disable_web_page_preview": "true",
        })
        if not r.ok:
            r = requests.post(url, data={
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": "true",
            })
            if not r.ok:
                print(f"❌ 텔레그램 전송 실패: {r.text}", file=sys.stderr)
                return False
    return True


def send_telegram(text: str, token: str, chat_id: str) -> bool:
    """콤마 구분 chat_id 지원 — 모든 대상에 전송."""
    ids = [c.strip() for c in chat_id.split(",") if c.strip()]
    return all(_send_chunks(text, token, cid) for cid in ids)


def save_report(text: str) -> Path:
    """리포트를 마크다운 파일로 저장."""
    now = datetime.now()
    filename = f"{now.strftime('%Y-%m-%d_%H%M')}.md"
    path = REPORT_DIR / filename
    path.write_text(text)
    return path


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-send", action="store_true", help="텔레그램 전송 안 함")
    parser.add_argument("--dry-run", action="store_true", help="간단 테스트 (도구 호출 X)")
    args = parser.parse_args()

    print(f"📊 일일 리포트 생성 시작 ({datetime.now().strftime('%Y-%m-%d %H:%M')})")
    if usage_limit_active():
        print("⏭️ 클로드 사용량 한도 마커 감지(2시간 이내) — 이번 회차 건너뜀", flush=True)
        sys.exit(0)
    # asyncio 타임아웃이 SDK 취소 흡수로 무력화될 수 있어 프로세스 데드라인 별도 설치
    start_watchdog(1800, "일일 리포트 파이프라인 30분 초과", notify=None)

    print(f"   모델: Claude Sonnet (Pro 구독 인증)")
    print(f"   모드: {'dry-run' if args.dry_run else '정식'}")
    print()

    try:
        with generation_lock():
            report_text, tool_calls = await asyncio.wait_for(
            generate_report(dry_run=args.dry_run), timeout=540
        )
    except UsageLimitError as e:
        print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr)
        report_usage_limit("일일 리포트")
        sys.exit(1)
    except GenerationError as e:
        print(f"❌ API/인증 오류 감지: {e}", file=sys.stderr)
        report_generation_error("일일 리포트", str(e))
        sys.exit(1)
    except asyncio.TimeoutError:
        print("❌ 생성 시간 초과(9분) — 중단", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"❌ 리포트 생성 실패: {e}", file=sys.stderr)
        sys.exit(1)

    if not report_text.strip():
        print("❌ 빈 리포트 반환됨", file=sys.stderr)
        sys.exit(1)

    print(f"\n✅ 리포트 생성 완료 (도구 {len(tool_calls)}회 호출)")

    # 파일 저장
    report_path = save_report(report_text)
    print(f"📁 저장됨: {report_path}")

    # 텔레그램 전송
    if args.no_send or args.dry_run:
        print("\n🚫 텔레그램 전송 건너뜀")
        print("\n--- 리포트 내용 ---")
        print(report_text)
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("\n⚠️  TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 환경변수 없음 — 전송 건너뜀")
        print("    .env 파일에 추가하거나 셸에서 export 하세요.")
        return

    print("\n📤 텔레그램 전송 중...")
    if send_telegram(report_text, token, chat_id):
        print("✅ 전송 완료")
    else:
        print("❌ 전송 실패", file=sys.stderr)
        sys.exit(1)

    # 채널 브리핑 (MONITOR_CHANNELS 설정된 경우에만)
    # 각 단계는 독립 실행 — 하나 실패해도 다음 단계로 진행
    channels_raw = os.environ.get("MONITOR_CHANNELS", "").strip()
    if channels_raw:
        venv_python = Path(__file__).parent / ".venv/bin/python"
        SUBPROCESS_TIMEOUT = 600  # 10분 초과 시 강제 종료

        def run_script(label: str, script_path: Path) -> bool:
            print(f"\n{label} 시작...", flush=True)
            try:
                result = subprocess.run(
                    [str(venv_python), str(script_path)],
                    cwd=str(Path(__file__).parent),
                    timeout=SUBPROCESS_TIMEOUT,
                )
                if result.returncode != 0:
                    print(f"⚠️  {label} 실패 (exit {result.returncode})", file=sys.stderr, flush=True)
                    return False
                return True
            except subprocess.TimeoutExpired:
                print(f"⚠️  {label} 타임아웃 ({SUBPROCESS_TIMEOUT}초 초과)", file=sys.stderr, flush=True)
                return False
            except Exception as e:
                print(f"⚠️  {label} 오류: {e}", file=sys.stderr, flush=True)
                return False

        # 📡 채널 브리핑: 효용이 낮아 발송 비활성화 (2026-07-24). 재활성화하려면 아래 주석 해제.
        # run_script("📡 채널 브리핑", Path(__file__).parent / "channel_report.py")

        # 🌅 모닝 브리핑 / 📅 경제 캘린더는 2026-07-27부터 각자 launchd 잡으로 분리.
        #   (이 리포트가 한도·오류로 조기 종료되면 뒤따르던 브리핑이 조용히 누락되던 문제)
        #   com.stock.morningbriefing (06:15), com.stock.econcalendar (월 06:20)


if __name__ == "__main__":
    asyncio.run(main())
