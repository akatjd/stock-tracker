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
from claude_agent_sdk import (
    ClaudeSDKClient,
    AssistantMessage,
    TextBlock,
)

from claude_agent import build_options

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

REPORT_PROMPT = """오늘의 시장 리포트를 작성해줘.

[작업 순서]
1. KOSPI 과매도 종목 스캔 (limit=30) → RSI 35 이하 상위 3개 추출
2. 나스닥 과매도 종목 스캔 (limit=30) → RSI 35 이하 상위 3개 추출
3. 각 종목에 대해:
   - 재무지표 조회 (PER/PBR/ROE)
   - 최신 뉴스 2개 조회
4. 종합 판단: 펀더멘털 양호 + 악재 없으면 "관심", 둘 다 충족 + RSI 30 이하면 "매수후보"

[리포트 형식 — 마크다운으로]
## 📊 일일 시장 리포트 ({날짜})

### 🇰🇷 KOSPI 과매도 후보
| 종목 | RSI | PER | ROE | 등급 | 코멘트 |
|------|-----|-----|-----|------|--------|

### 🇺🇸 NASDAQ 과매도 후보
(같은 표 형식)

### 💡 오늘의 추천
- 매수후보: ...
- 관심: ...
- 회피: (악재 뉴스 있는 종목)

### 📰 주요 뉴스 요약
(각 추천 종목의 핵심 뉴스 1줄 요약)

반드시 도구를 호출해서 실제 수치를 인용해라. 추측 금지."""


async def generate_report(dry_run: bool = False) -> str:
    """Claude Agent SDK로 리포트 생성. 전체 텍스트 반환."""
    options = build_options(model="sonnet")
    chunks = []
    tool_calls = []

    async with ClaudeSDKClient(options=options) as client:
        if dry_run:
            await client.query("간단히 인사만 해줘 (도구 사용 X)")
        else:
            await client.query(REPORT_PROMPT)

        async for msg in client.receive_response():
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        chunks.append(block.text)
                    elif hasattr(block, "name") and hasattr(block, "input"):
                        tool_name = getattr(block, "name", "?")
                        tool_calls.append(tool_name)
                        print(f"  🔧 도구 호출: {tool_name}", flush=True)

    return "".join(chunks), tool_calls


def send_telegram(text: str, token: str, chat_id: str) -> bool:
    """텔레그램 메시지 전송. 4096자 초과 시 분할."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    # 4000자 단위 분할 (마크다운 안전 마진)
    chunks = []
    while text:
        if len(text) <= 4000:
            chunks.append(text)
            break
        # 줄 단위로 자르되 4000 넘지 않게
        cut = text.rfind("\n", 0, 4000)
        if cut == -1:
            cut = 4000
        chunks.append(text[:cut])
        text = text[cut:].lstrip()

    for i, chunk in enumerate(chunks):
        prefix = f"[{i+1}/{len(chunks)}] " if len(chunks) > 1 else ""
        r = requests.post(url, data={
            "chat_id": chat_id,
            "text": prefix + chunk,
            "parse_mode": "Markdown",
        })
        if not r.ok:
            # Markdown 파싱 실패 시 plain text로 재전송
            r = requests.post(url, data={
                "chat_id": chat_id,
                "text": prefix + chunk,
            })
            if not r.ok:
                print(f"❌ 텔레그램 전송 실패: {r.text}", file=sys.stderr)
                return False
    return True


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
    print(f"   모델: Claude Sonnet (Pro 구독 인증)")
    print(f"   모드: {'dry-run' if args.dry_run else '정식'}")
    print()

    try:
        report_text, tool_calls = await generate_report(dry_run=args.dry_run)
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


if __name__ == "__main__":
    asyncio.run(main())
