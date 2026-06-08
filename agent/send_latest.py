"""
최근에 생성된 리포트만 텔레그램으로 재전송 (리포트 재생성 X).

사용: .venv/bin/python send_latest.py
"""

import os
import sys
from pathlib import Path

# .env 로드
ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

from daily_report import send_telegram, REPORT_DIR


def main():
    files = sorted(REPORT_DIR.glob("*.md"), reverse=True)
    if not files:
        print("❌ 리포트 파일 없음")
        sys.exit(1)

    latest = files[0]
    print(f"📁 최신 리포트: {latest.name}")

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("❌ TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 미설정")
        sys.exit(1)

    text = latest.read_text()
    print(f"📤 전송 중... ({len(text)}자)")
    if send_telegram(text, token, chat_id):
        print("✅ 전송 완료")
    else:
        print("❌ 전송 실패")
        sys.exit(1)


if __name__ == "__main__":
    main()
