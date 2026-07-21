"""
국내증시 브리핑 발송 여부 사전 노티 — 매일 06:00 KST (launchd).

오늘이 개장일이면 "17:00 브리핑 예정", 휴장일이면 "오늘은 발송 없음"을
개인 브리핑 봇으로 알려준다. (공개 채널에는 보내지 않음)

실행:
  .venv/bin/python kr_schedule_notice.py            # 전송
  .venv/bin/python kr_schedule_notice.py --no-send  # 출력만
"""

import argparse
import os
import sys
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

KST = pytz.timezone("Asia/Seoul")


def build_message() -> str:
    from market_calendar import kr_holiday_name
    now = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    date_str = f"{now.strftime('%m/%d')}({weekdays[now.weekday()]})"

    holiday = kr_holiday_name()
    if holiday:
        return (
            f"📅 {date_str} 국내증시 휴장 ({holiday})\n"
            f"오늘은 국내증시 브리핑(17:00)과 오전·오후 이슈 정리가 발송되지 않습니다."
        )
    return (
        f"📅 {date_str} 국내증시 개장일\n"
        f"오늘 발송 예정: 오전장 정리 12:30 · 오후장 정리 16:00 · 마감 브리핑 17:00"
    )


def send(msg: str) -> bool:
    token = os.environ.get("BRIEFING_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID")
    if not token or not chat_id:
        print("⚠️ BRIEFING_BOT_TOKEN / BRIEFING_CHAT_ID 없음", file=sys.stderr)
        return False
    ok = True
    for cid in chat_id.split(","):
        if not cid.strip():
            continue
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": cid.strip(), "text": msg},
                timeout=15,
            )
            ok = ok and r.ok
        except Exception as e:
            print(f"❌ 전송 실패: {e}", file=sys.stderr)
            ok = False
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-send", action="store_true")
    args = p.parse_args()

    msg = build_message()
    print(msg)
    if not args.no_send:
        if send(msg):
            print("✅ 전송 완료")
        else:
            sys.exit(1)


if __name__ == "__main__":
    main()
