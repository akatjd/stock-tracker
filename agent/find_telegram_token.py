"""
텔레그램 봇 토큰 확인 가이드 + chat_id 자동 추출 도우미.

사용법:
  1. 텔레그램에서 @BotFather 검색 → /mybots → 봇 선택 → API Token 클릭
  2. 토큰 복사 후 아래 명령 실행
     .venv/bin/python find_telegram_token.py <토큰>

  → 봇에게 메시지 보낸 후 위 명령을 실행하면 chat_id를 자동으로 찾아줌
"""

import sys
import requests


def find_chat_id(token: str) -> None:
    print(f"🔍 봇 정보 조회 중...")
    r = requests.get(f"https://api.telegram.org/bot{token}/getMe")
    if not r.ok:
        print(f"❌ 토큰이 유효하지 않습니다: {r.text}")
        sys.exit(1)

    bot = r.json().get("result", {})
    print(f"✅ 봇 확인: @{bot.get('username')} ({bot.get('first_name')})")
    print()
    print(f"📱 다음 단계:")
    print(f"   1. 텔레그램에서 @{bot.get('username')} 검색")
    print(f"   2. 봇과 대화 시작 (/start 입력)")
    print(f"   3. 아무 메시지나 1개 보내기 (예: '안녕')")
    print(f"   4. 이 스크립트를 다시 실행하면 chat_id 추출됨")
    print()

    input("위 단계 완료 후 Enter를 누르세요... ")

    print()
    print(f"🔍 최근 메시지에서 chat_id 추출 중...")
    r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates")
    if not r.ok:
        print(f"❌ 메시지 조회 실패: {r.text}")
        sys.exit(1)

    updates = r.json().get("result", [])
    if not updates:
        print(f"⚠️  메시지가 없습니다. 봇과 대화를 시작했는지 확인하세요.")
        print(f"    @{bot.get('username')} 에서 /start 명령 또는 아무 메시지 입력")
        sys.exit(1)

    # 마지막 메시지의 chat_id
    last = updates[-1]
    chat = last.get("message", {}).get("chat", {})
    chat_id = chat.get("id")
    name = chat.get("first_name", "") + " " + chat.get("last_name", "")

    print(f"✅ chat_id 확인됨: {chat_id} ({name.strip()})")
    print()
    print(f"📝 .env 파일에 추가:")
    print(f"   TELEGRAM_BOT_TOKEN={token}")
    print(f"   TELEGRAM_CHAT_ID={chat_id}")
    print()

    # 테스트 메시지 전송
    answer = input("테스트 메시지 보낼까요? (y/N): ").strip().lower()
    if answer == "y":
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": "✅ 일일 리포트 봇 연결 테스트 성공"},
        )
        if r.ok:
            print("✅ 테스트 메시지 전송 완료 — 텔레그램 확인하세요!")
        else:
            print(f"❌ 전송 실패: {r.text}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("사용법: python find_telegram_token.py <봇토큰>")
        print()
        print("토큰 확인 방법:")
        print("  1. 텔레그램에서 @BotFather 검색")
        print("  2. /mybots 입력")
        print("  3. 본인 봇 선택")
        print("  4. 'API Token' 버튼 클릭")
        sys.exit(1)

    find_chat_id(sys.argv[1])
