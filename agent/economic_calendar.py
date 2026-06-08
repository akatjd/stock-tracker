"""
이번 주 경제 캘린더 스크래핑 → 텔레그램 전송.

Investing.com 경제 캘린더에서 US/KR 중요도 ★★ 이상 이벤트 수집.
매주 월요일 7시 daily_report.py 에서 호출됨.

실행:
  .venv/bin/python economic_calendar.py            # 전송
  .venv/bin/python economic_calendar.py --no-send  # 터미널 출력만
"""

import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests
import pytz
from bs4 import BeautifulSoup

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

KST = pytz.timezone("Asia/Seoul")

DAY_KO = {
    "Monday": "월", "Tuesday": "화", "Wednesday": "수",
    "Thursday": "목", "Friday": "금", "Saturday": "토", "Sunday": "일",
}

COUNTRY_EMOJI = {"USD": "🇺🇸", "KRW": "🇰🇷"}
COUNTRY_NAME = {"USD": "미국", "KRW": "한국"}

IMPORTANCE_MIN = 2  # ★★ 이상만

# (검색 키워드, 한국어 이름) — 위에서부터 순서대로 매칭
EVENT_TRANSLATIONS: list[tuple[str, str]] = [
    # 고용
    ("Nonfarm Payrolls",                "비농업 고용지수 (NFP)"),
    ("Private Nonfarm Payrolls",        "민간 비농업 고용"),
    ("ADP Nonfarm Employment",          "ADP 민간 고용변화"),
    ("JOLTS Job Openings",              "JOLTS 구인건수"),
    ("Initial Jobless Claims",          "신규 실업수당 청구건수"),
    ("Continuing Jobless Claims",       "연속 실업수당 청구건수"),
    ("Unemployment Rate",               "실업률"),
    ("U6 Unemployment",                 "광의 실업률 (U6)"),
    ("Participation Rate",              "경제활동참가율"),
    ("Average Hourly Earnings",         "평균 시간당 임금"),
    ("Nonfarm Productivity",            "비농업 생산성"),
    ("Unit Labor Costs",                "단위 노동비용"),
    # 물가
    ("Core CPI",                        "근원 소비자물가지수 (Core CPI)"),
    ("CPI",                             "소비자물가지수 (CPI)"),
    ("Core PPI",                        "근원 생산자물가지수 (Core PPI)"),
    ("PPI",                             "생산자물가지수 (PPI)"),
    ("PCE",                             "개인소비지출 물가 (PCE)"),
    # 성장
    ("GDP",                             "국내총생산 (GDP)"),
    ("Atlanta Fed GDPNow",              "애틀랜타 연은 GDP 실시간 추정"),
    # 소비
    ("Retail Sales",                    "소매판매"),
    ("Consumer Confidence",             "소비자신뢰지수"),
    ("Michigan Consumer Sentiment",     "미시간대 소비자심리지수"),
    ("Consumer Credit",                 "소비자 신용"),
    # 제조·서비스 PMI
    ("ISM Manufacturing PMI",          "ISM 제조업 경기지수 (PMI)"),
    ("ISM Manufacturing Prices",        "ISM 제조업 가격지수"),
    ("ISM Manufacturing Employment",    "ISM 제조업 고용지수"),
    ("ISM Non-Manufacturing PMI",       "ISM 서비스업 경기지수 (PMI)"),
    ("ISM Non-Manufacturing Prices",    "ISM 서비스업 가격지수"),
    ("ISM Non-Manufacturing Employment","ISM 서비스업 고용지수"),
    ("S&P Global Manufacturing PMI",    "S&P 글로벌 제조업 PMI"),
    ("S&P Global Services PMI",         "S&P 글로벌 서비스업 PMI"),
    ("S&P Global Composite PMI",        "S&P 글로벌 종합 PMI"),
    # 주택
    ("Housing Starts",                  "주택 착공건수"),
    ("Building Permits",                "건축 허가건수"),
    ("Existing Home Sales",             "기존 주택 판매"),
    ("New Home Sales",                  "신규 주택 판매"),
    ("Pending Home Sales",              "주택 매매 계약 건수"),
    # 무역·생산
    ("Trade Balance",                   "무역수지"),
    ("Current Account",                 "경상수지"),
    ("Factory Orders",                  "공장 주문"),
    ("Durable Goods Orders",            "내구재 주문"),
    ("Industrial Production",           "산업생산"),
    ("Construction Spending",           "건설 지출"),
    # 연준·통화정책
    ("Fed Chair Powell Speaks",         "파월 연준 의장 발언 🔔"),
    ("Fed Chair",                       "연준 의장 발언 🔔"),
    ("FOMC Meeting",                    "FOMC 회의 (금리 결정) 🔔"),
    ("FOMC Minutes",                    "FOMC 의사록 공개"),
    ("FOMC Member",                     "연준 위원 발언"),
    ("Fed Vice Chair",                  "연준 부의장 발언"),
    ("Fed ",                            "연준 인사 발언"),
    ("Beige Book",                      "베이지북 (연준 경기보고서)"),
    # 에너지
    ("Crude Oil Inventories",           "원유 재고"),
    ("Cushing Crude Oil",               "쿠싱 원유 재고"),
    ("Baker Hughes Oil Rig",            "베이커휴즈 원유 시추 리그수"),
    ("Baker Hughes Total Rig",          "베이커휜즈 총 시추 리그수"),
    # CFTC 포지션
    ("CFTC Crude Oil",                  "CFTC 원유 투기 포지션"),
    ("CFTC Gold",                       "CFTC 금 투기 포지션"),
    ("CFTC Nasdaq",                     "CFTC 나스닥 투기 포지션"),
    ("CFTC S&P 500",                    "CFTC S&P500 투기 포지션"),
    ("CFTC",                            "CFTC 포지션"),
]


def translate_event(name: str) -> str:
    """이벤트 영문명 → 한국어 번역. 매칭 없으면 원문 반환."""
    for keyword, korean in EVENT_TRANSLATIONS:
        if keyword.lower() in name.lower():
            # 기간 정보 추출 (May), (Q1) 등
            suffix = ""
            for token in name.replace("(", "").replace(")", "").split():
                if token in ("Jan","Feb","Mar","Apr","May","Jun",
                             "Jul","Aug","Sep","Oct","Nov","Dec"):
                    months = {"Jan":"1월","Feb":"2월","Mar":"3월","Apr":"4월",
                              "May":"5월","Jun":"6월","Jul":"7월","Aug":"8월",
                              "Sep":"9월","Oct":"10월","Nov":"11월","Dec":"12월"}
                    suffix = f" ({months[token]})"
                    break
                if token.startswith("Q") and token[1:].isdigit():
                    suffix = f" ({token})"
                    break
            return korean + suffix
    return name


def fetch_calendar(date_from: str, date_to: str) -> str:
    """Investing.com 경제 캘린더 HTML 반환."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                      "Chrome/120.0.0.0 Safari/537.36",
        "X-Requested-With": "XMLHttpRequest",
        "Referer": "https://www.investing.com/economic-calendar/",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    data = {
        "country[]": ["5", "11"],    # 5=US, 11=KR
        "importance[]": ["2", "3"],  # 2=medium, 3=high
        "dateFrom": date_from,
        "dateTo": date_to,
        "timeZone": "18",            # Asia/Seoul (UTC+9)
        "timeFilter": "timeRemain",
        "currentTab": "custom",
        "submitFilters": "1",
        "limit_from": "0",
    }
    r = requests.post(
        "https://www.investing.com/economic-calendar/Service/getCalendarFilteredData",
        headers=headers,
        data=data,
        timeout=20,
    )
    r.raise_for_status()
    return r.json()["data"]


def parse_events(html: str) -> dict[str, list[dict]]:
    """HTML 파싱 → {날짜: [이벤트, ...]} 반환."""
    soup = BeautifulSoup(html, "lxml")
    result: dict[str, list[dict]] = {}
    current_day = None

    for row in soup.find_all("tr"):
        # 날짜 헤더
        day_td = row.find("td", class_="theDay")
        if day_td:
            current_day = day_td.text.strip()
            result[current_day] = []
            continue

        if current_day is None:
            continue

        # 이벤트 행
        event_td = row.find("td", class_="event")
        if not event_td:
            continue

        time_td = row.find("td", class_="time")
        flag_td = row.find("td", class_="flagCur")
        imp_td = row.find("td", class_="sentiment")

        time_str = time_td.text.strip() if time_td else ""
        currency = flag_td.text.strip() if flag_td else ""
        event_name = event_td.text.strip()

        stars = 0
        if imp_td:
            stars = len(imp_td.find_all("i", class_="grayFullBullishIcon"))

        if stars < IMPORTANCE_MIN:
            continue
        if currency not in ("USD", "KRW"):
            continue

        result[current_day].append({
            "time": time_str,
            "currency": currency,
            "stars": stars,
            "event": event_name,
        })

    # 이벤트 없는 날 제거
    return {d: evts for d, evts in result.items() if evts}


def format_message(events_by_day: dict[str, list[dict]], week_str: str) -> str:
    """텔레그램 형식으로 포맷."""
    lines = [f"📅 *이번 주 경제 캘린더*", week_str, ""]

    for day_en, events in events_by_day.items():
        # "Monday, June 1, 2026" → "월 6/1"
        parts = day_en.split(",")
        day_name = DAY_KO.get(parts[0].strip(), parts[0].strip())
        date_part = parts[1].strip() if len(parts) > 1 else ""
        try:
            rest = ",".join(parts[1:]).strip()  # "June 1, 2026"
            dt = datetime.strptime(rest, "%B %d, %Y")
            date_label = f"{day_name} {dt.month}/{dt.day}"
        except Exception:
            date_label = day_name

        lines.append(f"━━━━━━━━━━━━━━━━━━")
        lines.append(f"*{date_label}*")

        for e in events:
            star_str = "★" * e["stars"]
            emoji = COUNTRY_EMOJI.get(e["currency"], "")
            time_str = e["time"] if e["time"] else "종일"
            korean = translate_event(e["event"])
            lines.append(f"{emoji} {time_str}  {star_str}  {korean}")

    if not events_by_day:
        lines.append("이번 주 주요 일정 없음")

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append("🇺🇸=미국  🇰🇷=한국  ★★=중요  ★★★=매우중요")

    return "\n".join(lines)


def send_to_all(text: str, token: str, chat_ids: list[str]) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok = True
    for cid in chat_ids:
        r = requests.post(url, data={
            "chat_id": cid,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": "true",
        })
        if not r.ok:
            r = requests.post(url, data={
                "chat_id": cid,
                "text": text,
                "disable_web_page_preview": "true",
            })
        if not r.ok:
            print(f"❌ {cid} 전송 실패: {r.text}", file=sys.stderr)
            ok = False
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-send", action="store_true")
    args = parser.parse_args()

    now = datetime.now(KST)
    monday = now - timedelta(days=now.weekday())
    sunday = monday + timedelta(days=6)
    date_from = monday.strftime("%Y-%m-%d")
    date_to = sunday.strftime("%Y-%m-%d")
    week_str = f"{monday.strftime('%Y.%m.%d')} ~ {sunday.strftime('%m.%d')}"

    print(f"📅 경제 캘린더 수집 중... ({week_str})")

    try:
        html = fetch_calendar(date_from, date_to)
    except Exception as e:
        print(f"❌ 캘린더 수집 실패: {e}", file=sys.stderr)
        sys.exit(1)

    events_by_day = parse_events(html)
    total = sum(len(v) for v in events_by_day.items())
    print(f"   {len(events_by_day)}일, {sum(len(v) for v in events_by_day.values())}개 이벤트 수집")

    message = format_message(events_by_day, week_str)

    if args.no_send:
        print("\n--- 캘린더 내용 ---")
        print(message)
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]
    if not token or not chat_ids:
        print("⚠️  TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 없음")
        sys.exit(1)

    print("📤 텔레그램 전송 중...")
    if send_to_all(message, token, chat_ids):
        print("✅ 경제 캘린더 전송 완료")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
