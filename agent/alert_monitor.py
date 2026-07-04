"""
RSI·가격·급등락 알림 모니터 — 조건 충족 시 텔레그램 즉시 알림.

watchlist.json 에서 감시 종목·조건 로드:
  symbol            : 종목코드 (005930, AAPL, BTC-USD 등)
  market            : KOSPI | KOSDAQ | NASDAQ | NYSE | CRYPTO
  name              : 표시 이름 (옵션)
  rsi_low           : RSI 이 값 이하면 알림
  rsi_high          : RSI 이 값 이상이면 알림
  price_low         : 현재가 이 값 이하면 알림
  price_high        : 현재가 이 값 이상이면 알림
  change_pct_alert  : 등락률 절댓값이 이 값 이상이면 알림 (예: 5.0 → ±5%)

alert_state.json 에 마지막 알림 시각 저장 → 같은 조건 재알림 방지
  - RSI·가격 조건: 24시간 쿨다운
  - 급등락 조건: 4시간 쿨다운 (빠른 시장 반영)

실행:
  .venv/bin/python alert_monitor.py          # 1회 체크
  .venv/bin/python alert_monitor.py --test   # 조건 무시하고 모든 종목 상태 출력
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytz
import requests

ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

BASE_URL = "http://localhost:8001/api/v1"
KST = pytz.timezone("Asia/Seoul")
WATCHLIST_PATH = Path(__file__).parent / "watchlist.json"
STATE_PATH = Path(__file__).parent / "alert_state.json"
COOLDOWN_HOURS = 24
COOLDOWN_SURGE_HOURS = 4  # 급등락 알림 쿨다운

# 급등락 자동 감시 목록 (watchlist.json 에 없어도 항상 체크)
# 국내 급등락은 시총 100위 배치(매시간 다이제스트)로만 발송하므로
# 여기엔 해외 자산만 둔다. (국내 지수·개별 종목 개별 surge 비활성)
_AUTO_SURGE = [
    {"symbol": "BTC-USD", "market": "NASDAQ", "name": "비트코인", "change_pct_alert": 5.0},
    {"symbol": "ETH-USD", "market": "NASDAQ", "name": "이더리움", "change_pct_alert": 6.0},
    {"symbol": "^GSPC",   "market": "NASDAQ", "name": "S&P500",  "change_pct_alert": 2.0},
    {"symbol": "^IXIC",   "market": "NASDAQ", "name": "NASDAQ",  "change_pct_alert": 2.5},
]


def load_watchlist() -> list[dict]:
    if not WATCHLIST_PATH.exists():
        print(f"⚠️  {WATCHLIST_PATH} 없음 — watchlist.json 을 만들어주세요.", file=sys.stderr)
        return []
    return json.loads(WATCHLIST_PATH.read_text())


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def is_cooled_down(state: dict, key: str, hours: int = COOLDOWN_HOURS) -> bool:
    """마지막 알림으로부터 hours 경과 여부."""
    last = state.get(key)
    if not last:
        return True
    last_dt = datetime.fromisoformat(last)
    return datetime.now(KST) - last_dt >= timedelta(hours=hours)


def mark_alerted(state: dict, key: str) -> None:
    state[key] = datetime.now(KST).isoformat()


def surge_band(change_pct: float) -> int:
    """등락률을 ±1% 단위 구간으로 변환. 방향(부호) + 정수 밴드가 달라지면 재알림."""
    if change_pct >= 0:
        return int(change_pct)
    return -int(abs(change_pct))


def should_surge_alert(state: dict, key: str, change_pct: float) -> bool:
    """이전 알림 구간과 달라졌을 때만 True."""
    band_key = f"{key}_band"
    last_band = state.get(band_key)
    current_band = surge_band(change_pct)
    return last_band is None or last_band != current_band


def mark_surge_alerted(state: dict, key: str, change_pct: float) -> None:
    """알림 발송 후 현재 구간과 시각 저장."""
    state[f"{key}_band"] = surge_band(change_pct)
    state[key] = datetime.now(KST).isoformat()


def get_stock_data(symbol: str, market: str) -> dict | None:
    try:
        r = requests.get(
            f"{BASE_URL}/stock/detail/{symbol}",
            params={"market": market, "period": "3mo", "interval": "1d"},
            timeout=20,
        )
        d = r.json()
        if "error" in d:
            return None
        return d
    except Exception as e:
        print(f"  ⚠️  {symbol} 조회 실패: {e}", file=sys.stderr)
        return None


def send_telegram(text: str, token: str, chat_ids: list[str]) -> None:
    url_tpl = "https://api.telegram.org/bot{}/sendMessage"
    for cid in chat_ids:
        r = requests.post(url_tpl.format(token), data={
            "chat_id": cid,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": "true",
        })
        if not r.ok:
            requests.post(url_tpl.format(token), data={
                "chat_id": cid,
                "text": text,
                "disable_web_page_preview": "true",
            })


def _price_str(symbol: str, market: str, price: float) -> str:
    """지수(^ 시작)는 단순 숫자, 해외는 $, 국내는 원."""
    if symbol.startswith("^"):
        return f"{price:,.2f}"
    if market in ("NASDAQ", "NYSE"):
        return f"${price:,.2f}"
    return f"{price:,.0f}원"


def build_alert_message(item: dict, data: dict, triggered: list[str]) -> str:
    name = item.get("name", item["symbol"])
    symbol = item["symbol"]
    market = item["market"]
    price = data.get("current_price")
    change = data.get("change_percent", 0)
    rsi = data.get("rsi")

    price_str = _price_str(symbol, market, price) if price is not None else "—"
    arrow = "🚀" if change >= 3 else ("📈" if change >= 0 else ("💥" if change <= -3 else "📉"))
    rsi_str = f"RSI {rsi:.1f}" if rsi else "RSI —"

    cond_lines = "\n".join(f"  • {c}" for c in triggered)
    return (
        f"{arrow} *{name}* ({symbol})\n"
        f"💰 {price_str}  {change:+.2f}%\n"
        f"📊 {rsi_str}\n"
        f"\n"
        f"조건 충족:\n{cond_lines}"
    )


def build_surge_message(item: dict, data: dict, change: float) -> str:
    name = item.get("name", item["symbol"])
    symbol = item["symbol"]
    market = item["market"]
    price = data.get("current_price")
    rsi = data.get("rsi")
    price_str = _price_str(symbol, market, price) if price is not None else "—"
    direction = "급등" if change > 0 else "급락"
    emoji = "🚀" if change > 0 else "💥"
    rsi_str = f"  RSI {rsi:.1f}" if rsi else ""
    return (
        f"{emoji} *{name} {direction}* ({change:+.1f}%)\n"
        f"💰 {price_str}{rsi_str}\n"
        f"📌 오늘 기준 {abs(change):.1f}% {direction} 감지"
    )


def _is_kr_asset(symbol: str, market: str) -> bool:
    return market in ("KOSPI", "KOSDAQ") or symbol.startswith("^KS") or symbol.startswith("^KQ")


def _data_as_of(data: dict) -> str | None:
    """시세 최신 봉의 날짜(YYYY-MM-DD)."""
    cd = data.get("chart_data") or []
    if cd:
        return (cd[-1].get("date") or "")[:10]
    return None


def check_item(item: dict, state: dict, token: str, chat_ids: list[str], test_mode: bool) -> None:
    symbol = item["symbol"]
    market = item["market"]
    name = item.get("name", symbol)

    data = get_stock_data(symbol, market)
    if not data:
        return

    price = data.get("current_price")
    rsi = data.get("rsi")
    change = data.get("change_percent", 0) or 0
    currency = "USD" if market in ("NASDAQ", "NYSE") else "KRW"
    price_str = f"${price:,.2f}" if currency == "USD" else f"{price:,.0f}원"

    rsi_disp = f", RSI {rsi:.1f}" if rsi else ""
    print(f"  {name} ({symbol}): {price_str} {change:+.2f}%{rsi_disp}")

    if test_mode:
        return

    # ── 급등락 알림 (해외 자산만 — 국내는 시총 100위 배치로 일괄 처리) ──
    surge_threshold = item.get("change_pct_alert")
    if surge_threshold and price is not None and not _is_kr_asset(symbol, market):
        key_surge = f"{symbol}_surge"
        if abs(change) >= surge_threshold and should_surge_alert(state, key_surge, change):
            msg = build_surge_message(item, data, change)
            send_telegram(msg, token, chat_ids)
            mark_surge_alerted(state, key_surge, change)
            direction = "급등" if change > 0 else "급락"
            print(f"  🚨 급등락 알림: {name} {change:+.1f}% {direction}")

    # ── RSI·목표가 알림 ──────────────────────────────────
    triggered = []

    if rsi is not None:
        rsi_low = item.get("rsi_low")
        rsi_high = item.get("rsi_high")
        if rsi_low and rsi <= rsi_low and is_cooled_down(state, f"{symbol}_rsi_low"):
            triggered.append(f"RSI {rsi:.1f} ≤ {rsi_low} (과매도 진입)")
            mark_alerted(state, f"{symbol}_rsi_low")
        if rsi_high and rsi >= rsi_high and is_cooled_down(state, f"{symbol}_rsi_high"):
            triggered.append(f"RSI {rsi:.1f} ≥ {rsi_high} (과매수 경고)")
            mark_alerted(state, f"{symbol}_rsi_high")

    if price is not None:
        price_low = item.get("price_low")
        price_high = item.get("price_high")
        if price_low and price <= price_low and is_cooled_down(state, f"{symbol}_price_low"):
            triggered.append(f"현재가 {price_str} ≤ 목표가 {price_low:,}")
            mark_alerted(state, f"{symbol}_price_low")
        if price_high and price >= price_high and is_cooled_down(state, f"{symbol}_price_high"):
            triggered.append(f"현재가 {price_str} ≥ 목표가 {price_high:,}")
            mark_alerted(state, f"{symbol}_price_high")

    if triggered:
        msg = build_alert_message(item, data, triggered)
        send_telegram(msg, token, chat_ids)
        print(f"  🔔 알림 전송: {name} — {', '.join(triggered)}")


def is_kr_market_hours() -> bool:
    """현재 KST 평일 08:00~18:00 사이인지 확인 (주말 제외)."""
    now = datetime.now(KST)
    if now.weekday() >= 5:   # 5=토, 6=일
        return False
    return 8 <= now.hour < 18


def _fetch_headlines(codes: list[str]) -> dict[str, str]:
    """종목코드별 최신 뉴스 헤드라인 1건 조회 (네이버 금융, 백엔드 배치 프록시)."""
    if not codes:
        return {}
    try:
        r = requests.get(
            f"{BASE_URL}/stocks/news-headlines",
            params={"codes": ",".join(codes[:40]), "limit": 1},
            timeout=90,
        )
        raw = r.json().get("headlines", {})
    except Exception as e:
        print(f"  ⚠️  뉴스 헤드라인 조회 실패 (헤드라인 없이 발송): {e}", file=sys.stderr)
        return {}
    out = {}
    for code, items in raw.items():
        if items and items[0].get("title"):
            # 텔레그램 Markdown 파싱 깨지는 문자 제거 + 모바일 한 줄 길이 제한
            title = items[0]["title"].replace("*", "").replace("_", "").replace("[", "(").replace("]", ")").replace("`", "")
            out[code] = title[:44] + ("…" if len(title) > 44 else "")
    return out


def check_top_kr_surge(state: dict, token: str, chat_ids: list[str], closing: bool = False) -> None:
    """시총 100위 국내 종목 급등락 다이제스트. closing=True면 종가 기준 라벨."""
    threshold = 3.0  # ±3% 이상
    try:
        r = requests.get(
            f"{BASE_URL}/stocks/top-kr-change",
            params={"limit": 100, "change_threshold": threshold},
            timeout=60,
        )
        data = r.json()
    except Exception as e:
        print(f"  ⚠️  시총 100위 조회 실패: {e}", file=sys.stderr)
        return

    # 시세 기준일이 '오늘'이 아니면(장 시작 전·휴장일) 전날 데이터이므로 건너뜀
    as_of = data.get("as_of")
    today = datetime.now(KST).strftime("%Y-%m-%d")
    if as_of != today:
        print(f"  ⏭️  시총 100위 스킵 — 시세 기준일 {as_of} ≠ 오늘 {today} (전날/휴장 데이터)")
        return

    stocks = sorted(data.get("stocks", []), key=lambda s: s["change_pct"], reverse=True)

    # 매시간 다이제스트: 전일 종가 대비 ±3% 발생 종목 전체를 정리해 발송 (구간 dedup 없음)
    if not stocks:
        print(f"  📊 시총 100위 ±{threshold:.0f}% 해당 종목 없음 — 발송 건너뜀")
        return

    up_cnt = sum(1 for s in stocks if s["change_pct"] > 0)
    down_cnt = len(stocks) - up_cnt
    now_hm = datetime.now(KST).strftime("%H:%M")

    # 지수 등락률 한 줄 (별도 푸시 없이 헤더에 포함)
    idx_parts = []
    for sym, mkt, label in (("^KS11", "KOSPI", "KOSPI"), ("^KQ11", "KOSDAQ", "KOSDAQ")):
        idata = get_stock_data(sym, mkt)
        if idata and idata.get("change_percent") is not None:
            c = idata["change_percent"]
            idx_parts.append(f"{label} {'▲' if c >= 0 else '▼'}{abs(c):.2f}%")
    idx_line = ("📈 " + "  ·  ".join(idx_parts) + "\n") if idx_parts else ""

    basis = "종가 기준" if closing else "전일 종가 대비"
    tag = " · 🔔 장마감" if closing else ""
    header = (
        f"📊 *시총 100위 급등락* ({basis} ±{threshold:.0f}%)\n"
        f"{idx_line}"
        f"🕐 {now_hm} 기준{tag} · 🚀 급등 {up_cnt} · 💥 급락 {down_cnt}\n"
        f"━━━━━━━━━━━━━━"
    )

    # 장마감 다이제스트에만 종목별 최신 뉴스 헤드라인 한 줄 첨부 (하루 1회라 부하 적음)
    headlines: dict[str, str] = {}
    if closing:
        headlines = _fetch_headlines([s["symbol"] for s in stocks])

    lines = []
    for s in stocks:
        lines.append(
            f"{'🚀' if s['change_pct'] > 0 else '💥'} {s['name']}  {s['price']:,.0f}원  {s['change_pct']:+.1f}%"
        )
        title = headlines.get(s["symbol"])
        if title:
            lines.append(f"   └ {title}")
    # 헤드라인 포함 시 4096자 초과 가능 → 줄 단위 분할 전송
    MAX = 3800
    chunk, size = [header], len(header)
    for ln in lines:
        if size + len(ln) + 1 > MAX:
            send_telegram("\n".join(chunk), token, chat_ids)
            chunk, size = [ln], len(ln)
        else:
            chunk.append(ln)
            size += len(ln) + 1
    if chunk:
        send_telegram("\n".join(chunk), token, chat_ids)
    print(f"  📤 시총 100위 다이제스트 발송: {len(stocks)}건 ({now_hm})")


def check_all(test_mode: bool = False) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]

    if not token or not chat_ids:
        print("❌ TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 미설정", file=sys.stderr)
        sys.exit(1)

    watchlist = load_watchlist()
    state = load_state()
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M")

    # 날짜가 바뀌면 급등락 밴드 초기화 (전날 등락률이 오늘에 이어지면 안 됨)
    today = datetime.now(KST).strftime("%Y-%m-%d")
    if state.get("_last_date") != today:
        band_keys = [k for k in state if k.endswith("_band")]
        for k in band_keys:
            del state[k]
        state["_last_date"] = today
        print(f"  🔄 날짜 변경 감지 — 급등락 밴드 초기화 ({len(band_keys)}개)")

    # 자동 급등락 감시 목록 (watchlist 중복 제외)
    watchlist_symbols = {item["symbol"] for item in watchlist}
    auto_items = [i for i in _AUTO_SURGE if i["symbol"] not in watchlist_symbols]
    all_items = watchlist + auto_items

    print(f"🔍 알림 모니터 실행 ({now_str}) — 관심종목 {len(watchlist)}개 + 자동감시 {len(auto_items)}개")

    if not all_items:
        print("⚠️  감시 종목 없음")
        return

    # 해외(미국·크립토) 급등락 + RSI·목표가 알림. 국내 시총100위 다이제스트는
    # 별도 스케줄(--kr-surge, 09~15시 매시간 + 15:30 종가)로 분리됨.
    for item in all_items:
        check_item(item, state, token, chat_ids, test_mode)

    save_state(state)
    print("✅ 완료")


def run_kr_surge(closing: bool = False) -> None:
    """국내 시총 100위 급등락 다이제스트만 발송 (전용 스케줄용)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    raw_ids = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in raw_ids.split(",") if c.strip()]
    if not token or not chat_ids:
        print("❌ TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 미설정", file=sys.stderr)
        sys.exit(1)
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M")
    print(f"📊 국내 시총100위 급등락 {'(종가)' if closing else '(장중)'} 실행 ({now_str})")
    state = load_state()
    check_top_kr_surge(state, token, chat_ids, closing=closing)
    save_state(state)
    print("✅ 완료")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="조건 무시, 현재 상태만 출력")
    parser.add_argument("--kr-surge", action="store_true", help="국내 시총100위 급등락 다이제스트만 발송")
    parser.add_argument("--close", action="store_true", help="종가 기준(장마감) 라벨로 발송")
    args = parser.parse_args()
    if args.kr_surge:
        run_kr_surge(closing=args.close)
    else:
        check_all(test_mode=args.test)


if __name__ == "__main__":
    main()
