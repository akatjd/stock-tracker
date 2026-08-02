"""
개별 종목 심층 분석 블로그 생성 — 기술적·기본적·뉴스·전망 종합 + 기술적 차트 이미지.

데이터는 백엔드(8001)에서 미리 받아 프롬프트에 넣는다(도구 호출 hang 방지).
차트 PNG 는 백엔드 /stock/chart 에서 생성.

실행:
  .venv/bin/python stock_analysis.py AAPL              # 분석 + 브리핑봇 전송
  .venv/bin/python stock_analysis.py 005930 --no-send  # 파일만 저장
  .venv/bin/python stock_analysis.py BTC

텔레그램: /분석 <종목>  (telegram_bot.py 가 호출)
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
from claude_agent import (build_options, check_generation_text, GenerationError, UsageLimitError,
                          usage_limit_active, report_usage_limit, generation_lock)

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
BLOG_DIR = Path(__file__).parent / "blog_drafts_analysis"
BLOG_DIR.mkdir(exist_ok=True)

# yfinance 변환이 필요한 크립토 티커
_CRYPTO_TICKERS = {
    "BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "AVAX", "DOGE", "DOT", "LINK",
    "UNI", "MATIC", "LTC", "BCH", "TRX", "TON", "NEAR", "APT", "SUI", "ATOM",
    "AAVE", "ARB", "OP", "SHIB", "PEPE", "XLM", "ICP", "FIL", "HBAR", "XMR",
}


# ─── 종목 해석 ─────────────────────────────────────────────

def resolve_symbol(query: str) -> dict | None:
    """입력 → {symbol, name, market(백엔드용), kind(kr|us|crypto), currency}."""
    q = query.strip()
    qu = q.upper()

    # 크립토
    base = qu[:-4] if qu.endswith("-USD") else qu
    if base in _CRYPTO_TICKERS or qu.endswith("-USD"):
        return {"symbol": f"{base}-USD", "name": f"{base}", "market": "CRYPTO",
                "kind": "crypto", "currency": "$"}

    # 백엔드 검색 (코드/티커/한글명)
    try:
        r = requests.get(f"{BASE_URL}/stock/search", params={"query": q, "limit": 5}, timeout=15)
        results = r.json().get("results", [])
    except Exception:
        results = []

    if results:
        top = results[0]
        mkt = top.get("market", "")
        if mkt in ("KOSPI", "KOSDAQ"):
            return {"symbol": top["symbol"], "name": top["name"], "market": mkt,
                    "kind": "kr", "currency": "원"}
        # US / NYSE / NASDAQ
        return {"symbol": top["symbol"], "name": top["name"], "market": "NASDAQ",
                "kind": "us", "currency": "$"}

    # 폴백: 영문 티커로 간주 → 미국
    if qu.isalpha():
        return {"symbol": qu, "name": qu, "market": "NASDAQ", "kind": "us", "currency": "$"}
    return None


# ─── 데이터 수집 ───────────────────────────────────────────

def fetch_detail(symbol: str, market: str,
                 period: str = "6mo", interval: str = "1d") -> dict | None:
    try:
        r = requests.get(f"{BASE_URL}/stock/detail/{symbol}",
                         params={"market": market, "period": period, "interval": interval},
                         timeout=30)
        d = r.json()
        return None if "error" in d else d
    except Exception as e:
        print(f"  ⚠️ detail 조회 실패: {e}", file=sys.stderr)
        return None


def fetch_longterm_series(symbol: str, market: str) -> list[tuple]:
    """5년(없으면 최대) 주봉 종가 → [(date, close), ...]."""
    d = fetch_detail(symbol, market, "5y", "1wk")
    if not d:
        return []
    return [(r.get("date"), r.get("close")) for r in (d.get("chart_data") or [])
            if r.get("close") is not None]


def fetch_chart(symbol: str, market: str, out_path: Path) -> Path | None:
    try:
        # 일/주/월봉 통합 차트 (multi 기본)
        r = requests.get(f"{BASE_URL}/stock/chart/{symbol}",
                         params={"market": market, "timeframes": "multi"},
                         timeout=150)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            out_path.write_bytes(r.content)
            return out_path
        print(f"  ⚠️ 차트 응답 이상: {r.status_code}", file=sys.stderr)
    except Exception as e:
        print(f"  ⚠️ 차트 조회 실패: {e}", file=sys.stderr)
    return None


def _tf_trend(symbol: str, market: str, period: str, interval: str) -> str | None:
    """주봉/월봉 추세 한 줄 요약 (가격 vs MA20/MA60, RSI)."""
    try:
        r = requests.get(f"{BASE_URL}/stock/detail/{symbol}",
                         params={"market": market, "period": period, "interval": interval},
                         timeout=30)
        d = r.json()
        if "error" in d:
            return None
    except Exception:
        return None
    price = d.get("current_price")
    ma = d.get("moving_averages") or {}
    rsi = d.get("rsi")
    if not price:
        return None
    ma20, ma60 = ma.get("ma20"), ma.get("ma60")
    if ma20 and ma60:
        if price > ma20 > ma60:
            trend = "정배열 상승추세"
        elif price < ma20 < ma60:
            trend = "역배열 하락추세"
        else:
            trend = "혼조/전환 구간"
    elif ma20:
        trend = "MA20 상회" if price > ma20 else "MA20 하회"
    else:
        trend = "추세 판단 데이터 부족"
    rsi_str = f", RSI {rsi:.0f}" if rsi else ""
    return f"{trend}{rsi_str}"


def _last_valid(chart_data: list, key: str):
    for row in reversed(chart_data):
        v = row.get(key)
        if v is not None:
            return v
    return None


def _adv_indicators(cd: list) -> dict:
    """일목균형표·매물대(POC)·추세채널(빗각) 계산. 순수 파이썬."""
    import statistics
    highs = [r["high"] for r in cd]
    lows = [r["low"] for r in cd]
    closes = [r["close"] for r in cd]
    vols = [r.get("volume") or 0 for r in cd]
    n = len(cd)
    out: dict = {}

    def hh(k, end): return max(highs[end - k:end])
    def ll(k, end): return min(lows[end - k:end])

    # 일목균형표
    if n >= 52:
        tenkan = (hh(9, n) + ll(9, n)) / 2
        kijun = (hh(26, n) + ll(26, n)) / 2
        out["tenkan"] = tenkan
        out["kijun"] = kijun
        out["span_a"] = (tenkan + kijun) / 2
        out["span_b"] = (hh(52, n) + ll(52, n)) / 2
        if n >= 78:   # 현재 시점 구름 (26봉 전 산출)
            e = n - 26
            ca = ((hh(9, e) + ll(9, e)) / 2 + (hh(26, e) + ll(26, e)) / 2) / 2
            cb = (hh(52, e) + ll(52, e)) / 2
            out["cloud_top"] = max(ca, cb)
            out["cloud_bottom"] = min(ca, cb)

    # 매물대 POC
    if n >= 20 and max(vols) > 0:
        lo, hi = min(lows), max(highs)
        bins = 20
        if hi > lo:
            width = (hi - lo) / bins
            agg = [0.0] * bins
            for r in cd:
                tp = (r["high"] + r["low"] + r["close"]) / 3
                bi = min(int((tp - lo) / width), bins - 1)
                agg[bi] += r.get("volume") or 0
            out["poc"] = lo + (agg.index(max(agg)) + 0.5) * width

    # 추세 채널 (선형회귀, 빗각)
    L = min(60, n)
    if L >= 10:
        ys = closes[-L:]
        xs = list(range(L))
        mx, my = sum(xs) / L, sum(ys) / L
        den = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0
        out["slope_pct"] = (slope / my * 100) if my else 0
        out["trend_dir"] = "상승" if slope > 0 else ("하락" if slope < 0 else "횡보")
        resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
        sd = statistics.pstdev(resid) if len(resid) > 1 else 0
        if sd > 0:
            z = (ys[-1] - (my + slope * (xs[-1] - mx))) / sd
            out["channel_pos"] = "상단" if z > 0.7 else ("하단" if z < -0.7 else "중단")
    return out


def _daily_trend(detail: dict) -> str:
    ma = detail.get("moving_averages") or {}
    pc = detail.get("current_price")
    ma20, ma60 = ma.get("ma20"), ma.get("ma60")
    if ma20 and ma60 and pc:
        if pc > ma20 > ma60:
            return "정배열 상승추세"
        if pc < ma20 < ma60:
            return "역배열 하락추세"
        return "혼조/전환 구간"
    return "추세 판단 데이터 부족"


def build_context(detail: dict, info: dict, adv: dict, tf: dict) -> str:
    cur = info["currency"]
    is_kr = info["kind"] == "kr"

    def price(v):
        if v is None:
            return "—"
        return f"{v:,.0f}원" if is_kr else f"${v:,.2f}"

    lines = []
    lines.append(f"[기본 정보]")
    lines.append(f"종목: {detail.get('name')} ({detail.get('symbol')}) / 시장: {info['market']}")
    lines.append(f"현재가: {price(detail.get('current_price'))} ({detail.get('change_percent', 0):+.2f}%)")
    lines.append(f"52주 최고/최저: {price(detail.get('high_52w'))} / {price(detail.get('low_52w'))}")
    if detail.get("market_cap"):
        lines.append(f"시가총액(raw): {detail.get('market_cap')}")

    lines.append(f"\n[기술적 지표]")
    lines.append(f"RSI(14): {detail.get('rsi')}")
    ma = detail.get("moving_averages") or {}
    lines.append(f"이동평균 — MA5 {price(ma.get('ma5'))} / MA20 {price(ma.get('ma20'))} / "
                 f"MA60 {price(ma.get('ma60'))} / MA120 {price(ma.get('ma120'))}")
    sr = detail.get("support_resistance") or {}
    res = ", ".join(price(x) for x in (sr.get("resistance") or []))
    sup = ", ".join(price(x) for x in (sr.get("support") or []))
    lines.append(f"저항선: {res or '—'} / 지지선: {sup or '—'}")

    cd = detail.get("chart_data") or []
    if cd:
        macd = _last_valid(cd, "macd")
        sig = _last_valid(cd, "macd_signal")
        hist = _last_valid(cd, "macd_histogram")
        if macd is not None:
            cross = "골든크로스(매수)" if (hist or 0) > 0 else "데드크로스(매도)"
            lines.append(f"MACD: {macd:.2f} / Signal: {sig:.2f} / Hist: {hist:.2f} → {cross}")
        bbu = _last_valid(cd, "bb_upper")
        bbl = _last_valid(cd, "bb_lower")
        close = detail.get("current_price")
        if bbu and bbl and close:
            if close >= bbu:
                pos = "상단 돌파(과열)"
            elif close <= bbl:
                pos = "하단 이탈(과매도)"
            else:
                pos = "밴드 내 중립"
            lines.append(f"볼린저밴드: 상단 {price(bbu)} / 하단 {price(bbl)} → 현재가 {pos}")
        # 거래량 추세
        vols = [r.get("volume") for r in cd if r.get("volume")]
        if len(vols) >= 20:
            recent = sum(vols[-5:]) / 5
            avg = sum(vols[-20:]) / 20
            ratio = recent / avg if avg else 1
            lines.append(f"거래량: 최근5일 평균이 20일 평균의 {ratio:.1f}배")

        # 일목균형표 · 매물대 · 추세채널(빗각)
        if adv:
            lines.append(f"\n[일목균형표 · 매물대 · 추세채널]")
            if "tenkan" in adv:
                arr = "정배열(단기강세)" if adv["tenkan"] >= adv["kijun"] else "역배열(단기약세)"
                lines.append(f"일목 전환선 {price(adv['tenkan'])} / 기준선 {price(adv['kijun'])} → {arr}")
                close = detail.get("current_price")
                if close and "cloud_top" in adv:
                    if close > adv["cloud_top"]:
                        cl = "구름 위(강세)"
                    elif close < adv["cloud_bottom"]:
                        cl = "구름 아래(약세)"
                    else:
                        cl = "구름 안(방향성 모호)"
                    lines.append(f"현재 일목 구름: {price(adv['cloud_bottom'])}~{price(adv['cloud_top'])} → 현재가 {cl}")
                future = "양운(상승 우호)" if adv["span_a"] >= adv["span_b"] else "음운(하락 우호)"
                lines.append(f"선행스팬A {price(adv['span_a'])} / B {price(adv['span_b'])} → 전방 구름 {future}")
            if "poc" in adv:
                close = detail.get("current_price")
                rel = ""
                if close:
                    rel = " (현재가가 매물대 위·매물 소화)" if close > adv["poc"] else " (현재가가 매물대 아래·매물 부담)"
                lines.append(f"매물대 POC(최대 거래 가격대): {price(adv['poc'])}{rel}")
            if "trend_dir" in adv:
                pos = adv.get("channel_pos", "중단")
                lines.append(f"추세채널(빗각): {adv['trend_dir']} 추세, 일평균 기울기 {adv['slope_pct']:+.2f}%/일, "
                             f"현재가는 채널 {pos}")

    # 멀티 타임프레임 추세 (일/주/월봉)
    lines.append(f"\n[멀티 타임프레임 추세]")
    lines.append(f"일봉: {tf.get('daily', '—')}")
    if tf.get("weekly"):
        lines.append(f"주봉: {tf['weekly']}")
    if tf.get("monthly"):
        lines.append(f"월봉: {tf['monthly']}")

    # 재무
    f = detail.get("financials") or {}
    if f.get("available"):
        b = f.get("basic", {})
        p = f.get("profitability", {})
        inc = (f.get("incomeStatementYearly") or [{}])[0]
        lines.append(f"\n[재무/기본적 지표]")
        per = b.get("trailingPE") or b.get("forwardPE")
        if per:
            lines.append(f"PER: {per:.1f}배")
        if b.get("priceToBook"):
            lines.append(f"PBR: {b['priceToBook']:.2f}배")
        if b.get("dividendYield"):
            lines.append(f"배당수익률: {b['dividendYield']:.2f}%")
        if b.get("marketCapFormatted"):
            lines.append(f"시가총액: {b['marketCapFormatted']}")
        if p.get("grossMargin"):
            lines.append(f"매출총이익률: {p['grossMargin']:.1f}%")
        if p.get("operatingMargin"):
            lines.append(f"영업이익률: {p['operatingMargin']:.1f}%")
        if p.get("returnOnEquity"):
            lines.append(f"ROE: {p['returnOnEquity']:.1f}%")
        if inc.get("year"):
            lines.append(f"[{inc['year']}] 매출 {inc.get('totalRevenueFormatted', '?')} / "
                         f"영업익 {inc.get('operatingIncomeFormatted', '?')}")

    # 뉴스 (긍정/부정 분류용으로 충분히 제공)
    news = (detail.get("news") or [])[:12]
    if news:
        lines.append(f"\n[최근 뉴스]")
        for n in news:
            pub = (n.get("pubDate") or "")[:10]
            lines.append(f"- [{pub}] {n.get('title', '')} ({n.get('publisher', '')})")
            if n.get("link"):
                lines.append(f"  {n['link']}")

    return "\n".join(lines)


# ─── 분석 글 생성 ──────────────────────────────────────────

def _build_prompt(info: dict, context: str, date_str: str) -> str:
    name = info["name"]
    symbol = info["symbol"]
    kind_label = {"kr": "국내주식", "us": "미국주식", "crypto": "암호화폐"}[info["kind"]]
    asset = "코인" if info["kind"] == "crypto" else "종목"

    return f"""아래는 {kind_label} '{name}({symbol})'의 실제 시장 데이터다. 이 데이터만 근거로
네이버 블로그용 심층 분석 글을 작성하라. 추측 금지, 주어진 수치만 인용.

[제공 데이터]
{context}

[작성 지침]
- 30대 후반 개인 투자자가 직접 분석해 정리하는 톤 (전문적이되 친근하게)
- 마크다운 헤더(#)·볼드(**) 금지, 이모지는 섹션 구분에만 적절히
- 분량 1900~2700자
- 주어진 수치를 반드시 인용 (RSI, 이동평균, PER 등 구체적 숫자)
- 데이터에 없는 내용은 지어내지 말 것

[정확히 이 구조로 출력]

📌 제목: {name} 분석 | 핵심 키워드 + 수치가 들어간 SEO 제목 1줄 (40~60자, 매번 다르게)

━━━━━━━━━━━━━━━━━━

📊 {name} ({symbol}) 심층 분석 {date_str}

━━━━━━━━━━━━━━━━━━

✍️ 들어가며
이 {asset}을 지금 왜 봐야 하는지, 현재 상황 요약 2~3문장 (개인 투자자 시각)

━━━━━━━━━━━━━━━━━━

📈 기술적 분석
- 멀티 타임프레임: 일봉·주봉·월봉 추세를 비교해 큰 흐름과 단기 흐름이 같은 방향인지(정배열 정렬) 판단 — 첨부 차트가 일/주/월봉 3단으로 구성됨
- 추세: 이동평균(5/20/60/120) 배열과 현재가 위치로 본 추세 판단
- 모멘텀: RSI 수준(과매수/과매도/중립), MACD 골든·데드크로스
- 일목균형표: 전환선·기준선 배열, 현재가와 구름(양운/음운)의 관계로 본 추세 강도
- 매물대: POC(최대 거래 가격대) 기준 매물 부담/지지 해석
- 추세채널(빗각): 추세 방향·기울기와 채널 내 현재가 위치(상단/중단/하단)
- 지지·저항: 제공된 지지선/저항선 기준 대응 구간
- 거래량: 최근 거래량 추세 해석
(첨부된 차트 이미지에 일목 구름·매물대·추세 채널이 함께 표시돼 있으니 참고하도록 유도하는 한 문장 포함)

━━━━━━━━━━━━━━━━━━

💰 기본적 분석
{"재무지표(PER·PBR·ROE·영업이익률·매출)로 본 밸류에이션과 수익성 평가. 데이터 없으면 '재무 데이터 제한적'이라고 명시" if info['kind'] != 'crypto' else "시가총액·공급/수요 관점, 프로젝트 펀더멘털 관점에서 평가 (재무지표 대신 자산 특성 중심)"}

━━━━━━━━━━━━━━━━━━

📰 뉴스·이슈 (긍정/부정 분류)
제공된 최근 뉴스를 호재/악재 성격으로 분류해 아래 두 묶음으로 정리. 각 항목은 한 줄 요약 + 주가 영향 한 줄.
🟢 긍정적 뉴스·재료 (최대 5개)
  • [뉴스 요약] → [호재로 보는 이유 / 주가 영향]
🔴 부정적 뉴스·전망 (최대 5개)
  • [뉴스 요약] → [악재로 보는 이유 / 리스크]
(긍정/부정 한쪽이 부족하면 있는 만큼만. 제공된 뉴스에 없는 내용은 지어내지 말 것)

━━━━━━━━━━━━━━━━━━

⚖️ 강세 시선 vs 약세 시선
앞의 기술적·기본적·뉴스 분석을 종합해 양측 입장을 균형 있게 정리.
🐂 강세론(매수 측 논리): 기술적·기본적·뉴스 근거를 묶어 3~4문장
🐻 약세론(매도/관망 측 논리): 리스크·악재·기술적 약점을 묶어 3~4문장

━━━━━━━━━━━━━━━━━━

🔭 전망·시나리오
- 상승 시나리오: 조건 + 목표 구간
- 하락 시나리오: 조건 + 리스크 구간
- 중립/관망 포인트
- 종합 한줄 결론 (매수/관망/주의 중 본인 견해, 단 단정적 단언은 피하고 근거 제시)

━━━━━━━━━━━━━━━━━━

🏷️ 태그
종목명·시장·테마 키워드로 태그 20개 (#종목명 형식, 공백 구분 한 줄)

━━━━━━━━━━━━━━━━━━

⚠️ 본 글은 정보 제공 목적이며 투자 권유가 아닙니다. 투자 판단과 책임은 본인에게 있습니다."""


async def generate_analysis(info: dict, context: str, date_str: str) -> tuple[str, int]:
    prompt = _build_prompt(info, context, date_str)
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
                    chunks.append(block.text)
                elif hasattr(block, "name"):
                    tool_count += 1
                    print(f"  🔧 {getattr(block, 'name', '?')}", flush=True)
    text = "".join(chunks).strip()
    check_generation_text(text)
    for marker in ["📌", "📊", "━"]:
        idx = text.find(marker)
        if idx >= 0:
            text = text[idx:]
            break
    return text, tool_count


# ─── 전송 ──────────────────────────────────────────────────

def _strip_urls(text: str) -> str:
    import re
    text = re.sub(r"^\s*https?://\S+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*https?://\S+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _send_chunks(text: str, token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    MAX = 3800
    for cid in chat_id.split(","):
        cid = cid.strip()
        if not cid:
            continue
        for i in range(0, len(text), MAX):
            r = requests.post(url, data={"chat_id": cid, "text": text[i:i + MAX],
                                         "disable_web_page_preview": "true"})
            if not r.ok:
                print(f"❌ 전송 실패 ({cid}): {r.text}", file=sys.stderr)
                return False
    return True


def send_photo(png: Path, caption: str, token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendDocument"
    ok = True
    for cid in chat_id.split(","):
        cid = cid.strip()
        if not cid:
            continue
        with open(png, "rb") as f:
            r = requests.post(url, data={"chat_id": cid, "caption": caption}, files={"document": f})
        if not r.ok:
            ok = False
    return ok


def _bot_creds() -> tuple[str | None, str | None]:
    token = os.environ.get("BRIEFING_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("BRIEFING_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")
    return token, chat_id


def _month_dir() -> Path:
    d = BLOG_DIR / datetime.now(KST).strftime("%Y-%m")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_draft(text: str, symbol: str) -> Path:
    now = datetime.now(KST)
    safe = symbol.replace("-", "").replace("/", "")
    path = _month_dir() / f"{now.strftime('%Y-%m-%d_%H%M')}_{safe}.txt"
    path.write_text(text, encoding="utf-8")
    return path


async def run(query: str, send: bool = True,
              token: str | None = None, chat_id: str | None = None) -> int:
    # 호출자가 봇 자격을 주지 않으면 브리핑봇 기본값 사용
    if send and (not token or not chat_id):
        token, chat_id = _bot_creds()

    # 스케줄 브리핑이 방금 한도를 쳤으면(마커 2시간 이내) 이 대화형 명령도 바로 건너뛴다.
    # 여기서 막지 않으면 유저가 재시도할 때마다 API를 다시 두드려 한도 상태를 계속 재확인시킨다.
    if usage_limit_active():
        msg = "🚦 클로드 사용량 한도로 잠시 분석을 쉬는 중입니다. 잠시 후(최대 2시간) 다시 시도해주세요."
        print(f"⏭️ 사용량 한도 마커 감지 — 분석 건너뜀 ({query})", flush=True)
        if send and token and chat_id:
            _send_chunks(msg, token, chat_id)
        return 1

    info = resolve_symbol(query)
    if not info:
        msg = f"❌ '{query}' 종목을 찾을 수 없습니다."
        print(msg, file=sys.stderr)
        if send and token and chat_id:
            _send_chunks(msg, token, chat_id)
        return 1

    now_kst = datetime.now(KST)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    date_str = f"{now_kst.strftime('%Y-%m-%d')} ({weekdays[now_kst.weekday()]})"
    print(f"🔍 {info['name']} ({info['symbol']}) / {info['market']} 분석 시작", flush=True)

    detail = fetch_detail(info["symbol"], info["market"])
    if not detail:
        msg = f"❌ {info['name']} 데이터 조회 실패"
        print(msg, file=sys.stderr)
        if send and token and chat_id:
            _send_chunks(msg, token, chat_id)
        return 1
    # 검색이 못 채운 정식 이름 보정
    if detail.get("name"):
        info["name"] = detail["name"]

    ts = now_kst.strftime("%Y-%m-%d_%H%M")
    safe = info["symbol"].replace("-", "")

    # 지표·멀티타임프레임 1회 계산 → 본문·카드 공유
    cd = detail.get("chart_data") or []
    adv = _adv_indicators(cd) if cd else {}
    tf = {
        "daily": _daily_trend(detail),
        "weekly": _tf_trend(info["symbol"], info["market"], "2y", "1wk"),
        "monthly": _tf_trend(info["symbol"], info["market"], "max", "1mo"),
    }

    print("🎨 기술적 차트 생성 중...", flush=True)
    chart_png = fetch_chart(info["symbol"], info["market"], _month_dir() / f"{ts}_{safe}_chart.png")

    # 종목 요약 카드 이미지 (+ 5년 장기 추세)
    summary_png = None
    try:
        from analysis_card import render_summary_card
        trend_series = fetch_longterm_series(info["symbol"], info["market"])
        summary_png = await render_summary_card(
            detail, info, adv, tf, date_str, _month_dir() / f"{ts}_{safe}_summary.png",
            trend_series=trend_series)
        if summary_png:
            print(f"  🖼️  요약 카드: {summary_png.name}", flush=True)
    except Exception as e:
        print(f"  ⚠️ 요약 카드 생성 실패: {e}", flush=True)

    context = build_context(detail, info, adv, tf)

    print("🤖 심층 분석 생성 중...", flush=True)
    try:
        # 스케줄 브리핑과 동시에 돌면서 사용량을 몰아 쓰는 것을 방지 — 선행 생성이 있으면 대기
        with generation_lock(timeout_sec=360):
            text, tools = await asyncio.wait_for(generate_analysis(info, context, date_str), timeout=360)
    except TimeoutError as e:
        # generation_lock 대기 타임아웃(선행 작업이 안 끝남) — Claude는 아예 호출되지 않았으므로 한도 소모 없음
        msg = f"⏳ {info['name']} 분석 대기열이 밀려 있습니다. 잠시 후 다시 시도해주세요."
        print(f"❌ {e}", file=sys.stderr)
        if send and token and chat_id:
            _send_chunks(msg, token, chat_id)
        return 1
    except asyncio.TimeoutError:
        msg = f"❌ {info['name']} 분석 생성 시간 초과(6분)"
        print(msg, file=sys.stderr)
        if send and token and chat_id:
            _send_chunks(msg, token, chat_id)
        return 1
    except UsageLimitError as e:
        print(f"🚦 사용량 한도 도달: {e}", file=sys.stderr)
        report_usage_limit(f"종목 분석({info['name']})")
        msg = f"🚦 클로드 사용량 한도로 {info['name']} 분석을 완료하지 못했습니다. 잠시 후(최대 2시간) 다시 시도해주세요."
        if send and token and chat_id:
            _send_chunks(msg, token, chat_id)
        return 1
    except GenerationError as e:
        print(f"❌ API/인증 오류 감지: {e}", file=sys.stderr)
        msg = f"❌ {info['name']} 분석 생성에 실패했습니다 (일시적 API 오류) — 잠시 후 다시 시도해주세요."
        if send and token and chat_id:
            _send_chunks(msg, token, chat_id)
        return 1

    if not text.strip():
        print("❌ 빈 분석 반환", file=sys.stderr)
        return 1

    path = save_draft(text, info["symbol"])
    print(f"📁 저장: {path} (도구 {tools}회)", flush=True)

    if not send:
        print("\n--- 분석 초안 ---\n" + text)
        return 0

    if not token or not chat_id:
        print("⚠️ 텔레그램 환경변수 없음 — 전송 건너뜀", flush=True)
        print(text)
        return 0

    if summary_png:
        send_photo(summary_png, f"📋 {info['name']} ({info['symbol']}) 분석 요약 — {date_str}",
                   token, chat_id)
    if chart_png:
        send_photo(chart_png, f"📊 {info['name']} ({info['symbol']}) 기술적 분석 차트 (일/주/월봉)",
                   token, chat_id)
    print("📤 텔레그램 전송 중...", flush=True)
    _send_chunks(_strip_urls(text), token, chat_id)
    print("✅ 전송 완료", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="종목 (AAPL, 005930, BTC, 삼성전자 등)")
    parser.add_argument("--no-send", action="store_true", help="파일만 저장")
    args = parser.parse_args()
    rc = asyncio.run(run(args.query, send=not args.no_send))
    sys.exit(rc)


if __name__ == "__main__":
    main()
