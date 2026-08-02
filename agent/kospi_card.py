"""
코스피 브리핑 텍스트 → 복수 PNG 카드 변환.

  Card 1 : 시장 개요 (KOSPI/KOSDAQ 스파크라인 + 이슈)
  Card 2+: 특징주 3종목씩 (20일 가격 차트 + 코멘트)

사용:
  from kospi_card import generate_cards
  paths = await generate_cards(blog_text, date_str, out_dir)
"""

import re
import html
import asyncio
from pathlib import Path
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

# yfinance 캐시를 프로세스별로 격리 — 백엔드/다른 브리핑과 공유 캐시 잠금 경합 방지.
# /tmp 는 macOS 주기 정리로 DB가 깨지므로(2026-08-02 'no such table: _cookieschema')
# ~/Library/Caches 하위를 쓰고, 하루 지난 PID 캐시는 정리한다.
try:
    import os as _os, time as _time, shutil as _shutil, yfinance as _yf
    from pathlib import Path as _Path
    _base = _Path.home() / "Library/Caches/stock-tracker"
    _base.mkdir(parents=True, exist_ok=True)
    for _d in _base.glob("yf-pid-*"):          # 종료된 프로세스의 오래된 캐시 청소
        try:
            if _time.time() - _d.stat().st_mtime > 86400:
                _shutil.rmtree(_d, ignore_errors=True)
        except Exception:
            pass
    _yfc = _base / f"yf-pid-{_os.getpid()}"
    _shutil.rmtree(_yfc, ignore_errors=True)
    _yfc.mkdir(parents=True, exist_ok=True)
    _yf.set_tz_cache_location(str(_yfc))
except Exception:
    pass


_executor = ThreadPoolExecutor(max_workers=6)

# 색상 전역 — generate_cards() 에서 시장별 오버라이드
_UP_COLOR   = "#F56565"   # 한국: 빨강=상승
_DOWN_COLOR = "#63B3ED"   # 한국: 파랑=하락
_ACCENT     = "#3182CE"   # 브랜드 바 accent
_BAR_BG     = "linear-gradient(90deg,#1A365D 0%,#2A4A7F 100%)"

# ─── 가격 데이터 조회 ──────────────────────────────────────

_INDEX_SYMBOLS = {
    # 한국
    "KOSPI":  "^KS11",
    "KOSDAQ": "^KQ11",
    # 미국
    "S&P500": "^GSPC",
    "NASDAQ": "^IXIC",
    "Dow":    "^DJI",
    # 암호화폐
    "BTC":    "BTC-USD",
    "ETH":    "ETH-USD",
}

# yfinance 심볼 변환이 필요한 코인 티커 목록
_CRYPTO_TICKERS = {
    "BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "AVAX",
    "DOGE", "DOT", "LINK", "UNI", "MATIC", "LTC", "BCH",
}

def _fetch_krx(code: str, days: int = 25) -> list[float]:
    try:
        import yfinance as yf
        hist = yf.Ticker(f"{code}.KS").history(period="60d")
        if hist.empty:
            hist = yf.Ticker(f"{code}.KQ").history(period="60d")
        closes = hist["Close"].dropna().tolist()
        return [float(c) for c in closes[-days:]]
    except Exception:
        return []

def _fetch_us_stock(ticker: str, days: int = 25) -> list[float]:
    try:
        import yfinance as yf
        hist = yf.Ticker(ticker).history(period="60d")
        closes = hist["Close"].dropna().tolist()
        return [float(c) for c in closes[-days:]]
    except Exception:
        return []

def _fetch_index(symbol: str, days: int = 25) -> list[float]:
    try:
        import yfinance as yf
        hist = yf.Ticker(symbol).history(period="60d")
        closes = hist["Close"].dropna().tolist()
        return [float(c) for c in closes[-days:]]
    except Exception:
        return []

async def _enrich(data: dict, market: str = "kr") -> None:
    loop = asyncio.get_event_loop()

    # 지수 스파크라인
    index_futs = {}
    for name in data["indices"]:
        sym = _INDEX_SYMBOLS.get(name)
        if sym:
            index_futs[name] = loop.run_in_executor(_executor, _fetch_index, sym)
    for name, fut in index_futs.items():
        data["indices"][name]["prices"] = await fut

    # 종목 차트 — 숫자만이면 KRX, 크립토 티커이면 {CODE}-USD, 나머지는 US 주식
    def _fetch_stock(code: str):
        if code.isdigit():
            return _fetch_krx(code)
        if code.upper() in _CRYPTO_TICKERS:
            return _fetch_us_stock(f"{code.upper()}-USD")
        return _fetch_us_stock(code)

    futs = [loop.run_in_executor(_executor, _fetch_stock, s["code"]) for s in data["stocks"]]
    for stock, prices in zip(data["stocks"], await asyncio.gather(*futs)):
        stock["prices"] = prices


# ─── 블로그 텍스트 파싱 ────────────────────────────────────

def _parse(text: str) -> dict:
    data = {"indices": {}, "issues": [], "stocks": [], "fear_greed": None}

    # KR + US + 암호화폐 지수 모두 탐색 — 블로그에 없는 항목은 자동 스킵
    _INDEX_RE = [
        ("KOSPI",  r"KOSPI"),
        ("KOSDAQ", r"KOSDAQ"),
        ("S&P500", r"S&P500"),
        ("NASDAQ", r"NASDAQ"),
        ("Dow",    r"Dow"),
        ("BTC",    r"BTC"),
        ("ETH",    r"ETH"),
    ]
    for name, name_re in _INDEX_RE:
        # 두 가지 형식:
        # (A) KOSPI 9,052.42 (▼11.42, -0.13%)
        # (B) S&P500 5,911.69 ▼11.42 (-0.13%)
        m = re.search(
            rf'{name_re}\s+\$?([\d,]+\.?\d*)\s*'
            r'(?:\()?([▲▼][\d,]+\.?\d*)(?:,\s*|\s+)\(?([+-][\d.]+%)\)?',
            text,
        )
        if m:
            raw = m.group(2)
            data["indices"][name] = {
                "value": m.group(1),
                "change": raw[1:],
                "pct": m.group(3),
                "up": raw.startswith("▲"),
                "prices": [],
            }

    # 공포탐욕지수 파싱: "공포탐욕지수: 72 (탐욕)" 형식만 허용 (콜론+괄호 필수)
    fg_m = re.search(r"공포[·탐욕\s]*(?:탐욕)?지수\s*:\s*(\d+)\s*\(([^)]+)\)", text)
    if fg_m:
        data["fear_greed"] = {"value": int(fg_m.group(1)), "label": fg_m.group(2).strip()}

    issues_m = re.search(r"🔥[^\n]*\n(.*?)(?=━|⭐|💬|$)", text, re.DOTALL)
    if issues_m:
        # •(U+2022) 만 구분자로 사용 — ·(U+00B7 가운뎃점)은 텍스트 내 사용됨
        items = re.findall(r"•\s*([^\n]+)", issues_m.group(1))
        cleaned = []
        for i in items:
            i = re.sub(r"\*+", "", i).strip()           # 마크다운 ** 제거
            i = re.sub(r"\s+", " ", i)                  # 연속 공백 정리
            if not i or i.startswith("http"):            # 단독 URL 줄 스킵
                continue
            cleaned.append(i[:140])
        data["issues"] = cleaned[:7]

    for b in re.finditer(
        r"▶\s*\**(.+?)\**\s*\(([A-Z0-9][A-Z0-9.^&]*)\)[^\n]*\n"
        r"현재가:\s*([\d,]+원|조회\s*불가|\$?[\d,.]+달러?|\$?[\d,.]+)\s*\(([^)]*)\)"
        r"(?:[^\n]*?(?:\|)\s*RSI\s*([\d.]+)[^\n]*)?\n"   # "| RSI X.X" 같은 줄 형식
        r"(?:RSI:?\s*([\d.]+|—|-+)[^\n]*\n)?"             # 또는 다음 줄 형식
        r"(?:💬\s*([^\n]+)\n)?",
        text,
    ):
        name, code, price, change, rsi_inline, rsi_sep, comment = b.groups()
        rsi = (rsi_inline or rsi_sep or "—").strip()
        change = change.strip()
        price = price.strip()
        data["stocks"].append({
            "name": name.strip().strip("*").strip(),
            "code": code,
            "price": price if price != "조회 불가" else "—",
            "change": change if change else "—",
            "rsi": rsi.strip(),
            "comment": (comment or "").strip(),
            "up": change.startswith("+"),
            "prices": [],
        })

    return data


# ─── SVG 스파크라인 ────────────────────────────────────────

def _spark(prices: list[float], w: int, h: int, uid: str) -> str:
    if len(prices) < 2:
        return f'<svg width="{w}" height="{h}"></svg>'

    mn, mx = min(prices), max(prices)
    pad = (mx - mn) * 0.08 or abs(mn) * 0.01 or 1
    mn -= pad; mx += pad
    rng = mx - mn

    color = _UP_COLOR if prices[-1] >= prices[0] else _DOWN_COLOR
    n = len(prices)

    def sx(i): return round(i / (n - 1) * w, 1)
    def sy(p): return round(h - 4 - (p - mn) / rng * (h - 8), 1)

    pts = " ".join(f"{sx(i)},{sy(p)}" for i, p in enumerate(prices))
    fill = f"0,{h} {pts} {w},{h}"
    lx, ly = sx(n - 1), sy(prices[-1])
    gid = f"g{uid}"

    return f"""<svg width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{color}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="{color}" stop-opacity="0.02"/>
    </linearGradient>
  </defs>
  <polygon points="{fill}" fill="url(#{gid})"/>
  <polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"
            stroke-linejoin="round" stroke-linecap="round"/>
  <circle cx="{lx}" cy="{ly}" r="3.5" fill="{color}"/>
</svg>"""


# ─── 공통 CSS ──────────────────────────────────────────────

def _css(accent: str = "#3182CE", bar_bg: str = "linear-gradient(90deg,#1A365D 0%,#2A4A7F 100%)") -> str:
    return f"""
* {{ margin:0; padding:0; box-sizing:border-box;
    word-break: break-word; overflow-wrap: anywhere; }}
.ival, .ichg, .sprice, .schange, .fgval, .rlabel, .rtag, .brand-name, .brand-market, .brand-dt {{
    white-space: nowrap;
}}
body {{
  font-family: 'Apple SD Gothic Neo', 'Malgun Gothic', 'Noto Sans KR', sans-serif;
  background: linear-gradient(145deg,#0D1117 0%,#161B27 55%,#0D1B2A 100%);
  color: #E2E8F0; padding: 0 0 28px 0;
}}
.brand-bar {{
  display:flex; justify-content:space-between; align-items:center;
  padding: 11px 28px;
  background: {bar_bg};
  border-bottom: 2px solid {accent};
  margin-bottom: 26px;
}}
.brand-name {{
  font-size:13px; font-weight:900; color:#E2E8F0; letter-spacing:0.5px;
}}
.brand-market {{
  font-size:12px; font-weight:700; color:rgba(255,255,255,0.75);
}}
.brand-dt {{
  font-size:11px; color:rgba(255,255,255,0.45); text-align:right; line-height:1.7;
}}
.inner {{ padding: 0 28px; }}
.sec {{
  font-size:11px; font-weight:700; color:#718096; letter-spacing:1px;
  display:flex; align-items:center; gap:7px; margin-bottom:14px;
}}
.sec::before {{ content:''; width:3px; height:12px; background:{accent}; border-radius:2px; }}
hr {{ border:none; border-top:1px solid rgba(255,255,255,0.07); margin:20px 0; }}
"""


# ─── Card 1: 시장 개요 ─────────────────────────────────────

def _card_market(data: dict, date_str: str, market_label: str = "🇰🇷 국내 증시") -> str:
    def idx_block(name, d):
        c = _UP_COLOR if d["up"] else _DOWN_COLOR
        arr = "▲" if d["up"] else "▼"
        chart = _spark(d.get("prices", []), w=230, h=68, uid=name)
        return f"""<div class="iblock">
          <div class="ileft">
            <div class="iname">{html.escape(name)}</div>
            <div class="ival">{html.escape(d['value'])}</div>
            <div class="ichg" style="color:{c}">{arr}{html.escape(d['change'])} ({html.escape(d['pct'])})</div>
          </div>
          <div class="ichart">{chart}</div>
        </div>"""

    n_indices = len(data["indices"])
    cols = "1fr 1fr" if n_indices != 1 else "1fr"
    idx_html = "".join(idx_block(k, v) for k, v in data["indices"].items())

    issues_html = "".join(
        f'<li><b>•</b><span>{html.escape(iss)}</span></li>' for iss in data["issues"]
    ) or "<li>이슈 없음</li>"

    # 공포탐욕지수 블록 (암호화폐 카드에서 사용)
    fg = data.get("fear_greed")
    if fg:
        v = fg["value"]
        fg_color = (
            "#FC8181" if v <= 25 else
            "#F6AD55" if v <= 45 else
            "#68D391" if v <= 55 else
            "#F6AD55" if v <= 75 else
            "#F56565"
        )
        fg_pct = min(v, 100)
        fear_greed_block = f"""<hr>
<div class="sec">😨 공포·탐욕 지수</div>
<div class="fgbar">
  <div class="fgrow">
    <span class="fglabel">공포</span>
    <div class="fgtrack"><div class="fgfill" style="width:{fg_pct}%;background:{fg_color}"></div></div>
    <span class="fglabel">탐욕</span>
  </div>
  <div class="fgval" style="color:{fg_color}">{v} <span class="fgtag">{fg['label']}</span></div>
</div>"""
    else:
        fear_greed_block = ""

    is_crypto = "🪙" in market_label or "암호화폐" in market_label
    data_src = (
        "데이터: CoinGecko · yfinance · 텔레그램 채널 | Claude AI 분석"
        if is_crypto else
        "데이터: FinanceDataReader · 네이버 금융 · 텔레그램 채널 | Claude AI 분석"
    )
    section_label = "📈 오늘 가격 현황" if is_crypto else "📈 오늘 지수 마감"
    issue_label = "🔥 오늘의 크립토 이슈" if is_crypto else "🔥 오늘의 증시 이슈"

    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><style>
{_css(_ACCENT, _BAR_BG)}
body {{ width:820px; }}
.igrid {{ display:grid; grid-template-columns:{cols}; gap:14px; }}
.iblock {{
  background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1);
  border-radius:16px; padding:22px; display:flex; justify-content:space-between; align-items:flex-end;
}}
.iname {{ font-size:10px; color:#718096; font-weight:700; letter-spacing:1.5px; text-transform:uppercase; }}
.ival {{ font-size:34px; font-weight:900; letter-spacing:-1.5px; margin:8px 0 6px; }}
.ichg {{ font-size:14px; font-weight:700; }}
.ichart {{ flex-shrink:0; margin-left:10px; }}
.issues ul {{ list-style:none; display:flex; flex-direction:column; gap:8px; }}
.issues li {{
  display:flex; gap:10px; align-items:flex-start;
  background:rgba(255,255,255,0.04); border-left:3px solid #ED8936;
  border-radius:0 10px 10px 0; padding:10px 14px 10px 13px;
  font-size:13px; line-height:1.6; color:#CBD5E0;
}}
.issues li b {{ color:#ED8936; flex-shrink:0; }}
.fgbar {{ background:rgba(255,255,255,0.05); border-radius:14px; padding:18px 22px; }}
.fgrow {{ display:flex; align-items:center; gap:12px; margin-bottom:10px; }}
.fglabel {{ font-size:11px; color:#718096; white-space:nowrap; }}
.fgtrack {{ flex:1; height:9px; background:rgba(255,255,255,0.1); border-radius:5px; overflow:hidden; }}
.fgfill {{ height:100%; border-radius:5px; }}
.fgval {{ font-size:30px; font-weight:900; }}
.fgtag {{ font-size:14px; font-weight:600; margin-left:8px; }}
</style></head><body>

<div class="brand-bar">
  <div>
    <div class="brand-name">잡다한정보들</div>
  </div>
  <div class="brand-market">{market_label} 마감 브리핑</div>
  <div class="brand-dt">{date_str}</div>
</div>

<div class="inner">
<div class="sec">{section_label}</div>
<div class="igrid">{idx_html}</div>

{fear_greed_block}

<hr>

<div class="sec">{issue_label}</div>
<div class="issues"><ul>{issues_html}</ul></div>

</div>
</body></html>"""


# ─── Card 2+: 특징주 (3종목씩) ─────────────────────────────

def _card_stocks(stocks: list[dict], date_str: str, page: int, total: int, market_label: str = "🇰🇷 국내 증시") -> str:
    def rsi_bar(rsi_str: str) -> str:
        try:
            v = float(rsi_str)
            c = "#F6AD55" if v < 30 else ("#68D391" if v > 70 else "#63B3ED")
            return f"""<div class="rrow">
              <span class="rlabel">RSI {v:.1f}</span>
              <div class="rtrack"><div class="rbar" style="width:{min(v,100):.0f}%;background:{c}"></div></div>
              <span class="rtag" style="color:{c}">{"과매도" if v<30 else ("과매수" if v>70 else "중립")}</span>
            </div>"""
        except ValueError:
            return '<div class="rrow"><span class="rlabel" style="color:#4A5568">RSI —</span></div>'

    def srow(s, is_last):
        c = _UP_COLOR if s["up"] else _DOWN_COLOR
        arr = "▲" if s["up"] else "▼"
        chart = _spark(s.get("prices", []), w=270, h=100, uid=s["code"])
        comment = s.get("comment", "")
        cmt_html = f'<div class="cmt">💬 {html.escape(comment)}</div>' if comment else ""
        border = "" if is_last else ' style="border-bottom:1px solid rgba(255,255,255,0.07)"'
        no_data = not s.get("prices")
        chart_html = (
            chart if not no_data else
            '<div class="nochart">차트 데이터 없음</div>'
        )
        return f"""<div class="srow" {border}>
          <div class="sleft">
            <div class="shead">
              <span class="sname">{html.escape(s['name'])}</span>
              <span class="scode">{html.escape(s['code'])}</span>
            </div>
            <div class="sprow">
              <span class="sprice">{html.escape(s['price'])}</span>
              <span class="schange" style="color:{c}">{arr}{html.escape(s['change'])}</span>
            </div>
            {rsi_bar(s['rsi'])}
            {cmt_html}
          </div>
          <div class="sright">
            {chart_html}
            <div class="clabel">20일 주가 추이</div>
          </div>
        </div>"""

    rows = "".join(srow(s, i == len(stocks) - 1) for i, s in enumerate(stocks))

    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><style>
{_css(_ACCENT, _BAR_BG)}
body {{ width:820px; }}
.srow {{ display:flex; gap:22px; padding:22px 0; align-items:flex-start; }}
.srow + .srow {{ border-top:1px solid rgba(255,255,255,0.07); }}
.sleft {{ flex:1; min-width:0; }}
.sright {{ flex-shrink:0; width:280px; text-align:center; }}
.shead {{ display:flex; align-items:center; gap:9px; margin-bottom:10px; }}
.sname {{ font-size:20px; font-weight:900; }}
.scode {{
  font-size:11px; color:#718096; background:rgba(255,255,255,0.08);
  padding:3px 9px; border-radius:6px; letter-spacing:0.5px;
}}
.sprow {{ display:flex; align-items:baseline; gap:12px; margin-bottom:12px; }}
.sprice {{ font-size:15px; font-weight:600; color:#A0AEC0; }}
.schange {{ font-size:22px; font-weight:900; }}
.rrow {{ display:flex; align-items:center; gap:10px; margin-bottom:12px; }}
.rlabel {{ font-size:12px; color:#A0AEC0; white-space:nowrap; min-width:64px; }}
.rtrack {{ flex:1; height:6px; background:rgba(255,255,255,0.1); border-radius:3px; overflow:hidden; }}
.rbar {{ height:100%; border-radius:3px; }}
.rtag {{ font-size:10px; font-weight:700; white-space:nowrap; }}
.cmt {{
  font-size:12.5px; color:#CBD5E0; line-height:1.65;
  background:rgba(255,255,255,0.05); border-left:3px solid #3182CE;
  border-radius:0 10px 10px 0; padding:10px 14px;
}}
.clabel {{ font-size:10px; color:#4A5568; margin-top:6px; }}
.nochart {{ width:270px; height:100px; display:flex; align-items:center; justify-content:center;
            color:#4A5568; font-size:11px; background:rgba(255,255,255,0.03); border-radius:8px; }}
</style></head><body>

<div class="brand-bar">
  <div>
    <div class="brand-name">잡다한정보들</div>
  </div>
  <div class="brand-market">⭐ 오늘의 특징주 · {market_label}</div>
  <div class="brand-dt">{date_str}<br><span style="color:#4A5568">{page} / {total}</span></div>
</div>

<div class="inner">
{rows}

</div>
</body></html>"""


# ─── Playwright 스크린샷 ───────────────────────────────────

async def _shot(html: str, path: Path) -> Path | None:
    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            page = await browser.new_page(viewport={"width": 820, "height": 2400})
            await page.set_content(html, wait_until="domcontentloaded")
            await page.wait_for_timeout(400)
            # 실제 콘텐츠 하단 기준으로 높이 계산 (배경이 viewport까지 늘어나는 문제 방지)
            h = await page.evaluate("""
                (() => {
                    const brand = document.querySelector('.brand-bar');
                    const inner = document.querySelector('.inner');
                    if (brand && inner) {
                        const r = inner.getBoundingClientRect();
                        return Math.ceil(r.bottom + window.scrollY + 28);
                    }
                    return Math.max(document.body.scrollHeight, 200);
                })()
            """)
            await page.set_viewport_size({"width": 820, "height": max(h, 200)})
            await page.screenshot(path=str(path), clip={"x": 0, "y": 0, "width": 820, "height": max(h, 200)})
            await browser.close()
        return path
    except Exception as e:
        print(f"  ⚠️ 캡처 실패 ({path.name}): {e}", flush=True)
        return None


# ─── 카드 수직 합치기 ──────────────────────────────────────

def _merge_cards(card_paths: list[Path], out_path: Path, gap: int = 12) -> Path | None:
    """여러 PNG를 수직으로 이어붙여 한 장으로 저장."""
    try:
        from PIL import Image
        imgs = [Image.open(p) for p in card_paths]
        w = max(im.width for im in imgs)
        total_h = sum(im.height for im in imgs) + gap * (len(imgs) - 1)
        combined = Image.new("RGB", (w, total_h), (13, 27, 42))  # 배경색 = 카드 배경
        y = 0
        for im in imgs:
            combined.paste(im, (0, y))
            y += im.height + gap
        combined.save(out_path)
        return out_path
    except Exception as e:
        print(f"  ⚠️ 카드 합치기 실패: {e}", flush=True)
        return None


# ─── 공개 API ──────────────────────────────────────────────

async def generate_cards(
    blog_text: str,
    date_str: str,
    out_dir: Path,
    market: str = "kr",   # "kr" | "us" | "crypto"
    combined: bool = True,  # True: 개별 + 합친 PNG 모두 반환, False: 개별만
) -> list[Path]:
    """블로그 텍스트 → PNG 카드 목록.

    combined=True(기본): 마지막 원소가 전체 합친 이미지.
    combined=False: 개별 카드만.
    """
    # 시장별 색상·레이블 오버라이드
    global _UP_COLOR, _DOWN_COLOR, _ACCENT, _BAR_BG
    if market == "us":
        _UP_COLOR, _DOWN_COLOR = "#68D391", "#FC8181"
        _ACCENT  = "#38A169"
        _BAR_BG  = "linear-gradient(90deg,#1C4532 0%,#276749 100%)"
        market_label = "🇺🇸 미국 증시"
    elif market == "crypto":
        _UP_COLOR, _DOWN_COLOR = "#F6AD55", "#FC8181"
        _ACCENT  = "#D97706"
        _BAR_BG  = "linear-gradient(90deg,#44250A 0%,#744210 100%)"
        market_label = "🪙 암호화폐"
    else:
        _UP_COLOR, _DOWN_COLOR = "#F56565", "#63B3ED"
        _ACCENT  = "#3182CE"
        _BAR_BG  = "linear-gradient(90deg,#1A365D 0%,#2A4A7F 100%)"
        market_label = "🇰🇷 국내 증시"

    data = _parse(blog_text)

    print("  📈 가격 차트 데이터 조회 중...", flush=True)
    await _enrich(data, market=market)

    ts = datetime.now().strftime("%Y-%m-%d_%H%M")
    prefix = {"us": "us", "crypto": "crypto"}.get(market, "kr")

    # 월별 하위폴더에 저장 (out_dir/YYYY-MM)
    out_dir = out_dir / datetime.now().strftime("%Y-%m")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Card 1: 시장 개요 ──
    market_png = await _shot(_card_market(data, date_str, market_label), out_dir / f"{ts}_{prefix}_c1_market.png")
    if market_png:
        print(f"  🖼️  시장 개요: {market_png.name}", flush=True)

    # ── Card 1b: 섹터 히트맵(트리맵) ──
    heat_png = None
    try:
        from treemap import build_heatmap_html
        # 히트맵 타일 색은 전 시장 공통: 초록=상승 / 빨강=하락
        heat_up, heat_down = "#68D391", "#FC8181"
        loop = asyncio.get_event_loop()
        heat_html = await loop.run_in_executor(
            _executor, build_heatmap_html,
            market, date_str, market_label, heat_up, heat_down, _BAR_BG, _ACCENT,
        )
        if heat_html:
            heat_png = await _shot(heat_html, out_dir / f"{ts}_{prefix}_c1b_heatmap.png")
            if heat_png:
                print(f"  🖼️  히트맵: {heat_png.name}", flush=True)
    except Exception as e:
        print(f"  ⚠️ 히트맵 생성 실패: {e}", flush=True)

    # ── Card 2+: 종목 카드 — 3개씩 생성 후 세로로 합치기 ──
    stocks = data["stocks"]
    total_pages = max(1, (len(stocks) + 2) // 3)
    stock_pages: list[Path] = []
    for i in range(0, len(stocks), 3):
        chunk = stocks[i:i+3]
        pg = i // 3 + 1
        tmp_path = out_dir / f"{ts}_{prefix}_tmp_s{pg}.png"
        png = await _shot(_card_stocks(chunk, date_str, pg, total_pages, market_label), tmp_path)
        if png:
            stock_pages.append(png)

    # 종목 카드 여러 장 → 하나로 합치기
    stocks_png: Path | None = None
    if len(stock_pages) > 1:
        stocks_path = out_dir / f"{ts}_{prefix}_c2_stocks.png"
        stocks_png = _merge_cards(stock_pages, stocks_path, gap=4)
        for p in stock_pages:          # 임시 파일 삭제
            p.unlink(missing_ok=True)
        if stocks_png:
            print(f"  🖼️  특징주 합침 ({len(stock_pages)}페이지): {stocks_png.name}", flush=True)
    elif stock_pages:
        stocks_png = stock_pages[0].rename(out_dir / f"{ts}_{prefix}_c2_stocks.png")
        print(f"  🖼️  특징주: {stocks_png.name}", flush=True)

    individual = [p for p in [market_png, heat_png, stocks_png] if p]

    if not combined or len(individual) < 2:
        return individual

    merged = _merge_cards(individual, out_dir / f"{ts}_{prefix}_combined.png")
    if merged:
        print(f"  🖼️  합친 카드: {merged.name}", flush=True)
        return individual + [merged]
    return individual


async def generate_card(blog_text: str, date_str: str, out_dir: Path) -> Path | None:
    """하위호환: 첫 번째 카드만 반환."""
    paths = await generate_cards(blog_text, date_str, out_dir)
    return paths[0] if paths else None
