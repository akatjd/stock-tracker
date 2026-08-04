"""
finviz 스타일 섹터 트리맵(히트맵) 생성 — 브리핑 카드용 HTML 반환.

2단계 중첩 그룹(섹터 → 산업 → 종목)을 지원한다.
  · 한국 : 백엔드 heatmap-kr (시총·등락률·KSIC섹터) → 대분류 → 세부섹터 → 종목
  · 미국 : 대형주 큐레이션(섹터·산업·가중치) + yfinance 배치 등락률
  · 크립토: CoinGecko 시총 상위(스테이블코인 제외) → 카테고리 → 코인

타일 크기 = 시가총액, 색상 = 등락률(초록=상승 / 빨강=하락, 전 시장 공통).

사용:
  from treemap import build_heatmap_html
  html = build_heatmap_html("kr", date_str, "🇰🇷 국내 증시", up="#68D391", down="#FC8181", ...)
"""

import html as _html

# yfinance 캐시 초기화는 공용 모듈에 위임 — 프로세스당 1회만 수행된다.
# (두 모듈이 각자 rmtree 하다 서로의 DB를 날려 전 종목 조회 실패한 사고 방지)
try:
    from yf_cache import init_once as _yf_init_once
    _yf_init_once()
except Exception:
    pass



# ─── 색상 유틸 ─────────────────────────────────────────────

def _hexrgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore


def _lerp(a: int, b: int, t: float) -> int:
    return int(round(a + (b - a) * t))


_NEUTRAL = (45, 50, 64)   # 등락률 0 근처 회색 (#2D3240)


def _tile_color(change: float, up_hex: str, down_hex: str) -> str:
    """등락률 → 색상. ±3% 에서 최대 채도, 0 근처는 회색."""
    t = min(abs(change) / 3.0, 1.0)
    t = 0.20 + 0.80 * t   # 작은 변동도 보이도록 하한
    tr, tg, tb = _hexrgb(up_hex if change >= 0 else down_hex)
    nr, ng, nb = _NEUTRAL
    return f"#{_lerp(nr, tr, t):02x}{_lerp(ng, tg, t):02x}{_lerp(nb, tb, t):02x}"


# ─── 스퀘어리파이(트리맵) 알고리즘 ─────────────────────────

def _layout(areas, x, y, dx, dy):
    rects = []
    if dx >= dy:
        width = sum(areas) / dy
        yy = y
        for a in areas:
            rects.append((x, yy, width, a / width))
            yy += a / width
    else:
        height = sum(areas) / dx
        xx = x
        for a in areas:
            rects.append((xx, y, a / height, height))
            xx += a / height
    return rects


def _leftover(areas, x, y, dx, dy):
    covered = sum(areas)
    if dx >= dy:
        width = covered / dy
        return (x + width, y, dx - width, dy)
    height = covered / dx
    return (x, y + height, dx, dy - height)


def _worst(areas, x, y, dx, dy):
    ratios = [max(w / h, h / w) for (_, _, w, h) in _layout(areas, x, y, dx, dy) if w > 0 and h > 0]
    return max(ratios) if ratios else 1e9


def _squarify_areas(areas, x, y, dx, dy):
    areas = list(areas)
    if not areas:
        return []
    if len(areas) == 1:
        return _layout(areas, x, y, dx, dy)
    i = 1
    while i < len(areas) and _worst(areas[:i], x, y, dx, dy) >= _worst(areas[:i + 1], x, y, dx, dy):
        i += 1
    current, remaining = areas[:i], areas[i:]
    lo = _leftover(current, x, y, dx, dy)
    return _layout(current, x, y, dx, dy) + _squarify_areas(remaining, *lo)


def _squarify(values, x, y, dx, dy):
    total = sum(values)
    if total <= 0 or dx <= 0 or dy <= 0:
        return [(x, y, 0, 0) for _ in values]
    areas = [v * dx * dy / total for v in values]
    return _squarify_areas(areas, x, y, dx, dy)


# ─── 중첩 그룹 빌더 ────────────────────────────────────────
# 각 종목 leaf: {"label","value","change", + 그룹키들}

def _nest(items: list[dict], keys: list) -> list[dict]:
    """keys[0] 기준으로 묶고, 남은 keys 로 재귀. 마지막은 items(leaf)."""
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(keys[0](it), []).append(it)
    out = []
    for name, its in groups.items():
        node = {"name": name, "value": sum(i["value"] for i in its)}
        if len(keys) > 1:
            node["groups"] = _nest(its, keys[1:])
        else:
            node["items"] = sorted(its, key=lambda i: i["value"], reverse=True)
        out.append(node)
    out.sort(key=lambda g: g["value"], reverse=True)
    return out


# ─── HTML 렌더링 ───────────────────────────────────────────

_W = 764       # .inner 폭 (820 - 28*2)
_H = 540       # 트리맵 높이
_GAP = 2.0     # 타일 간격


def _head_h(depth: int, w: float, h: float) -> float:
    if depth == 0:
        return 17 if (h > 52 and w > 42) else 0
    return 12 if (h > 36 and w > 34) else 0


def _tile_html(item: dict, x, y, w, h, up, down) -> str:
    if w < 4 or h < 4:
        return ""
    gx, gy = x + _GAP / 2, y + _GAP / 2
    gw, gh = max(w - _GAP, 1), max(h - _GAP, 1)
    color = _tile_color(item["change"], up, down)
    raw = item["label"]
    side = min(gw, gh)
    if side < 56 and len(raw) > 6:
        raw = raw[:6]
    label = _html.escape(raw)
    chg = item["change"]

    name_fs = max(8, min(int(side * 0.34), 24))
    show_chg = gw > 40 and gh > 32
    chg_fs = max(7, min(int(side * 0.22), 14))

    inner = f'<div class="tn" style="font-size:{name_fs}px">{label}</div>'
    if show_chg:
        inner += f'<div class="tc" style="font-size:{chg_fs}px">{chg:+.1f}%</div>'
    return (
        f'<div class="tile" style="left:{gx:.1f}px;top:{gy:.1f}px;'
        f'width:{gw:.1f}px;height:{gh:.1f}px;background:{color}">{inner}</div>'
    )


def _render_groups(groups: list[dict], x, y, w, h, up, down, depth=0) -> list[str]:
    out = []
    rects = _squarify([g["value"] for g in groups], x, y, w, h)
    for g, (gx, gy, gw, gh) in zip(groups, rects):
        if gw < 6 or gh < 6:
            continue
        pad = 2.0 if depth == 0 else 1.5
        # 그룹 외곽 박스
        cls = "g0" if depth == 0 else "g1"
        out.append(
            f'<div class="{cls}" style="left:{gx + 0.5:.1f}px;top:{gy + 0.5:.1f}px;'
            f'width:{max(gw - 1, 1):.1f}px;height:{max(gh - 1, 1):.1f}px"></div>'
        )
        head_h = _head_h(depth, gw, gh)
        if head_h:
            hcls = "gh0" if depth == 0 else "gh1"
            max_chars = max(3, int((gw - 6) / (5.5 if depth == 0 else 4.5)))
            nm = _html.escape(g["name"][:max_chars])
            out.append(
                f'<div class="{hcls}" style="left:{gx + 2:.1f}px;top:{gy + 1.5:.1f}px;'
                f'width:{max(gw - 4, 1):.1f}px;height:{head_h - 1.5:.1f}px">{nm}</div>'
            )
        ix, iy = gx + pad, gy + pad + head_h
        iw, ih = max(gw - 2 * pad, 1), max(gh - 2 * pad - head_h, 1)
        if "groups" in g:
            out += _render_groups(g["groups"], ix, iy, iw, ih, up, down, depth + 1)
        else:
            irects = _squarify([it["value"] for it in g["items"]], ix, iy, iw, ih)
            for it, r in zip(g["items"], irects):
                out.append(_tile_html(it, *r, up, down))
    return out


# ─── 데이터 수집 ───────────────────────────────────────────

_BACKEND = "http://localhost:8001/api/v1"

# 국내 세부섹터 → 대분류(super sector)
_KR_SUPER = {
    "반도체": "IT·전자", "전기·전자": "IT·전자", "인터넷·게임": "IT·전자", "통신": "IT·전자",
    "미디어·엔터": "IT·전자",
    "2차전지": "소재·2차전지", "화학": "소재·2차전지", "철강·금속": "소재·2차전지",
    "조선·기계": "산업재", "건설": "산업재", "운송·물류": "산업재",
    "자동차": "경기소비재", "유통·소비재": "경기소비재",
    "제약·바이오": "헬스케어", "건강식품·기타제조": "헬스케어",
    "금융·지주": "금융",
    "에너지": "에너지",
    "기타": "기타",
}


def _fetch_kr(top_n: int = 80) -> list[dict]:
    import requests
    r = requests.get(f"{_BACKEND}/stocks/heatmap-kr", params={"limit": top_n}, timeout=60)
    rows = r.json().get("stocks", [])
    for it in rows:
        it["super"] = _KR_SUPER.get(it.get("sector", "기타"), "기타")
    return rows


# 미국 대형주 큐레이션 (심볼, 섹터, 산업, 대략 시총 가중치 $B)
_US_STOCKS = [
    # Technology
    ("NVDA", "Technology", "반도체", 3000), ("AVGO", "Technology", "반도체", 800),
    ("AMD", "Technology", "반도체", 250), ("TXN", "Technology", "반도체", 170),
    ("QCOM", "Technology", "반도체", 190), ("MU", "Technology", "반도체", 130),
    ("AMAT", "Technology", "반도체", 160), ("LRCX", "Technology", "반도체", 100),
    ("INTC", "Technology", "반도체", 130),
    ("MSFT", "Technology", "소프트웨어", 3300), ("ORCL", "Technology", "소프트웨어", 450),
    ("CRM", "Technology", "소프트웨어", 280), ("ADBE", "Technology", "소프트웨어", 240),
    ("NOW", "Technology", "소프트웨어", 190), ("PLTR", "Technology", "소프트웨어", 150),
    ("PANW", "Technology", "소프트웨어", 130),
    ("AAPL", "Technology", "하드웨어", 3400), ("DELL", "Technology", "하드웨어", 90),
    ("CSCO", "Technology", "통신장비", 240), ("ANET", "Technology", "통신장비", 130),
    ("ACN", "Technology", "IT서비스", 210), ("IBM", "Technology", "IT서비스", 200),
    # Communication
    ("GOOGL", "Communication", "인터넷", 2200), ("META", "Communication", "인터넷", 1300),
    ("NFLX", "Communication", "엔터", 350), ("DIS", "Communication", "엔터", 200),
    ("TMUS", "Communication", "통신", 250), ("T", "Communication", "통신", 160),
    ("VZ", "Communication", "통신", 170),
    # Consumer Cyclical
    ("AMZN", "Consumer Cyclical", "인터넷소매", 2000), ("TSLA", "Consumer Cyclical", "자동차", 800),
    ("GM", "Consumer Cyclical", "자동차", 55), ("F", "Consumer Cyclical", "자동차", 50),
    ("HD", "Consumer Cyclical", "홈improve", 380), ("LOW", "Consumer Cyclical", "홈improve", 140),
    ("MCD", "Consumer Cyclical", "외식", 220), ("SBUX", "Consumer Cyclical", "외식", 100),
    ("NKE", "Consumer Cyclical", "의류", 110),
    # Healthcare
    ("LLY", "Healthcare", "제약", 800), ("JNJ", "Healthcare", "제약", 400),
    ("ABBV", "Healthcare", "제약", 350), ("MRK", "Healthcare", "제약", 300),
    ("PFE", "Healthcare", "제약", 150), ("BMY", "Healthcare", "제약", 110),
    ("UNH", "Healthcare", "보험", 480), ("CVS", "Healthcare", "보험", 80),
    ("ABT", "Healthcare", "의료기기", 200), ("MDT", "Healthcare", "의료기기", 110),
    ("SYK", "Healthcare", "의료기기", 130),
    ("TMO", "Healthcare", "진단", 210), ("DHR", "Healthcare", "진단", 170),
    # Financial
    ("JPM", "Financial", "은행", 600), ("BAC", "Financial", "은행", 300),
    ("WFC", "Financial", "은행", 230), ("C", "Financial", "은행", 130),
    ("V", "Financial", "카드", 550), ("MA", "Financial", "카드", 450),
    ("AXP", "Financial", "카드", 180),
    ("BRK-B", "Financial", "보험", 950), ("BLK", "Financial", "자산운용", 150),
    ("GS", "Financial", "투자은행", 160), ("MS", "Financial", "투자은행", 160),
    # Consumer Defensive
    ("WMT", "Consumer Defensive", "유통", 600), ("COST", "Consumer Defensive", "유통", 380),
    ("KO", "Consumer Defensive", "음료", 290), ("PEP", "Consumer Defensive", "음료", 240),
    ("PG", "Consumer Defensive", "생활용품", 380), ("PM", "Consumer Defensive", "담배", 170),
    # Energy
    ("XOM", "Energy", "석유·가스", 500), ("CVX", "Energy", "석유·가스", 280),
    ("COP", "Energy", "석유·가스", 130),
    # Industrials
    ("BA", "Industrials", "항공방산", 130), ("RTX", "Industrials", "항공방산", 160),
    ("LMT", "Industrials", "항공방산", 110), ("CAT", "Industrials", "중장비", 180),
    ("DE", "Industrials", "중장비", 120), ("GE", "Industrials", "산업기계", 260),
    ("HON", "Industrials", "산업기계", 140), ("UNP", "Industrials", "철도", 140),
    # Utilities / Materials / Real Estate
    ("NEE", "Utilities", "전력", 160), ("DUK", "Utilities", "전력", 90),
    ("SO", "Utilities", "전력", 90),
    ("LIN", "Materials", "화학", 230),
    ("AMT", "Real Estate", "리츠", 100), ("PLD", "Real Estate", "리츠", 110),
]


def _fetch_us() -> list[dict]:
    """미국 종목 등락률 조회.

    2026-08-05: 캐시 손상으로 85개 전부 조회 실패했는데도 등락률이 조용히 0.0 으로
    채워져 '전 종목 0%' 히트맵이 발행됐다. → 청크 분할·재시도로 복원력을 높이고,
    그래도 대부분 실패하면 예외를 던져 카드 자체를 생략시킨다(잘못된 그림보다 없는 게 낫다)."""
    import time
    import yfinance as yf

    symbols = [s[0] for s in _US_STOCKS]

    def _download(syms: list[str]) -> dict:
        """{심볼: 등락률} — 실패분은 아예 키를 넣지 않는다."""
        out: dict[str, float] = {}
        try:
            # period="2d" 는 휴장·날짜전환 시 유효봉이 1개뿐이라 계산 불가 → 넉넉히 받는다
            data = yf.download(syms, period="7d", interval="1d",
                               progress=False, auto_adjust=True)
        except Exception:
            return out
        if data is None or data.empty or "Close" not in data.columns:
            return out
        close = data["Close"]
        for s in syms:
            try:
                col = (close[s] if hasattr(close, "columns") else close).dropna()
                if len(col) >= 2 and float(col.iloc[-2]) != 0:
                    out[s] = round((float(col.iloc[-1]) / float(col.iloc[-2]) - 1) * 100, 2)
            except Exception:
                continue
        return out

    changes: dict[str, float] = {}
    for i in range(0, len(symbols), 25):        # 청크 분할 — 캐시 잠금·스로틀 완화
        changes.update(_download(symbols[i:i + 25]))
        time.sleep(0.3)

    missing = [s for s in symbols if s not in changes]
    if missing:                                  # 누락분 1회 재시도
        time.sleep(2)
        for i in range(0, len(missing), 10):
            changes.update(_download(missing[i:i + 10]))
            time.sleep(0.3)

    got = len(changes)
    if got < len(symbols) * 0.5:
        # 절반도 못 받았으면 그리지 않는다 — 0% 로 채운 가짜 히트맵 방지
        raise RuntimeError(f"미국 히트맵 데이터 부족: {got}/{len(symbols)}개만 조회됨")
    if got < len(symbols):
        print(f"  ⚠️ 미국 히트맵 일부 누락: {len(symbols) - got}개 제외하고 렌더", flush=True)

    return [{"label": sym, "value": float(weight), "change": changes[sym],
             "sector": sector, "industry": industry}
            for sym, sector, industry, weight in _US_STOCKS if sym in changes]


_CRYPTO_EXCLUDE = {
    "USDT", "USDC", "DAI", "BUSD", "TUSD", "USDS", "USDE", "FDUSD", "PYUSD", "USD1",
    "USDG", "USDD", "USDP", "GUSD", "USDY", "USDX", "USYC", "EURC", "BSC-USD",
    "WBTC", "WETH", "STETH", "WSTETH", "WEETH", "WBT", "RSETH", "CBBTC", "LBTC",
    "SOLVBTC", "BNSOL", "JITOSOL", "RETH",
}

# 코인 → 카테고리
_CRYPTO_CAT = {
    "BTC": "레이어1", "ETH": "레이어1", "SOL": "레이어1", "BNB": "레이어1", "ADA": "레이어1",
    "AVAX": "레이어1", "TRX": "레이어1", "TON": "레이어1", "NEAR": "레이어1", "APT": "레이어1",
    "SUI": "레이어1", "SEI": "레이어1", "HBAR": "레이어1", "DOT": "레이어1", "ATOM": "레이어1",
    "ICP": "레이어1", "KAS": "레이어1", "TIA": "레이어1",
    "XRP": "결제", "LTC": "결제", "BCH": "결제", "XLM": "결제",
    "AAVE": "디파이", "UNI": "디파이", "LINK": "디파이", "MKR": "디파이", "LDO": "디파이",
    "CRV": "디파이", "ENA": "디파이", "PENDLE": "디파이",
    "DOGE": "밈", "SHIB": "밈", "PEPE": "밈", "WIF": "밈", "BONK": "밈", "FLOKI": "밈",
    "TAO": "AI", "FET": "AI", "RENDER": "AI", "RNDR": "AI", "NEARAI": "AI",
    "XMR": "프라이버시", "ZEC": "프라이버시",
    "OP": "레이어2", "ARB": "레이어2", "MATIC": "레이어2", "POL": "레이어2", "IMX": "레이어2",
    "CRO": "거래소", "OKB": "거래소", "LEO": "거래소", "BGB": "거래소", "GT": "거래소", "HYPE": "거래소",
}


def _fetch_crypto(top_n: int = 32) -> list[dict]:
    import requests
    r = requests.get(
        "https://api.coingecko.com/api/v3/coins/markets",
        params={"vs_currency": "usd", "order": "market_cap_desc",
                "per_page": 60, "page": 1, "price_change_percentage": "24h"},
        timeout=20,
    )
    data = r.json()
    rows = []
    for c in data:
        sym = (c.get("symbol") or "").upper()
        if sym in _CRYPTO_EXCLUDE:
            continue
        cap = c.get("market_cap") or 0
        chg = c.get("price_change_percentage_24h")
        if not cap:
            continue
        rows.append({
            "label": sym,
            "value": float(cap),
            "change": round(float(chg), 2) if chg is not None else 0.0,
            "category": _CRYPTO_CAT.get(sym, "기타"),
        })
        if len(rows) >= top_n:
            break
    return rows


# ─── 공개 API ──────────────────────────────────────────────

def build_heatmap_html(market: str, date_str: str, market_label: str,
                       up: str, down: str, bar_bg: str, accent: str) -> str | None:
    """시장별 데이터 수집 → 2단계 중첩 트리맵 카드 HTML. 실패 시 None."""
    try:
        if market == "us":
            items = _fetch_us()
            groups = _nest(items, [lambda i: i["sector"], lambda i: i["industry"]])
            title, sub = "🗺️ 미국 증시 히트맵", "S&P 대형주 · 섹터·산업별"
        elif market == "crypto":
            items = _fetch_crypto()
            groups = _nest(items, [lambda i: i["category"]])
            title, sub = "🗺️ 암호화폐 히트맵", "시총 상위 · 카테고리별 · 24h"
        else:
            items = _fetch_kr()
            groups = _nest(items, [lambda i: i["super"], lambda i: i["sector"]])
            title, sub = "🗺️ 국내 증시 히트맵", "시총 상위 · 섹터·산업별"
    except Exception as e:
        print(f"  ⚠️ 히트맵 데이터 수집 실패: {e}", flush=True)
        return None

    items = [it for it in items if it.get("value", 0) > 0]
    if len(items) < 3:
        return None

    body = "".join(_render_groups(groups, 0, 0, _W, _H, up, down, 0))

    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{
  font-family:'Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR',sans-serif;
  background:linear-gradient(145deg,#0D1117 0%,#161B27 55%,#0D1B2A 100%);
  color:#E2E8F0; width:820px; padding:0 0 28px 0;
}}
.brand-bar {{
  display:flex; justify-content:space-between; align-items:center;
  padding:11px 28px; background:{bar_bg}; border-bottom:2px solid {accent}; margin-bottom:22px;
}}
.brand-name {{ font-size:13px; font-weight:900; letter-spacing:0.5px; }}
.brand-market {{ font-size:12px; font-weight:700; color:rgba(255,255,255,0.75); }}
.brand-dt {{ font-size:11px; color:rgba(255,255,255,0.45); text-align:right; }}
.inner {{ padding:0 28px; }}
.sec {{
  font-size:11px; font-weight:700; color:#718096; letter-spacing:1px;
  display:flex; align-items:center; gap:7px; margin-bottom:14px;
}}
.sec::before {{ content:''; width:3px; height:12px; background:{accent}; border-radius:2px; }}
.subnote {{ font-size:10px; color:#4A5568; margin-left:auto; letter-spacing:0; font-weight:500; }}
.map {{ position:relative; width:{_W}px; height:{_H}px; }}
.g0 {{ position:absolute; border:1.5px solid rgba(0,0,0,0.55); border-radius:3px; }}
.g1 {{ position:absolute; border:1px solid rgba(0,0,0,0.35); border-radius:2px; }}
.gh0 {{
  position:absolute; font-size:10px; font-weight:800; color:rgba(255,255,255,0.62);
  letter-spacing:0.5px; text-transform:uppercase; display:flex; align-items:center;
  padding-left:3px; overflow:hidden; white-space:nowrap;
}}
.gh1 {{
  position:absolute; font-size:8px; font-weight:700; color:rgba(255,255,255,0.42);
  letter-spacing:0.2px; display:flex; align-items:center;
  padding-left:2px; overflow:hidden; white-space:nowrap;
}}
.tile {{
  position:absolute; border-radius:2px; display:flex; flex-direction:column;
  align-items:center; justify-content:center; overflow:hidden; text-align:center;
  box-shadow:inset 0 0 0 1px rgba(0,0,0,0.18);
}}
.tn {{ font-weight:800; color:#FFFFFF; line-height:1.04; letter-spacing:-0.3px;
      text-shadow:0 1px 2px rgba(0,0,0,0.4); }}
.tc {{ font-weight:700; color:rgba(255,255,255,0.92); line-height:1.1; margin-top:1px;
      text-shadow:0 1px 2px rgba(0,0,0,0.4); }}
.legend {{ display:flex; align-items:center; gap:4px; margin-top:14px; font-size:10px; color:#718096; }}
.lgswatch {{ width:16px; height:9px; border-radius:2px; }}
</style></head><body>

<div class="brand-bar">
  <div><div class="brand-name">잡다한정보들</div></div>
  <div class="brand-market">{market_label} 히트맵</div>
  <div class="brand-dt">{date_str}</div>
</div>

<div class="inner">
<div class="sec">{title}<span class="subnote">{sub}</span></div>
<div class="map">{body}</div>
<div class="legend">
  <span>하락</span>
  <span class="lgswatch" style="background:{down}"></span>
  <span class="lgswatch" style="background:{_tile_color(-1, up, down)}"></span>
  <span class="lgswatch" style="background:#2D3240"></span>
  <span class="lgswatch" style="background:{_tile_color(1, up, down)}"></span>
  <span class="lgswatch" style="background:{up}"></span>
  <span>상승</span>
  <span style="margin-left:auto">타일 크기 = 시가총액</span>
</div>
</div>
</body></html>"""
