"""
암호화폐 핫·신규·밈 시그널 수집 (무료 소스, 키 불필요).

  · 트렌딩(검색 급상승)  : CoinGecko /search/trending
  · 밈코인 무버         : CoinGecko meme-token 카테고리
  · 거래량 동반 급등 알트 : CoinGecko /coins/markets (거래량·등락 필터)
  · 신규 상장(한국 촉매)  : 업비트 공지 API

crypto_briefing 프롬프트에 주입할 컨텍스트 문자열을 제공한다.
실패한 소스는 조용히 건너뜀(브리핑 자체는 계속 진행).
"""

import requests

_CG = "https://api.coingecko.com/api/v3"
_UA = {"User-Agent": "Mozilla/5.0"}
_STABLE = {
    "USDT", "USDC", "DAI", "BUSD", "TUSD", "USDS", "USDE", "FDUSD", "PYUSD",
    "USD1", "USDG", "USDD", "USDP", "GUSD", "WBTC", "WETH", "STETH",
}


def _get(url, **params):
    try:
        return requests.get(url, params=params or None, timeout=20, headers=_UA).json()
    except Exception:
        return None


def fetch_signals() -> dict:
    out = {"trending": [], "meme": [], "gainers": [], "upbit": []}

    # ① 트렌딩 (검색 급상승)
    d = _get(f"{_CG}/search/trending")
    for c in (d or {}).get("coins", [])[:8]:
        i = c.get("item", {})
        sym = (i.get("symbol") or "").upper()
        if sym in ("BTC", "ETH") or sym in _STABLE:
            continue
        chg = ((i.get("data") or {}).get("price_change_percentage_24h") or {}).get("usd")
        out["trending"].append({"sym": sym, "chg": chg, "rank": i.get("market_cap_rank")})

    # ② 밈코인 24h
    d = _get(f"{_CG}/coins/markets", vs_currency="usd", category="meme-token",
             order="market_cap_desc", per_page=20, page=1, price_change_percentage="24h")
    ms = sorted(
        [c for c in (d or []) if (c.get("symbol") or "").upper() not in _STABLE],
        key=lambda x: (x.get("price_change_percentage_24h") or -999), reverse=True,
    )
    out["meme"] = [{"sym": c["symbol"].upper(),
                    "chg": c.get("price_change_percentage_24h") or 0.0,
                    "mcap": c.get("market_cap") or 0} for c in ms]

    # ④ 거래량 동반 급등 알트 (거래량 > $10M, 24h > +5%)
    d = _get(f"{_CG}/coins/markets", vs_currency="usd", order="market_cap_desc",
             per_page=250, page=1, price_change_percentage="24h")
    g = [c for c in (d or [])
         if (c.get("total_volume") or 0) > 1e7
         and (c.get("price_change_percentage_24h") or 0) > 5
         and (c.get("symbol") or "").upper() not in _STABLE]
    g.sort(key=lambda x: x["price_change_percentage_24h"], reverse=True)
    out["gainers"] = [{"sym": c["symbol"].upper(),
                       "chg": c["price_change_percentage_24h"],
                       "vol": c.get("total_volume") or 0,
                       "rank": c.get("market_cap_rank")} for c in g[:8]]

    # ⑤ 업비트 신규 상장 (한국 촉매) — 브리핑 전날/당일 상장만 (며칠 지난 건 제외)
    from datetime import datetime, timedelta, timezone as _tz
    KST = _tz(timedelta(hours=9))
    now_kst = datetime.now(KST)
    # "전날 상장" 기준: 어제 00:00(KST) 이후 공지만 포함 (그 이전은 제외)
    cutoff = (now_kst - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)

    d = _get("https://api-manager.upbit.com/api/v1/announcements",
             os="web", page=1, per_page=20, category="trade")
    seen = set()
    for n in ((d or {}).get("data", {}) or {}).get("notices", []):
        t = n.get("title", "")
        if "신규 거래지원" not in t:
            continue
        # 상장 공지 날짜 필터 — first_listed_at(KST) 이 cutoff 이후여야 함
        raw = n.get("first_listed_at") or n.get("listed_at")
        if not raw:
            continue
        try:
            listed = datetime.fromisoformat(raw)
            if listed.tzinfo is None:
                listed = listed.replace(tzinfo=KST)
        except (ValueError, TypeError):
            continue
        if listed < cutoff:
            continue
        name = t.split("(")[0].strip()
        # 잡음 제거: 코인명만 (마켓/안내 등 키워드·과도한 길이 배제)
        if not name or len(name) > 12 or any(k in name for k in ("마켓", "안내", "거래지원")):
            continue
        if name not in seen:
            seen.add(name)
            out["upbit"].append({"name": name, "date": listed.strftime("%m/%d")})
    return out


def signals_context() -> str:
    """프롬프트 주입용 컨텍스트 문자열. 데이터 없으면 빈 문자열."""
    try:
        s = fetch_signals()
    except Exception:
        return ""
    lines = []
    if s["trending"]:
        lines.append("[트렌딩(검색 급상승)] " + ", ".join(
            f"{t['sym']}({t['chg']:+.0f}%)" if isinstance(t["chg"], (int, float)) else t["sym"]
            for t in s["trending"][:6]))
    if s["meme"]:
        # 급등 상위 + 급락 하위(가장 크게 빠진 것) 둘 다 노출 — 이유 규명 대상
        movers = [m for m in s["meme"] if isinstance(m["chg"], (int, float))]
        up = [m for m in movers if m["chg"] > 0][:5]
        dn = [m for m in sorted(movers, key=lambda x: x["chg"]) if m["chg"] < -5][:3]
        if up:
            lines.append("[밈코인 급등 24h] " + ", ".join(f"{m['sym']}({m['chg']:+.1f}%)" for m in up))
        if dn:
            lines.append("[밈코인 급락 24h] " + ", ".join(f"{m['sym']}({m['chg']:+.1f}%)" for m in dn))
    if s["gainers"]:
        lines.append("[거래량 동반 급등 알트] " + ", ".join(
            f"{g['sym']}(+{g['chg']:.0f}%, vol ${g['vol']/1e6:.0f}M)" for g in s["gainers"][:6]))
    if s["upbit"]:
        lines.append("[업비트 신규 상장(전날/당일)] " + ", ".join(
            f"{u['name']}({u.get('date','')})" if u.get("date") else u["name"]
            for u in s["upbit"][:6]))
    return "\n".join(lines)


if __name__ == "__main__":
    print(signals_context())
