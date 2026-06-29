"""
종목 분석 요약 카드 — 핵심 지표·시그널·멀티타임프레임·종합판단을 한 장 PNG로.

stock_analysis.run() 에서 호출. kospi_card._shot(Playwright) 재사용.
"""

import html as _html
from datetime import datetime
from pathlib import Path

from kospi_card import _shot

_UP = "#68D391"     # 강세(초록)
_DOWN = "#FC8181"   # 약세(빨강)
_NEU = "#A0AEC0"    # 중립(회색)


def _last_valid(cd: list, key: str):
    for row in reversed(cd):
        v = row.get(key)
        if v is not None:
            return v
    return None


def _signals(detail: dict, adv: dict, tf: dict) -> tuple[list[dict], str, str]:
    """시그널 목록 + 종합판단(label, color) 반환."""
    cd = detail.get("chart_data") or []
    price = detail.get("current_price")
    sigs = []
    score = 0

    # 일봉 추세 (이평 배열)
    d = tf.get("daily", "")
    s = _UP if "정배열" in d else (_DOWN if "역배열" in d else _NEU)
    score += 1 if s == _UP else (-1 if s == _DOWN else 0)
    sigs.append({"k": "추세(이평)", "v": d or "—", "c": s})

    # 주봉 추세
    w = tf.get("weekly") or "—"
    sw = _UP if ("정배열" in w or "상승" in w) else (_DOWN if ("역배열" in w or "하락" in w) else _NEU)
    score += 1 if sw == _UP else (-1 if sw == _DOWN else 0)
    sigs.append({"k": "주봉 추세", "v": w, "c": sw})

    # 일목 구름
    if price and "cloud_top" in adv:
        if price > adv["cloud_top"]:
            cl, sc = "구름 위(강세)", _UP
        elif price < adv["cloud_bottom"]:
            cl, sc = "구름 아래(약세)", _DOWN
        else:
            cl, sc = "구름 안(모호)", _NEU
        score += 1 if sc == _UP else (-1 if sc == _DOWN else 0)
        sigs.append({"k": "일목균형표", "v": cl, "c": sc})

    # MACD
    hist = _last_valid(cd, "macd_histogram")
    if hist is not None:
        if hist > 0:
            mv, mc = "골든크로스", _UP
        elif hist < 0:
            mv, mc = "데드크로스", _DOWN
        else:
            mv, mc = "중립", _NEU
        score += 1 if mc == _UP else (-1 if mc == _DOWN else 0)
        sigs.append({"k": "MACD", "v": mv, "c": mc})

    # RSI (정보성 — 점수 미반영)
    rsi = detail.get("rsi")
    if rsi is not None:
        if rsi < 30:
            rv, rc = f"{rsi:.0f} 과매도", _UP
        elif rsi > 70:
            rv, rc = f"{rsi:.0f} 과매수", _DOWN
        else:
            rv, rc = f"{rsi:.0f} 중립", _NEU
        sigs.append({"k": "RSI(14)", "v": rv, "c": rc})

    # 추세채널(빗각)
    if "trend_dir" in adv:
        td = adv["trend_dir"]
        tc = _UP if td == "상승" else (_DOWN if td == "하락" else _NEU)
        score += 1 if tc == _UP else (-1 if tc == _DOWN else 0)
        sigs.append({"k": "추세채널", "v": f"{td} · 채널 {adv.get('channel_pos', '중단')} · {adv.get('slope_pct', 0):+.1f}%/일", "c": tc})

    if score >= 2:
        verdict, vcolor = "강세 우위", _UP
    elif score <= -2:
        verdict, vcolor = "약세 우위", _DOWN
    else:
        verdict, vcolor = "중립 / 관망", _NEU
    return sigs, verdict, vcolor


def _trend_svg(series: list, is_kr: bool, w: int = 760, h: int = 160) -> tuple[str, str]:
    """장기 추세 SVG + 기간 라벨 반환. series=[(date, close), ...]"""
    series = [(d, c) for d, c in series if c is not None]
    if len(series) < 5:
        return "", ""
    closes = [c for _, c in series]
    mn, mx = min(closes), max(closes)
    rng = (mx - mn) or (abs(mn) * 0.01) or 1
    n = len(closes)
    pad_t, pad_b = 16, 26
    uh = h - pad_t - pad_b

    def sx(i): return i / (n - 1) * w
    def sy(c): return pad_t + (1 - (c - mn) / rng) * uh

    pts = " ".join(f"{sx(i):.1f},{sy(c):.1f}" for i, c in enumerate(closes))
    first, last = closes[0], closes[-1]
    chg = (last / first - 1) * 100 if first else 0
    color = _UP if last >= first else _DOWN
    fill = f"0,{h - pad_b} {pts} {w:.1f},{h - pad_b}"
    lx, ly = sx(n - 1), sy(last)
    hi_i, lo_i = closes.index(mx), closes.index(mn)

    # 기간 라벨
    try:
        d0 = datetime.fromisoformat(series[0][0][:10])
        d1 = datetime.fromisoformat(series[-1][0][:10])
        years = (d1 - d0).days / 365.25
        span = f"{years:.1f}년" if years < 4.8 else "5년"
        range_lbl = f"{d0.strftime('%y.%m')} ~ {d1.strftime('%y.%m')}"
    except Exception:
        span, range_lbl = "장기", ""

    def pl(v):
        return f"{v:,.0f}" if is_kr else f"{v:,.1f}"

    svg = f"""<svg width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg">
  <defs><linearGradient id="tg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="{color}" stop-opacity="0.28"/>
    <stop offset="100%" stop-color="{color}" stop-opacity="0.02"/></linearGradient></defs>
  <polygon points="{fill}" fill="url(#tg)"/>
  <polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"
            stroke-linejoin="round" stroke-linecap="round"/>
  <circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{color}"/>
  <text x="{sx(hi_i):.1f}" y="{sy(mx) - 5:.1f}" fill="#A0AEC0" font-size="10"
        text-anchor="middle">고 {pl(mx)}</text>
  <text x="{sx(lo_i):.1f}" y="{sy(mn) + 14:.1f}" fill="#A0AEC0" font-size="10"
        text-anchor="middle">저 {pl(mn)}</text>
</svg>"""
    chg_c = _UP if chg >= 0 else _DOWN
    label = (f'{span} 추세 <span style="color:#4A5568;font-weight:500">{range_lbl}</span> '
             f'<span style="color:{chg_c}">{chg:+.1f}%</span>')
    return svg, label


def _build_html(detail: dict, info: dict, adv: dict, tf: dict, date_str: str,
                trend_series: list | None = None) -> str:
    is_kr = info["kind"] == "kr"
    cur = info["currency"]

    def price(v):
        if v is None:
            return "—"
        return f"{v:,.0f}원" if is_kr else f"${v:,.2f}"

    name = _html.escape(str(detail.get("name", info["symbol"])))
    symbol = _html.escape(str(detail.get("symbol", "")))
    market = _html.escape(str(info.get("market", "")))
    chg = detail.get("change_percent", 0) or 0
    chg_c = _UP if chg >= 0 else _DOWN
    arr = "▲" if chg >= 0 else "▼"

    sigs, verdict, vcolor = _signals(detail, adv, tf)

    # 시그널 그리드
    sig_html = "".join(
        f'<div class="sig"><span class="sk">{_html.escape(s["k"])}</span>'
        f'<span class="sv" style="color:{s["c"]}">{_html.escape(str(s["v"]))}</span></div>'
        for s in sigs
    )

    # 멀티 타임프레임 배지
    def tf_badge(label, val):
        v = val or "—"
        c = _UP if ("정배열" in v or "상승" in v) else (_DOWN if ("역배열" in v or "하락" in v) else _NEU)
        return (f'<div class="tfb"><div class="tfl">{label}</div>'
                f'<div class="tfv" style="color:{c}">{_html.escape(v)}</div></div>')

    tf_html = (tf_badge("일봉", tf.get("daily"))
               + tf_badge("주봉", tf.get("weekly"))
               + tf_badge("월봉", tf.get("monthly")))

    # 지지/저항
    sr = detail.get("support_resistance") or {}
    res = " · ".join(price(x) for x in (sr.get("resistance") or [])) or "—"
    sup = " · ".join(price(x) for x in (sr.get("support") or [])) or "—"

    # 기본지표
    f = detail.get("financials") or {}
    fund_rows = []
    if not is_kr and info["kind"] == "crypto":
        b = f.get("basic", {})
        if b.get("marketCapFormatted"):
            fund_rows.append(("시가총액", b["marketCapFormatted"]))
        fund_rows.append(("52주 최고", price(detail.get("high_52w"))))
        fund_rows.append(("52주 최저", price(detail.get("low_52w"))))
    elif f.get("available"):
        b, p = f.get("basic", {}), f.get("profitability", {})
        per = b.get("trailingPE") or b.get("forwardPE")
        if per:
            fund_rows.append(("PER", f"{per:.1f}배"))
        if b.get("priceToBook"):
            fund_rows.append(("PBR", f"{b['priceToBook']:.2f}배"))
        if p.get("returnOnEquity"):
            fund_rows.append(("ROE", f"{p['returnOnEquity']:.1f}%"))
        if p.get("operatingMargin"):
            fund_rows.append(("영업이익률", f"{p['operatingMargin']:.1f}%"))
        if b.get("marketCapFormatted"):
            fund_rows.append(("시가총액", b["marketCapFormatted"]))
    if not fund_rows:
        fund_rows = [("52주 최고", price(detail.get("high_52w"))),
                     ("52주 최저", price(detail.get("low_52w")))]
    fund_html = "".join(
        f'<div class="fund"><span class="fk">{_html.escape(k)}</span>'
        f'<span class="fv">{_html.escape(str(v))}</span></div>' for k, v in fund_rows
    )

    poc_str = price(adv.get("poc")) if adv.get("poc") else "—"

    # 장기(5년) 추세 SVG
    trend_svg, trend_lbl = _trend_svg(trend_series or [], is_kr)
    trend_block = (f'<div class="sec">📉 {trend_lbl}</div>'
                   f'<div class="trend">{trend_svg}</div>') if trend_svg else ""

    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><style>
* {{ margin:0; padding:0; box-sizing:border-box; word-break:break-word; }}
body {{
  font-family:'Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR',sans-serif;
  background:linear-gradient(145deg,#0D1117 0%,#161B27 55%,#0D1B2A 100%);
  color:#E2E8F0; width:820px; padding:0 0 30px 0;
}}
.brand-bar {{ display:flex; justify-content:space-between; align-items:center;
  padding:11px 28px; background:linear-gradient(90deg,#1A365D 0%,#2A4A7F 100%);
  border-bottom:2px solid #3182CE; margin-bottom:24px; }}
.brand-name {{ font-size:13px; font-weight:900; letter-spacing:0.5px; }}
.brand-market {{ font-size:12px; font-weight:700; color:rgba(255,255,255,0.75); }}
.brand-dt {{ font-size:11px; color:rgba(255,255,255,0.45); }}
.inner {{ padding:0 28px; }}
.head {{ display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:18px; }}
.sname {{ font-size:30px; font-weight:900; letter-spacing:-1px; }}
.scode {{ font-size:13px; color:#718096; margin-left:8px; font-weight:600; }}
.smkt {{ display:inline-block; font-size:10px; color:#90CDF4; background:rgba(49,130,206,0.18);
  padding:3px 9px; border-radius:6px; margin-top:8px; font-weight:700; letter-spacing:0.5px; }}
.pricebox {{ text-align:right; }}
.price {{ font-size:30px; font-weight:900; letter-spacing:-1px; }}
.chg {{ font-size:16px; font-weight:800; margin-top:4px; }}
.verdict {{ display:flex; align-items:center; justify-content:center; gap:10px;
  background:rgba(255,255,255,0.05); border-radius:14px; padding:14px; margin-bottom:20px;
  border:1px solid rgba(255,255,255,0.08); }}
.vlabel {{ font-size:12px; color:#718096; font-weight:700; letter-spacing:1px; }}
.vval {{ font-size:24px; font-weight:900; }}
.sec {{ font-size:11px; font-weight:700; color:#718096; letter-spacing:1px;
  display:flex; align-items:center; gap:7px; margin:18px 0 12px; }}
.sec::before {{ content:''; width:3px; height:12px; background:#3182CE; border-radius:2px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:9px; }}
.sig {{ display:flex; justify-content:space-between; align-items:center;
  background:rgba(255,255,255,0.05); border-radius:10px; padding:12px 15px; }}
.sk {{ font-size:12px; color:#A0AEC0; font-weight:600; }}
.sv {{ font-size:13px; font-weight:800; text-align:right; }}
.tfrow {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:9px; }}
.tfb {{ background:rgba(255,255,255,0.05); border-radius:10px; padding:12px; text-align:center; }}
.tfl {{ font-size:11px; color:#718096; font-weight:700; margin-bottom:6px; }}
.tfv {{ font-size:13px; font-weight:800; line-height:1.3; }}
.row2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
.box {{ background:rgba(255,255,255,0.04); border-radius:12px; padding:14px 16px; }}
.boxt {{ font-size:11px; color:#718096; font-weight:700; margin-bottom:9px; letter-spacing:0.5px; }}
.srline {{ font-size:13px; margin:4px 0; }}
.srk {{ color:#A0AEC0; }}
.fund {{ display:flex; justify-content:space-between; font-size:13px; margin:5px 0; }}
.fk {{ color:#A0AEC0; }}
.fv {{ font-weight:700; }}
.pocline {{ font-size:12px; color:#FACC15; margin-top:10px; font-weight:700; }}
.trend {{ background:rgba(255,255,255,0.04); border-radius:12px; padding:10px 12px 4px; }}
.trend svg {{ display:block; width:100%; height:auto; }}
.disc {{ font-size:10px; color:#4A5568; margin-top:18px; text-align:center; }}
</style></head><body>

<div class="brand-bar">
  <div class="brand-name">잡다한정보들</div>
  <div class="brand-market">📋 종목 분석 요약</div>
  <div class="brand-dt">{date_str}</div>
</div>

<div class="inner">
  <div class="head">
    <div>
      <div><span class="sname">{name}</span><span class="scode">{symbol}</span></div>
      <div class="smkt">{market}</div>
    </div>
    <div class="pricebox">
      <div class="price">{price(detail.get('current_price'))}</div>
      <div class="chg" style="color:{chg_c}">{arr} {abs(chg):.2f}%</div>
    </div>
  </div>

  <div class="verdict">
    <span class="vlabel">종합 판단</span>
    <span class="vval" style="color:{vcolor}">{verdict}</span>
  </div>

  {trend_block}

  <div class="sec">📊 핵심 시그널</div>
  <div class="grid">{sig_html}</div>

  <div class="sec">⏱ 멀티 타임프레임 추세</div>
  <div class="tfrow">{tf_html}</div>

  <div class="sec">📐 가격대 · 기본지표</div>
  <div class="row2">
    <div class="box">
      <div class="boxt">지지 · 저항</div>
      <div class="srline"><span class="srk">저항</span> &nbsp;<span style="color:{_DOWN};font-weight:700">{res}</span></div>
      <div class="srline"><span class="srk">지지</span> &nbsp;<span style="color:{_UP};font-weight:700">{sup}</span></div>
      <div class="pocline">매물대 POC {poc_str}</div>
    </div>
    <div class="box">
      <div class="boxt">기본 지표</div>
      {fund_html}
    </div>
  </div>

  <div class="disc">⚠️ 정보 제공 목적이며 투자 권유가 아닙니다. 투자 판단과 책임은 본인에게 있습니다.</div>
</div>
</body></html>"""


async def render_summary_card(detail: dict, info: dict, adv: dict, tf: dict,
                              date_str: str, out_path: Path,
                              trend_series: list | None = None) -> Path | None:
    html = _build_html(detail, info, adv, tf, date_str, trend_series=trend_series)
    return await _shot(html, out_path)
