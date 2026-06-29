"""
기술적 분석 차트 렌더링 — stock_detail 의 chart_data 로 PNG 생성.

일봉·주봉·월봉을 각각 그려 세로로 합친 한 장의 이미지를 반환한다.
메인 패널: 캔들 + 이동평균(20/60) + 일목균형표(구름·전환·기준·후행)
           + 매물대(가격대별 거래량·POC) + 추세 채널(빗각) + 지지/저항대(zone)
보조 패널: 거래량 / RSI / MACD
색상: 국내=빨강(상승)/파랑(하락), 미국·크립토=초록(상승)/빨강(하락)
"""

import io
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
from PIL import Image, ImageDraw, ImageFont

# PIL 헤더용 한글 TTF
_FONT_FILE = next((p for p in (
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
) if os.path.exists(p)), None)

# 타임프레임별 헤더 (라벨, 영문, 색)
_TF_HEADER = {
    "일봉": ("일봉 차트", "DAILY", "#3182CE"),
    "주봉": ("주봉 차트", "WEEKLY", "#805AD5"),
    "월봉": ("월봉 차트", "MONTHLY", "#0E7490"),
}


def _hx(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _header_band(tf_label: str, width: int, height: int = 60) -> Image.Image:
    label, eng, color = _TF_HEADER.get(tf_label, (tf_label, "", "#3182CE"))
    c = _hx(color)
    img = Image.new("RGB", (width, height), (20, 27, 38))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 7, height], fill=c)                  # 좌측 액센트 바
    d.rectangle([0, height - 2, width, height], fill=c)     # 하단 라인
    try:
        f_main = ImageFont.truetype(_FONT_FILE, 30) if _FONT_FILE else ImageFont.load_default()
        f_sub = ImageFont.truetype(_FONT_FILE, 16) if _FONT_FILE else ImageFont.load_default()
    except Exception:
        f_main = f_sub = ImageFont.load_default()
    d.text((26, height // 2), label, font=f_main, fill=(255, 255, 255), anchor="lm")
    main_w = d.textlength(label, font=f_main)
    d.text((26 + main_w + 14, height // 2 + 4), eng, font=f_sub,
           fill=(c[0] + (255 - c[0]) // 2, c[1] + (255 - c[1]) // 2, c[2] + (255 - c[2]) // 2),
           anchor="lm")
    return img

# 한글 폰트 (macOS) — 실제 설치된 폰트 중 선택
from matplotlib import font_manager as _fm
_AVAIL = {f.name for f in _fm.fontManager.ttflist}
_KFONT = next((f for f in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic",
                           "Malgun Gothic", "Noto Sans KR") if f in _AVAIL), "sans-serif")
matplotlib.rcParams["font.family"] = _KFONT
matplotlib.rcParams["axes.unicode_minus"] = False

_BG = "#0D1117"
_GRID = "#1E2733"
_TXT = "#E2E8F0"
_FUTURE = 26   # 일목 선행스팬 전방 투영 기간

# (interval, period 힌트, 라벨, 표시 봉수, 피벗 윈도우)
TIMEFRAMES = [
    ("1d", "일봉", 130, 3),
    ("1wk", "주봉", 110, 3),
    ("1mo", "월봉", 90, 2),
]


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([np.nan] * len(df), index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def _ichimoku(df: pd.DataFrame, n_ext: int) -> dict:
    high, low, close = df["High"], df["Low"], df["Close"]
    n = len(df)
    tenkan = ((high.rolling(9).max() + low.rolling(9).min()) / 2).values
    kijun = ((high.rolling(26).max() + low.rolling(26).min()) / 2).values
    span_a = ((tenkan + kijun) / 2)
    span_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).values

    def _ext(arr):
        out = np.full(n_ext, np.nan); out[:n] = arr; return out

    span_a_e = np.full(n_ext, np.nan); span_a_e[_FUTURE:_FUTURE + n] = span_a
    span_b_e = np.full(n_ext, np.nan); span_b_e[_FUTURE:_FUTURE + n] = span_b
    chikou_e = np.full(n_ext, np.nan)
    if n > _FUTURE:
        chikou_e[:n - _FUTURE] = close.values[_FUTURE:]
    return {"tenkan": _ext(tenkan), "kijun": _ext(kijun),
            "span_a": span_a_e, "span_b": span_b_e, "chikou": chikou_e}


def _volume_profile(df: pd.DataFrame, bins: int = 24):
    price = ((df["High"] + df["Low"] + df["Close"]) / 3).values
    vol = df["Volume"].fillna(0).values
    lo, hi = np.nanmin(df["Low"].values), np.nanmax(df["High"].values)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.digitize(price, edges) - 1, 0, bins - 1)
    agg = np.zeros(bins)
    for i, v in zip(idx, vol):
        agg[i] += v
    centers = (edges[:-1] + edges[1:]) / 2
    poc = centers[int(np.argmax(agg))] if agg.max() > 0 else None
    return centers, agg, poc


def _sr_zones(df: pd.DataFrame, k: int = 3, tol: float = 0.02, n_zones: int = 4):
    """피벗 고/저점을 군집화해 지지·저항대(zone) 산출."""
    highs, lows = df["High"].values, df["Low"].values
    n = len(df)
    pivots = []
    for i in range(k, n - k):
        if highs[i] == highs[i - k:i + k + 1].max():
            pivots.append(highs[i])
        if lows[i] == lows[i - k:i + k + 1].min():
            pivots.append(lows[i])
    if not pivots:
        return []
    pivots.sort()
    clusters, cur = [], [pivots[0]]
    for p in pivots[1:]:
        if abs(p - cur[-1]) / cur[-1] <= tol:
            cur.append(p)
        else:
            clusters.append(cur); cur = [p]
    clusters.append(cur)
    zones = []
    for c in clusters:
        lo, hi = min(c), max(c)
        center = sum(c) / len(c)
        if hi == lo:
            pad = center * 0.004
            lo, hi = lo - pad, hi + pad
        zones.append({"lo": lo, "hi": hi, "center": center, "touches": len(c)})
    zones.sort(key=lambda z: z["touches"], reverse=True)
    return zones[:n_zones]


def _pitchfork(df: pd.DataFrame, k: int = 3):
    """앤드루스 피치포크: 교대 스윙 피벗 3개로 중심선·평행선 산출.
    반환 (x0,y0,x1,y1,x2,y2,slope) — 그리기는 호출부에서."""
    highs, lows = df["High"].values, df["Low"].values
    n = len(df)
    piv = []
    for i in range(k, n - k):
        if highs[i] == highs[i - k:i + k + 1].max():
            piv.append(("H", i, float(highs[i])))
        if lows[i] == lows[i - k:i + k + 1].min():
            piv.append(("L", i, float(lows[i])))
    if len(piv) < 3:
        return None
    piv.sort(key=lambda p: p[1])
    # 고/저 교대 시퀀스로 정리 (연속 동일 타입은 더 극단값만 유지)
    alt = []
    for p in piv:
        if alt and alt[-1][0] == p[0]:
            if (p[0] == "H" and p[2] > alt[-1][2]) or (p[0] == "L" and p[2] < alt[-1][2]):
                alt[-1] = p
        else:
            alt.append(p)
    if len(alt) < 3:
        return None
    P0, P1, P2 = alt[-3], alt[-2], alt[-1]
    x0, y0 = P0[1], P0[2]
    x1, y1 = P1[1], P1[2]
    x2, y2 = P2[1], P2[2]
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    if mx == x0:
        return None
    slope = (my - y0) / (mx - x0)
    return x0, y0, x1, y1, x2, y2, slope


def _pitchfork_major(df: pd.DataFrame, k: int = 3):
    """최대 스윙 우선: 전 구간 최저↔최고를 지배 스윙(P0·P1)으로,
    P1 이후 반대방향 극단을 P2로 잡아 '큰 그림' 피치포크 산출."""
    h, l = df["High"].values, df["Low"].values
    n = len(df)
    if n < 2 * k + 3:
        return None
    lo_i, hi_i = int(np.argmin(l)), int(np.argmax(h))
    if lo_i < hi_i:
        (x0, y0), (x1, y1), p1_high = (lo_i, float(l[lo_i])), (hi_i, float(h[hi_i])), True
    else:
        (x0, y0), (x1, y1), p1_high = (hi_i, float(h[hi_i])), (lo_i, float(l[lo_i])), False
    j0 = x1 + 1
    if j0 >= n:
        return None
    if p1_high:
        seg = l[j0:]; x2, y2 = j0 + int(np.argmin(seg)), float(seg.min())
    else:
        seg = h[j0:]; x2, y2 = j0 + int(np.argmax(seg)), float(seg.max())
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    if mx == x0:
        return None
    return x0, y0, x1, y1, x2, y2, (my - y0) / (mx - x0)


def _render_single(detail: dict, market: str, tf_label: str,
                   max_bars: int, pivot_k: int) -> bytes:
    cd = detail.get("chart_data") or []
    if len(cd) < 20:
        raise ValueError("차트 데이터 부족")

    df = pd.DataFrame(cd)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low",
                            "close": "Close", "volume": "Volume"})
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) > max_bars:
        df = df.iloc[-max_bars:]

    n = len(df)
    is_kr = market.lower() in ("kr", "kospi", "kosdaq")
    is_crypto = market.lower() == "crypto" or str(detail.get("symbol", "")).upper().endswith("-USD")
    up_c, down_c = ("#F56565", "#3B82F6") if is_kr else ("#26A69A", "#EF5350")

    last = df.index[-1]
    if is_crypto:
        future_idx = pd.date_range(last + pd.Timedelta(days=1), periods=_FUTURE, freq="D")
    elif "월" in tf_label:
        future_idx = pd.date_range(last, periods=_FUTURE + 1, freq="MS")[1:]
    elif "주" in tf_label:
        future_idx = pd.date_range(last, periods=_FUTURE + 1, freq="W")[1:]
    else:
        future_idx = pd.bdate_range(last + pd.Timedelta(days=1), periods=_FUTURE)
    ext_idx = df.index.append(future_idx)
    n_ext = len(ext_idx)
    dfx = df.reindex(ext_idx)

    ich = _ichimoku(df, n_ext)

    mc = mpf.make_marketcolors(up=up_c, down=down_c, edge="inherit", wick="inherit", volume="in")
    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds", marketcolors=mc,
        facecolor=_BG, figcolor=_BG, edgecolor=_GRID, gridcolor=_GRID, gridstyle=":",
        rc={"axes.labelcolor": _TXT, "xtick.color": _TXT, "ytick.color": _TXT,
            "axes.edgecolor": _GRID, "text.color": _TXT, "axes.titlecolor": _TXT,
            "figure.facecolor": _BG, "savefig.facecolor": _BG, "font.family": _KFONT})

    def _reext(col):
        return _num(df, col).reindex(ext_idx)

    aps = []
    for col, color in (("ma20", "#F6AD55"), ("ma60", "#A78BFA")):
        s = _reext(col)
        if s.notna().sum() > 1:
            aps.append(mpf.make_addplot(s, color=color, width=0.9))
    aps.append(mpf.make_addplot(ich["tenkan"], color="#38BDF8", width=1.0))
    aps.append(mpf.make_addplot(ich["kijun"], color="#FB7185", width=1.1))
    aps.append(mpf.make_addplot(ich["chikou"], color="#9CA3AF", width=0.8, linestyle="--"))

    rsi = _reext("rsi")
    has_rsi = rsi.notna().sum() > 1
    if has_rsi:
        aps.append(mpf.make_addplot(rsi, panel=2, color="#60A5FA", width=1.1, ylabel="RSI"))
        aps.append(mpf.make_addplot(pd.Series(70, index=ext_idx), panel=2, color="#EF5350", width=0.7, linestyle="--"))
        aps.append(mpf.make_addplot(pd.Series(30, index=ext_idx), panel=2, color="#26A69A", width=0.7, linestyle="--"))

    macd, sig, hist = _reext("macd"), _reext("macd_signal"), _reext("macd_histogram")
    has_macd = macd.notna().sum() > 1
    macd_panel = 3 if has_rsi else 2
    if has_macd:
        hist_colors = [up_c if v >= 0 else down_c for v in hist.fillna(0)]
        aps.append(mpf.make_addplot(hist, panel=macd_panel, type="bar", color=hist_colors, alpha=0.6, ylabel="MACD"))
        aps.append(mpf.make_addplot(macd, panel=macd_panel, color="#60A5FA", width=1.0))
        aps.append(mpf.make_addplot(sig, panel=macd_panel, color="#F6AD55", width=1.0))

    sa, sb = ich["span_a"], ich["span_b"]
    fill = [
        dict(y1=sa, y2=sb, where=(sa >= sb), color="#22C55E", alpha=0.12, interpolate=True),
        dict(y1=sa, y2=sb, where=(sa < sb), color="#EF4444", alpha=0.12, interpolate=True),
    ]

    ratios = [6, 1.5] + ([2] if has_rsi else []) + ([2] if has_macd else [])

    name = detail.get("name", detail.get("symbol", ""))
    symbol = detail.get("symbol", "")
    price = detail.get("current_price")
    chg = detail.get("change_percent", 0)
    cur = "원" if is_kr else "$"
    price_str = (f"{price:,.0f}{cur}" if is_kr else f"{cur}{price:,.2f}") if price else ""
    title = f"\n{name} ({symbol})   {price_str}  ({chg:+.2f}%)"

    fig, axes = mpf.plot(
        dfx, type="candle", style=style, addplot=aps, volume=True, fill_between=fill,
        panel_ratios=tuple(ratios), figratio=(16, 10), figscale=1.25,
        datetime_format="%y/%m", xrotation=0, tight_layout=True, returnfig=True,
        title=title, update_width_config=dict(candle_linewidth=0.8, candle_width=0.6),
        warn_too_much_data=10000)
    ax_main = axes[0]

    # 매물대
    vp = _volume_profile(df)
    if vp:
        centers, vols, poc = vp
        if vols.max() > 0:
            tw = ax_main.twiny()
            tw.set_xlim(0, vols.max() / 0.16)
            bh = (centers[1] - centers[0]) * 0.85 if len(centers) > 1 else None
            tw.barh(centers, vols, height=bh, color="#64748B", alpha=0.22, zorder=0)
            tw.set_xticks([])
            for sp in tw.spines.values():
                sp.set_visible(False)
            if poc is not None:
                ax_main.axhline(poc, color="#FACC15", lw=1.0, ls="-", alpha=0.7, zorder=1)

    # 빗각: 앤드루스 피치포크 — 절충(월·주봉=최대 스윙, 일봉=최근 우선)
    if "일" in tf_label:
        pf = _pitchfork(df, k=pivot_k)
    else:
        pf = _pitchfork_major(df, k=pivot_k) or _pitchfork(df, k=pivot_k)
    if pf:
        x0, y0, x1, y1, x2, y2, slope = pf
        xx = np.arange(x0, n_ext)
        ax_main.plot(xx, y0 + slope * (xx - x0), color="#F59E0B", lw=1.6, alpha=0.95, zorder=4)
        ax_main.plot(xx, y1 + slope * (xx - x1), color="#F59E0B", lw=1.0, ls="--", alpha=0.6, zorder=4)
        ax_main.plot(xx, y2 + slope * (xx - x2), color="#F59E0B", lw=1.0, ls="--", alpha=0.6, zorder=4)
        ax_main.scatter([x0, x1, x2], [y0, y1, y2], color="#FBBF24", s=22, zorder=5)

    # 지지·저항대 (zone)
    zones = _sr_zones(df, k=pivot_k)
    for z in zones:
        is_res = z["center"] >= (price or z["center"])
        col = "#EF5350" if is_res else "#26A69A"
        ax_main.axhspan(z["lo"], z["hi"], color=col, alpha=0.13, zorder=0)
        ax_main.axhline(z["center"], color=col, lw=0.7, ls="--", alpha=0.55, zorder=1)
        lbl = f"{'저항' if is_res else '지지'} {z['center']:,.0f}" if is_kr else f"{'저항' if is_res else '지지'} {z['center']:,.1f}"
        ax_main.text(0.995, z["center"], lbl, transform=ax_main.get_yaxis_transform(),
                     color=col, fontsize=7.5, va="center", ha="right", alpha=0.9,
                     bbox=dict(boxstyle="round,pad=0.1", fc="#0D1117", ec="none", alpha=0.5))

    # 범례
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend = [
        Line2D([0], [0], color="#F6AD55", lw=1.2, label="MA20"),
        Line2D([0], [0], color="#A78BFA", lw=1.2, label="MA60"),
        Line2D([0], [0], color="#38BDF8", lw=1.2, label="전환선"),
        Line2D([0], [0], color="#FB7185", lw=1.2, label="기준선"),
        Patch(facecolor="#22C55E", alpha=0.35, label="일목 구름"),
        Line2D([0], [0], color="#F59E0B", lw=1.3, label="피치포크"),
        Line2D([0], [0], color="#FACC15", lw=1.0, label="POC"),
        Patch(facecolor="#EF5350", alpha=0.3, label="저항대"),
        Patch(facecolor="#26A69A", alpha=0.3, label="지지대"),
    ]
    ax_main.legend(handles=legend, loc="upper right", fontsize=7, facecolor="#0D1117",
                   edgecolor="#1E2733", labelcolor=_TXT, framealpha=0.78, ncol=2)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=_BG, pad_inches=0.2)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def render_technical_chart(detail: dict, market: str = "us") -> bytes:
    """단일(일봉) 차트 — 하위호환."""
    return _render_single(detail, market, "일봉", 130, 3)


def render_multi_timeframe(details_by_tf: dict, market: str = "us") -> bytes:
    """일봉·주봉·월봉 차트를 세로로 합쳐 한 장으로 반환.

    details_by_tf: {"1d": detail, "1wk": detail, "1mo": detail}
    """
    rendered = []  # (label, Image)
    for interval, label, max_bars, pk in TIMEFRAMES:
        detail = details_by_tf.get(interval)
        if not detail or "error" in detail:
            continue
        try:
            png = _render_single(detail, market, label, max_bars, pk)
            rendered.append((label, Image.open(io.BytesIO(png)).convert("RGB")))
        except Exception:
            continue
    if not rendered:
        raise ValueError("차트 생성 실패")

    w = max(im.width for _, im in rendered)
    head_h = 60
    gap = 10
    # 각 차트 = 헤더 띠 + 차트 이미지
    blocks = []
    for label, im in rendered:
        block = Image.new("RGB", (w, head_h + im.height), (13, 17, 23))
        block.paste(_header_band(label, w, head_h), (0, 0))
        block.paste(im, ((w - im.width) // 2, head_h))
        blocks.append(block)

    if len(blocks) == 1:
        out = io.BytesIO(); blocks[0].save(out, format="PNG"); out.seek(0); return out.read()

    total_h = sum(b.height for b in blocks) + gap * (len(blocks) - 1)
    canvas = Image.new("RGB", (w, total_h), (13, 17, 23))
    y = 0
    for b in blocks:
        canvas.paste(b, (0, y))
        y += b.height + gap
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    out.seek(0)
    return out.read()
