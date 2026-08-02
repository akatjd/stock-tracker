from fastapi import FastAPI, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import logging
from typing import Literal, Optional
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

from app.config import settings
from app.services.stock_data import stock_service
from app.models.stock import StockRSI, OversoldScanResponse, MarketType, MarketCapType, SectorType, PeriodType

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# FastAPI 앱 생성
app = FastAPI(
    title="Stock Tracker API",
    description="주식 추적 및 모니터링 API - RSI 과매도 종목 스캐너",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 스캔 결과 캐시
scan_cache = {
    "results": [],
    "is_scanning": False,
    "last_scan": None,
    "progress": 0
}


# yfinance 캐시를 백엔드 전용 경로로 분리 — 브리핑 프로세스(kospi_card·treemap)의
# yfinance와 공유 캐시를 두고 다투다 'unable to open database file' 잠금이 나던 문제 차단.
#
# 2026-08-02: 캐시를 /tmp 에 뒀더니 macOS 주기적 정리로 cookies.db 가 테이블 0개 상태로
#   깨졌고("no such table: _cookieschema"), 전체 시세 조회가 하루 종일 실패했다.
#   → OS가 건드리지 않는 ~/Library/Caches 하위로 옮기고, 시작 시 무결성 검사로 자가복구한다.
def _init_yf_cache() -> str:
    import sqlite3
    from pathlib import Path as _Path
    cache_dir = _Path.home() / "Library/Caches/stock-tracker/yf-backend"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 손상된 sqlite 캐시는 제거 — 남겨두면 yfinance가 계속 실패한다
    for db in cache_dir.glob("*.db"):
        try:
            con = sqlite3.connect(db)
            has_table = bool(con.execute(
                "select name from sqlite_master where type='table' limit 1").fetchone())
            con.close()
            if has_table:
                continue
        except Exception:
            pass
        for p in cache_dir.glob(db.name + "*"):   # .db / -wal / -shm 함께 정리
            p.unlink(missing_ok=True)
        logger.warning(f"손상된 yfinance 캐시 제거: {db.name}")
    return str(cache_dir)


try:
    import yfinance as _yf
    _YF_CACHE_DIR = _init_yf_cache()
    _yf.set_tz_cache_location(_YF_CACHE_DIR)
except Exception as _e:
    logger.warning(f"yfinance 캐시 초기화 실패(무시): {_e}")


@app.get("/")
async def root():
    """루트 엔드포인트"""
    return {
        "message": "Stock Tracker API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "scan_oversold": "/api/v1/scan/oversold",
            "scan_status": "/api/v1/scan/status"
        }
    }


@app.get("/health")
async def health_check():
    """헬스 체크"""
    return {"status": "healthy"}


@app.get("/api/v1/scan/oversold", response_model=OversoldScanResponse)
async def scan_oversold_stocks(
    market: MarketType = Query("all", description="스캔할 시장 (all, us, kr, kospi, kosdaq, nasdaq, dow)"),
    rsi_threshold: float = Query(30, description="RSI 기준값 (이하인 종목 필터링)"),
    limit: int = Query(500, description="시장당 최대 스캔 종목 수"),
    market_cap: MarketCapType = Query("all", description="시가총액 필터 (all, large, mid, small)"),
    sector: SectorType = Query("all", description="섹터 필터")
):
    """
    RSI 과매도 종목 스캔

    - **market**:
        - all: 전체 시장
        - us: 미국 전체 (NASDAQ + DOW)
        - kr: 한국 전체 (KOSPI + KOSDAQ)
        - kospi: 한국 KOSPI
        - kosdaq: 한국 KOSDAQ
        - nasdaq: 미국 NASDAQ
        - dow: 미국 다우존스 30
    - **rsi_threshold**: RSI 기준값 (기본 30)
    - **limit**: 시장당 최대 스캔 종목 수 (기본 500)
    - **market_cap**: 시가총액 필터
        - all: 전체
        - large: 대형주 (KR 10조+, US $10B+)
        - mid: 중형주 (KR 1조~10조, US $2B~$10B)
        - small: 소형주 (KR 1조 미만, US $2B 미만)
    - **sector**: 섹터 필터
        - all, technology, finance, healthcare, consumer, industrial, energy, utilities, materials, realestate, communication

    주의: 전체 시장 스캔 시 시간이 오래 걸릴 수 있습니다.
    """
    logger.info(f"Starting oversold scan: market={market}, threshold={rsi_threshold}, limit={limit}, market_cap={market_cap}, sector={sector}")

    # 동기 함수를 비동기로 실행
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as executor:
        results = await loop.run_in_executor(
            executor,
            lambda: stock_service.scan_oversold_stocks(
                market=market,
                rsi_threshold=rsi_threshold,
                limit=limit,
                market_cap_filter=market_cap,
                sector_filter=sector
            )
        )

    return OversoldScanResponse(
        stocks=results,
        total_count=len(results),
        market=market,
        rsi_threshold=rsi_threshold
    )


@app.get("/api/v1/scan/oversold/stream")
async def scan_oversold_stocks_stream(
    market: MarketType = Query("all", description="스캔할 시장"),
    rsi_threshold: float = Query(30, description="RSI 기준값"),
    limit: int = Query(500, description="시장당 최대 스캔 종목 수"),
    market_cap: MarketCapType = Query("all", description="시가총액 필터"),
    sector: SectorType = Query("all", description="섹터 필터"),
    period: PeriodType = Query("day", description="봉 타입 (day: 일봉, week: 주봉, month: 월봉)"),
    custom_stocks: Optional[str] = Query(None, description="커스텀 종목 리스트 (JSON)")
):
    """
    RSI 과매도 종목 스캔 (실시간 스트리밍)

    Server-Sent Events를 통해 스캔 진행 상황을 실시간으로 전송합니다.

    - **period**: 봉 타입
        - day: 일봉 (기본값)
        - week: 주봉
        - month: 월봉
    - **custom_stocks**: 추가로 스캔할 커스텀 종목 (JSON 형식)
    """
    # 커스텀 종목 파싱
    parsed_custom_stocks = []
    if custom_stocks:
        try:
            parsed_custom_stocks = json.loads(custom_stocks)
            logger.info(f"Custom stocks to scan: {len(parsed_custom_stocks)}")
        except json.JSONDecodeError:
            logger.warning("Failed to parse custom_stocks JSON")
    async def generate():
        logger.info(f"SSE stream started for market={market}")
        loop = asyncio.get_event_loop()

        # 진행 상황을 저장할 큐
        progress_queue = asyncio.Queue()

        # 취소 플래그
        import threading
        cancelled = threading.Event()

        def cancel_check():
            return cancelled.is_set()

        # 연결 시작 이벤트 즉시 전송
        logger.info("Sending connected event")
        yield f"data: {json.dumps({'type': 'connected', 'message': 'Scan started'})}\n\n"

        def progress_callback(current, total, symbol, market_name, found_count):
            """진행 상황 콜백"""
            if current <= 3:  # 처음 3개만 로그
                logger.info(f"Progress: {current}/{total} - {symbol} ({market_name})")
            asyncio.run_coroutine_threadsafe(
                progress_queue.put({
                    "type": "progress",
                    "current": current,
                    "total": total,
                    "symbol": symbol,
                    "market": market_name,
                    "found": found_count,
                    "percent": round((current / total) * 100, 1) if total > 0 else 0
                }),
                loop
            )

        def result_callback(result):
            """결과 발견 콜백"""
            asyncio.run_coroutine_threadsafe(
                progress_queue.put({
                    "type": "found",
                    "stock": result
                }),
                loop
            )

        def start_callback(total):
            """스캔 시작 콜백"""
            logger.info(f"Start callback: total={total}")
            asyncio.run_coroutine_threadsafe(
                progress_queue.put({
                    "type": "start",
                    "total": total
                }),
                loop
            )

        # 백그라운드에서 스캔 실행
        async def run_scan():
            with ThreadPoolExecutor() as executor:
                results = await loop.run_in_executor(
                    executor,
                    lambda: stock_service.scan_oversold_stocks_with_progress(
                        market=market,
                        rsi_threshold=rsi_threshold,
                        limit=limit,
                        market_cap_filter=market_cap,
                        sector_filter=sector,
                        candle_period=period,
                        progress_callback=progress_callback,
                        result_callback=result_callback,
                        start_callback=start_callback,
                        cancel_check=cancel_check,
                        custom_stocks=parsed_custom_stocks
                    )
                )
                await progress_queue.put({
                    "type": "complete",
                    "results": results,
                    "total_count": len(results)
                })

        # 스캔 태스크 시작
        scan_task = asyncio.create_task(run_scan())

        try:
            while True:
                try:
                    # 큐에서 진행 상황 가져오기
                    data = await asyncio.wait_for(progress_queue.get(), timeout=0.5)
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

                    if data.get("type") == "complete":
                        break
                except asyncio.TimeoutError:
                    # 연결 유지를 위한 heartbeat
                    yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
        except asyncio.CancelledError:
            logger.info("SSE stream cancelled by client")
            cancelled.set()
        except GeneratorExit:
            logger.info("Client disconnected (GeneratorExit)")
            cancelled.set()
        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        finally:
            # 스캔 취소 신호 전송
            cancelled.set()
            if not scan_task.done():
                scan_task.cancel()
                try:
                    await asyncio.wait_for(scan_task, timeout=1.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
            logger.info("SSE stream closed")

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/api/v1/scan/preview")
async def preview_scan_stocks(
    market: MarketType = Query("all", description="스캔할 시장"),
    limit: int = Query(500, description="시장당 최대 스캔 종목 수"),
    market_cap: MarketCapType = Query("all", description="시가총액 필터"),
    sector: SectorType = Query("all", description="섹터 필터"),
    page: int = Query(1, description="페이지 번호", ge=1),
    page_size: int = Query(50, description="페이지당 항목 수", ge=10, le=100),
    search: Optional[str] = Query(None, description="종목코드 또는 종목명 검색")
):
    """
    스캔 대상 종목 미리보기 (페이징 및 검색 지원)

    실제 RSI를 계산하지 않고 스캔 대상이 될 종목 목록만 반환합니다.
    """
    loop = asyncio.get_event_loop()

    def get_preview_stocks():
        all_stocks = []

        # NASDAQ
        if market in ["nasdaq", "us", "all"]:
            nasdaq_symbols = stock_service.get_nasdaq_symbols()[:limit]
            all_stocks.extend([{"symbol": s, "name": s, "market": "NASDAQ"} for s in nasdaq_symbols])

        # DOW
        if market in ["dow", "us", "all"]:
            dow_symbols = stock_service.get_dow_symbols()[:limit]
            all_stocks.extend([{"symbol": s, "name": s, "market": "DOW"} for s in dow_symbols])

        # KOSPI
        if market in ["kospi", "kr", "all"]:
            kospi_stocks = stock_service.get_kospi_symbols_detailed()[:limit]
            all_stocks.extend([{
                "symbol": s['code'],
                "name": s['name'],
                "market": "KOSPI",
                "sector": s.get('sector'),
                "market_cap": s.get('market_cap')
            } for s in kospi_stocks])

        # KOSDAQ
        if market in ["kosdaq", "kr", "all"]:
            kosdaq_stocks = stock_service.get_kosdaq_symbols_detailed()[:limit]
            all_stocks.extend([{
                "symbol": s['code'],
                "name": s['name'],
                "market": "KOSDAQ",
                "sector": s.get('sector'),
                "market_cap": s.get('market_cap')
            } for s in kosdaq_stocks])

        return all_stocks

    with ThreadPoolExecutor() as executor:
        stocks = await loop.run_in_executor(executor, get_preview_stocks)

    # 시장별 개수 계산 (검색 전 전체 기준)
    market_counts = {}
    for stock in stocks:
        m = stock['market']
        market_counts[m] = market_counts.get(m, 0) + 1

    total_count = len(stocks)

    # 검색 필터 적용
    if search:
        search_lower = search.lower()
        stocks = [
            s for s in stocks
            if search_lower in s['symbol'].lower() or search_lower in s['name'].lower()
        ]

    filtered_count = len(stocks)

    # 페이징 적용
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    paged_stocks = stocks[start_idx:end_idx]
    total_pages = (filtered_count + page_size - 1) // page_size

    return {
        "total_count": total_count,
        "filtered_count": filtered_count,
        "market_counts": market_counts,
        "stocks": paged_stocks,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "has_prev": page > 1,
        "has_next": page < total_pages
    }


@app.get("/api/v1/stocks/top-kr-change")
async def top_kr_change(
    limit: int = Query(100, description="시총 상위 N개", ge=10, le=300),
    change_threshold: float = Query(3.0, description="등락률 절댓값 필터 (0이면 전체 반환)"),
):
    """
    국내 시총 상위 N개 종목의 당일 등락률 배치 조회.
    alert_monitor 에서 장중 급등락 감시용으로 사용.
    """
    import yfinance as yf

    loop = asyncio.get_event_loop()

    def _fetch():
        import FinanceDataReader as fdr
        # fdr에서 직접 시총+Market 컬럼 포함한 전체 목록 가져오기
        try:
            kospi_df = fdr.StockListing('KOSPI')
            kosdaq_df = fdr.StockListing('KOSDAQ')
        except Exception as e:
            logger.error(f"fdr listing 실패: {e}")
            return []

        rows = []
        for _, r in kospi_df.iterrows():
            code = str(r.get("Code", "")).zfill(6)
            if not code or code == "000000":
                continue
            rows.append({"code": code, "name": r.get("Name", code),
                         "market": "KOSPI", "suffix": ".KS",
                         "market_cap": r.get("Marcap") or 0})
        for _, r in kosdaq_df.iterrows():
            code = str(r.get("Code", "")).zfill(6)
            if not code or code == "000000":
                continue
            rows.append({"code": code, "name": r.get("Name", code),
                         "market": "KOSDAQ", "suffix": ".KQ",
                         "market_cap": r.get("Marcap") or 0})

        rows.sort(key=lambda x: x["market_cap"], reverse=True)
        top = rows[:limit]

        symbols = [item["code"] + item["suffix"] for item in top]
        try:
            # RSI 대시보드 등 다른 무거운 야후 배치와 직렬화 (동시 폭주 방지)
            with _YF_BATCH_LOCK:
                data = yf.download(
                    symbols,
                    period="7d",   # 넉넉히 받아 마지막 2개 유효 종가로 계산 (2d는 날짜전환·지연 시 종목 대량 탈락)
                    interval="1d",
                    progress=False,
                    auto_adjust=True,
                )
        except Exception as e:
            logger.error(f"yf.download 실패: {e}")
            return None, []

        if data.empty:
            return None, []

        # 최신 봉 기준일 (장 시작 전·주말이면 직전 거래일이 됨)
        try:
            as_of = data.index[-1].date().isoformat()
        except Exception:
            as_of = None

        close_df = data["Close"] if "Close" in data.columns else None
        if close_df is None:
            return as_of, []

        results = []
        for item, sym in zip(top, symbols):
            try:
                if hasattr(close_df, "columns"):
                    col = close_df[sym] if sym in close_df.columns else None
                else:
                    col = close_df  # 단일 종목 시 Series
                if col is None or len(col.dropna()) < 2:
                    continue
                col = col.dropna()
                prev = float(col.iloc[-2])
                curr = float(col.iloc[-1])
                if prev == 0:
                    continue
                change_pct = round((curr / prev - 1) * 100, 2)
                if change_threshold > 0 and abs(change_pct) < change_threshold:
                    continue
                results.append({
                    "symbol": item["code"],
                    "name": item["name"],
                    "market": item["market"],
                    "price": round(curr, 0),
                    "change_pct": change_pct,
                })
            except Exception:
                continue
        return as_of, results

    with ThreadPoolExecutor() as executor:
        as_of, results = await loop.run_in_executor(executor, _fetch)

    return {"as_of": as_of, "count": len(results), "stocks": results}


@app.get("/api/v1/stocks/news-headlines")
async def news_headlines(
    codes: str = Query(..., description="쉼표 구분 6자리 종목코드 목록"),
    limit: int = Query(1, description="종목당 헤드라인 수", ge=1, le=3),
):
    """
    국내 종목 최신 뉴스 헤드라인 배치 조회 (네이버 금융).
    alert_monitor 종가 다이제스트의 '급등락 이유 한 줄'용.
    """
    code_list = [c.strip() for c in codes.split(",") if c.strip()][:40]
    loop = asyncio.get_event_loop()

    def _one(code: str) -> tuple[str, list]:
        try:
            items = stock_service.get_naver_news(code, limit=limit)
            return code, [{"title": n.get("title", ""), "link": n.get("link", "")} for n in items]
        except Exception:
            return code, []

    def _fetch():
        out = {}
        with ThreadPoolExecutor(max_workers=6) as ex:
            for code, items in ex.map(_one, code_list):
                out[code] = items
        return out

    headlines = await loop.run_in_executor(None, _fetch)
    return {"count": len(headlines), "headlines": headlines}


@app.get("/api/v1/stocks/earnings-calendar")
async def earnings_calendar(
    symbols: str = Query(..., description="쉼표 구분 미국 티커 목록"),
    days: int = Query(7, description="오늘부터 N일 이내 실적만 반환", ge=1, le=30),
):
    """
    미국 종목 실적 발표 예정일 배치 조회 (yfinance).
    프리마켓 브리핑의 예정 이벤트 캘린더용.
    """
    import yfinance as yf
    from datetime import date, timedelta, datetime as dt

    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()][:30]
    today = date.today()
    until = today + timedelta(days=days)
    loop = asyncio.get_event_loop()

    def _one(sym: str):
        try:
            cal = yf.Ticker(sym).calendar
            dates = []
            if isinstance(cal, dict):
                dates = cal.get("Earnings Date") or []
            elif cal is not None and hasattr(cal, "loc"):  # 구버전: DataFrame
                dates = list(cal.loc["Earnings Date"]) if "Earnings Date" in cal.index else []
            for d in dates:
                d = d.date() if isinstance(d, dt) else d
                if today <= d <= until:
                    return {"symbol": sym, "date": d.isoformat()}
        except Exception:
            pass
        return None

    def _fetch():
        out = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_one, syms):
                if res:
                    out.append(res)
        out.sort(key=lambda x: x["date"])
        return out

    results = await loop.run_in_executor(None, _fetch)
    return {"as_of": today.isoformat(), "days": days, "earnings": results}


# ── RSI 대시보드 ──────────────────────────────────────────────────────────────
# 국내(시총 100)/미국(주요 대형주)/원자재(선물)/암호화폐 4개 그룹의 RSI 배치 조회.

_RSI_US = [
    ("AAPL", "애플"), ("MSFT", "마이크로소프트"), ("NVDA", "엔비디아"), ("GOOGL", "알파벳"),
    ("AMZN", "아마존"), ("META", "메타"), ("TSLA", "테슬라"), ("AVGO", "브로드컴"),
    ("AMD", "AMD"), ("NFLX", "넷플릭스"), ("TSM", "TSMC"), ("MU", "마이크론"),
    ("QCOM", "퀄컴"), ("INTC", "인텔"), ("ORCL", "오라클"), ("CRM", "세일즈포스"),
    ("ADBE", "어도비"), ("COST", "코스트코"), ("JPM", "JP모건"), ("GS", "골드만삭스"),
    ("BAC", "뱅크오브아메리카"), ("V", "비자"), ("MA", "마스터카드"), ("UNH", "유나이티드헬스"),
    ("LLY", "일라이릴리"), ("JNJ", "존슨앤드존슨"), ("PFE", "화이자"), ("XOM", "엑슨모빌"),
    ("CVX", "셰브론"), ("WMT", "월마트"), ("KO", "코카콜라"), ("PEP", "펩시코"),
    ("MCD", "맥도날드"), ("DIS", "디즈니"), ("BA", "보잉"), ("CAT", "캐터필러"),
    ("GE", "GE"), ("PLTR", "팔란티어"), ("COIN", "코인베이스"), ("UBER", "우버"),
    ("ARM", "ARM"), ("SNOW", "스노우플레이크"), ("SHOP", "쇼피파이"), ("PYPL", "페이팔"),
    ("SBUX", "스타벅스"), ("NKE", "나이키"), ("AMGN", "암젠"), ("GILD", "길리어드"),
]
_RSI_COMMODITY = [
    ("GC=F", "금"), ("SI=F", "은"), ("HG=F", "구리"), ("PL=F", "백금"),
    ("CL=F", "WTI 원유"), ("BZ=F", "브렌트유"), ("NG=F", "천연가스"),
    ("ZC=F", "옥수수"), ("ZW=F", "밀"), ("ZS=F", "대두"),
    ("SB=F", "설탕"), ("KC=F", "커피"), ("CT=F", "면화"), ("CC=F", "코코아"),
]
_RSI_CRYPTO = [
    ("BTC-USD", "비트코인"), ("ETH-USD", "이더리움"), ("SOL-USD", "솔라나"),
    ("XRP-USD", "리플"), ("BNB-USD", "BNB"), ("ADA-USD", "카르다노"),
    ("DOGE-USD", "도지코인"), ("AVAX-USD", "아발란체"), ("DOT-USD", "폴카닷"),
    ("LINK-USD", "체인링크"), ("TRX-USD", "트론"), ("LTC-USD", "라이트코인"),
    ("UNI7083-USD", "유니스왑"), ("ATOM-USD", "코스모스"), ("NEAR-USD", "니어"),
    ("APT21794-USD", "앱토스"), ("ARB11841-USD", "아비트럼"), ("OP-USD", "옵티미즘"),
    ("SUI20947-USD", "수이"), ("PEPE24478-USD", "페페"), ("SHIB-USD", "시바이누"),
    ("BCH-USD", "비트코인캐시"), ("ETC-USD", "이더리움클래식"), ("HBAR-USD", "헤데라"),
]

_RSI_DASH_CACHE: dict = {"ts": 0.0, "data": None}

# 야후 파이낸스 대량 조회 직렬화 락 — RSI 대시보드·시총100위 배치가 동시에 야후를 때리면
# rate-limit(reset/timeout/404 폭증) + yfinance 캐시 DB 잠금이 발생. 무거운 배치는 한 번에 하나만.
import threading as _threading
_YF_BATCH_LOCK = _threading.Lock()

RSI_CACHE_TTL = 1800  # 30분

# 스케줄 브리핑이 야후를 집중적으로 쓰는 시간대(KST) — 이때 대시보드 자동 갱신은 캐시로만 응답.
# (명시적 refresh=True 이고 캐시가 비어있을 때만 예외적으로 조회)
_BRIEFING_WINDOWS_KST = [
    (6, 0, 6, 40),    # 일일리포트 + 크립토 브리핑 준비
    (7, 0, 7, 35),    # 미국 브리핑
    (12, 25, 12, 55), # 오전장 이슈 정리
    (16, 0, 16, 25),  # 오후장 이슈 정리
    (17, 0, 17, 55),  # 국내 마감 브리핑
]


def _in_briefing_window() -> bool:
    import pytz
    from datetime import datetime as _dt
    now = _dt.now(pytz.timezone("Asia/Seoul"))
    cur = now.hour * 60 + now.minute
    for h1, m1, h2, m2 in _BRIEFING_WINDOWS_KST:
        if h1 * 60 + m1 <= cur <= h2 * 60 + m2:
            return True
    return False


def _rsi_batch(entries: list[tuple[str, str, str]], period: str = "6mo") -> list[dict]:
    """(yf심볼, 표시명, market) 목록 → RSI/가격/등락률.

    yfinance는 대량 배치에서 일부 심볼을 조용히 빈 값으로 떨어뜨리므로
    20개 청크로 나눠 받고, 누락분은 한 번 더 재시도한다."""
    import time as _time
    import yfinance as yf
    from app.services.stock_data import calculate_rsi_series

    def _download(syms: list[str]) -> dict[str, "object"]:
        cols: dict = {}
        try:
            data = yf.download(syms, period=period, interval="1d", progress=False, auto_adjust=True)
        except Exception as e:
            logger.error(f"RSI 배치 다운로드 실패({len(syms)}종목): {e}")
            return cols
        if data.empty or "Close" not in data.columns:
            return cols
        close = data["Close"]
        for s in syms:
            try:
                col = (close[s] if hasattr(close, "columns") else close).dropna()
                if len(col) >= 20:
                    cols[s] = col
            except Exception:
                continue
        return cols

    series: dict = {}
    all_syms = [e[0] for e in entries]
    for i in range(0, len(all_syms), 20):
        series.update(_download(all_syms[i:i + 20]))
        _time.sleep(0.5)
    missing = [s for s in all_syms if s not in series]
    if missing:
        _time.sleep(5)
        for i in range(0, len(missing), 10):
            series.update(_download(missing[i:i + 10]))
            _time.sleep(1)
    # 3차: 소수 잔여분은 개별 조회로 메꿈 (배치 스로틀 회피)
    missing = [s for s in all_syms if s not in series]
    if missing and len(missing) <= 25:
        _time.sleep(3)
        for s in missing:
            series.update(_download([s]))
            _time.sleep(0.3)
    still = len([s for s in all_syms if s not in series])
    if still:
        logger.warning(f"RSI 배치: 재시도 후에도 {still}종목 누락")

    out = []
    for sym, name, market in entries:
        col = series.get(sym)
        if col is None:
            continue
        try:
            rsi = float(calculate_rsi_series(col).iloc[-1])
            prev, curr = float(col.iloc[-2]), float(col.iloc[-1])
            if prev <= 0:
                continue
            out.append({
                "symbol": sym.replace(".KS", "").replace(".KQ", ""),
                "yf_symbol": sym,
                "name": name,
                "market": market,
                "price": round(curr, 4 if curr < 10 else 2),
                "change_pct": round((curr / prev - 1) * 100, 2),
                "rsi": round(rsi, 1),
            })
        except Exception:
            continue
    out.sort(key=lambda x: x["rsi"])
    return out


def _kr_top_entries(limit: int = 100) -> list[tuple[str, str, str]]:
    import FinanceDataReader as fdr
    rows = []
    for listing, market, suffix in (("KOSPI", "KOSPI", ".KS"), ("KOSDAQ", "KOSDAQ", ".KQ")):
        try:
            df = fdr.StockListing(listing)
        except Exception as e:
            logger.error(f"fdr {listing} 실패: {e}")
            continue
        for _, r in df.iterrows():
            code = str(r.get("Code", "")).zfill(6)
            if not code or code == "000000":
                continue
            rows.append((r.get("Marcap") or 0, code + suffix, r.get("Name", code), market))
    rows.sort(key=lambda x: x[0], reverse=True)
    return [(sym, name, market) for _, sym, name, market in rows[:limit]]


@app.get("/api/v1/rsi/dashboard")
async def rsi_dashboard(refresh: bool = Query(False, description="캐시 무시하고 재계산")):
    """국내·미국·원자재·암호화폐 RSI 대시보드 (30분 캐시, 브리핑 시간대엔 캐시 우선)."""
    import time as _time
    from datetime import datetime as _dt

    now = _time.time()
    cached = _RSI_DASH_CACHE["data"]
    fresh = cached and now - _RSI_DASH_CACHE["ts"] < RSI_CACHE_TTL

    # 캐시가 유효하면 그대로. 브리핑 시간대엔 야후 경합을 피하려 오래된 캐시라도 우선 반환
    # (캐시가 아예 없을 때만 조회) — refresh=True 여도 시간대 중엔 신선한 캐시면 재조회 안 함
    if not refresh and fresh:
        return cached
    if _in_briefing_window() and cached:
        stale = dict(cached)
        stale["stale"] = True
        stale["note"] = "브리핑 시간대라 야후 경합 방지를 위해 이전 데이터를 표시합니다."
        return stale

    loop = asyncio.get_event_loop()

    def _fetch_all():
        us = [(s, n, "NASDAQ") for s, n in _RSI_US]
        cm = [(s, n, "COMMODITY") for s, n in _RSI_COMMODITY]
        cr = [(s, n, "CRYPTO") for s, n in _RSI_CRYPTO]
        groups: dict[str, list] = {}
        # 야후 배치 락으로 다른 무거운 조회(시총100위 등)와 직렬화
        with _YF_BATCH_LOCK:
            # 동시 다운로드가 많으면 야후 스로틀에 걸려 누락이 늘어남 → 2개 그룹씩
            with ThreadPoolExecutor(max_workers=2) as ex:
                futs = {
                    "kr": ex.submit(lambda: _rsi_batch(_kr_top_entries(100))),
                    "us": ex.submit(_rsi_batch, us),
                    "commodity": ex.submit(_rsi_batch, cm),
                    "crypto": ex.submit(_rsi_batch, cr),
                }
                for key, fut in futs.items():
                    try:
                        groups[key] = fut.result(timeout=180)
                    except Exception as e:
                        logger.error(f"RSI 그룹 {key} 실패: {e}")
                        groups[key] = []
        return groups

    groups = await loop.run_in_executor(None, _fetch_all)
    result = {
        "as_of": _dt.now().strftime("%Y-%m-%d %H:%M"),
        "groups": groups,
        "counts": {k: len(v) for k, v in groups.items()},
    }
    if any(groups.values()):
        _RSI_DASH_CACHE["ts"] = now
        _RSI_DASH_CACHE["data"] = result
    return result


# KSIC 세분류(Industry) → 넓은 섹터 버킷. 앞에서부터 매칭(우선순위 순).
_KR_SECTOR_RULES = [
    ("반도체",       ["반도체"]),
    ("2차전지",      ["전지", "축전지"]),
    ("전기·전자",    ["통신 및 방송 장비", "전자부품", "영상", "음향", "컴퓨터",
                     "전기장비", "가전", "디스플레이", "표시장치", "마그네틱"]),
    ("자동차",       ["자동차", "차체", "운송장비"]),
    ("제약·바이오",  ["의약", "의료", "바이오", "생물", "기초 의약"]),
    ("화학",         ["화학", "고무", "플라스틱", "도료"]),
    ("철강·금속",    ["철강", "1차 금속", "금속 가공", "비철"]),
    ("조선·기계",    ["선박", "조선", "기계", "엔진", "터빈"]),
    ("건설",         ["건설", "토목", "건축"]),
    ("인터넷·게임",  ["인터넷", "소프트웨어", "자료처리", "호스팅", "포털",
                     "게임", "오락", "소프트웨어 개발"]),
    ("통신",         ["전기 통신", "통신업"]),
    ("금융·지주",    ["은행", "금융", "보험", "증권", "신용", "투자", "지주", "자산운용"]),
    ("유통·소비재",  ["소매", "도매", "유통", "식료품", "음료", "담배", "의복",
                     "화장품", "섬유", "음·식료품", "백화점"]),
    ("운송·물류",    ["운송", "항공", "해운", "물류", "창고"]),
    ("에너지",       ["전기업", "가스", "석유", "발전", "에너지", "원자력"]),
    ("미디어·엔터",  ["방송", "영화", "미디어", "엔터", "출판", "광고"]),
    ("건강식품·기타제조", ["식품", "비누", "세제"]),
]


def _classify_kr_sector(industry: str) -> str:
    if not isinstance(industry, str) or not industry.strip():
        return "기타"
    for sector, keywords in _KR_SECTOR_RULES:
        for kw in keywords:
            if kw in industry:
                return sector
    return "기타"


@app.get("/api/v1/stocks/heatmap-kr")
async def heatmap_kr(
    limit: int = Query(40, description="시총 상위 N개", ge=10, le=80),
):
    """
    국내 시총 상위 N개 종목의 시총·등락률·섹터 배치 조회 (히트맵용).
    fdr KRX(시총·등락률) + KRX-DESC(Industry → 섹터 분류) 병합.
    """
    loop = asyncio.get_event_loop()

    def _fetch():
        import FinanceDataReader as fdr
        try:
            krx = fdr.StockListing("KRX")
            desc = fdr.StockListing("KRX-DESC")
        except Exception as e:
            logger.error(f"fdr 히트맵 listing 실패: {e}")
            return []

        # Code → Industry 매핑 (Sector 가 비어도 Industry 는 대부분 존재)
        industry_map = {}
        for _, r in desc.iterrows():
            code = str(r.get("Code", "")).zfill(6)
            ind = r.get("Industry")
            if isinstance(ind, str) and ind.strip():
                industry_map[code] = ind.strip()

        rows = []
        for _, r in krx.iterrows():
            code = str(r.get("Code", "")).zfill(6)
            cap = r.get("Marcap") or 0
            name = r.get("Name", code)
            if not cap or not isinstance(name, str):
                continue
            try:
                chg = float(r.get("ChagesRatio"))
            except (TypeError, ValueError):
                chg = 0.0
            rows.append({
                "label": name,
                "value": float(cap),
                "change": round(chg, 2),
                "sector": _classify_kr_sector(industry_map.get(code, "")),
            })

        rows.sort(key=lambda x: x["value"], reverse=True)
        return rows[:limit]

    with ThreadPoolExecutor() as executor:
        rows = await loop.run_in_executor(executor, _fetch)

    return {"count": len(rows), "stocks": rows}


@app.get("/api/v1/stock/validate")
async def validate_stock(
    symbol: str = Query(..., description="종목코드 또는 심볼"),
    market: str = Query(..., description="시장 (KOSPI, KOSDAQ, NASDAQ, NYSE, DOW)")
):
    """
    종목이 실제로 존재하는지 검증

    - **symbol**: 종목코드 또는 심볼 (예: 005930, AAPL)
    - **market**: 시장 (KOSPI, KOSDAQ, NASDAQ, NYSE, DOW)

    Returns:
        valid: 유효 여부
        symbol: 종목코드
        name: 종목명
        market: 시장
        message: 결과 메시지
    """
    loop = asyncio.get_event_loop()

    with ThreadPoolExecutor() as executor:
        result = await loop.run_in_executor(
            executor,
            lambda: stock_service.validate_stock(symbol, market)
        )

    return result


@app.get("/api/v1/stock/detail/{symbol}")
async def get_stock_detail(
    symbol: str,
    market: str = Query(..., description="시장 (KOSPI, KOSDAQ, NASDAQ, NYSE)"),
    period: str = Query("6mo", description="기간 (1mo, 3mo, 6mo, 1y, 2y, 5y)"),
    interval: str = Query("1d", description="봉 타입 (1h, 4h, 1d, 1wk, 1mo)")
):
    """
    종목 상세 정보 조회 (차트 데이터 + 재무제표)

    - **symbol**: 종목코드 또는 심볼
    - **market**: 시장
    - **period**: 데이터 기간 (1mo, 3mo, 6mo, 1y, 2y, 5y)
    - **interval**: 봉 타입 (1h, 4h, 1d, 1wk, 1mo)

    Returns:
        - 기본 정보 (가격, 등락률, 52주 최고/최저 등)
        - 차트 데이터
        - 재무제표 정보
    """
    loop = asyncio.get_event_loop()

    with ThreadPoolExecutor() as executor:
        result = await loop.run_in_executor(
            executor,
            lambda: stock_service.get_stock_detail(symbol, market, period, interval)
        )

    return result


@app.get("/api/v1/stock/chart/{symbol}")
async def get_stock_chart(
    symbol: str,
    market: str = Query(..., description="시장 (KOSPI, KOSDAQ, NASDAQ, NYSE, CRYPTO)"),
    timeframes: str = Query("multi", description="multi(일/주/월봉 통합) 또는 single(일봉)"),
):
    """기술적 분석 차트 PNG. 기본: 일봉·주봉·월봉을 한 장으로 합쳐 반환."""
    from fastapi.responses import Response
    from app.services.chart import render_multi_timeframe, render_technical_chart

    loop = asyncio.get_event_loop()

    # (interval, period) — 타임프레임별 충분한 봉수 확보
    TF_FETCH = [("1d", "6mo"), ("1wk", "2y"), ("1mo", "max")]

    def _build():
        if timeframes == "single":
            d = stock_service.get_stock_detail(symbol, market, "6mo", "1d")
            return None if "error" in d else render_technical_chart(d, market)
        details = {}
        for interval, period in TF_FETCH:
            try:
                d = stock_service.get_stock_detail(symbol, market, period, interval)
                if "error" not in d:
                    details[interval] = d
            except Exception:
                continue
        if not details:
            return None
        return render_multi_timeframe(details, market)

    with ThreadPoolExecutor() as executor:
        png = await loop.run_in_executor(executor, _build)

    if png is None:
        return {"error": f"{symbol} 차트 생성 실패"}
    return Response(content=png, media_type="image/png")


@app.get("/api/v1/symbols/us")
async def get_us_symbols():
    """미국 주식 심볼 목록 조회"""
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as executor:
        symbols = await loop.run_in_executor(
            executor,
            stock_service.get_us_symbols
        )

    return {
        "market": "US",
        "count": len(symbols),
        "symbols": symbols[:100]  # 처음 100개만 반환
    }


@app.get("/api/v1/symbols/kr")
async def get_kr_symbols():
    """한국 주식 심볼 목록 조회"""
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as executor:
        symbols = await loop.run_in_executor(
            executor,
            stock_service.get_kr_symbols
        )

    return {
        "market": "KR",
        "count": len(symbols),
        "symbols": dict(list(symbols.items())[:100])  # 처음 100개만 반환
    }


@app.get("/api/v1/stock/search")
async def search_stocks(
    query: str = Query(..., description="검색어 (종목코드, 종목명)"),
    limit: int = Query(10, description="최대 결과 수", ge=1, le=50)
):
    """
    종목 검색 API

    한글명, 영문명, 종목코드로 검색 가능
    예: 삼성전자, APPLE, 005930, AAPL
    """
    loop = asyncio.get_event_loop()

    with ThreadPoolExecutor() as executor:
        results = await loop.run_in_executor(
            executor,
            lambda: stock_service.search_stocks(query, limit)
        )

    return {
        "query": query,
        "count": len(results),
        "results": results
    }


@app.get("/api/v1/stock/{symbol}/quote")
async def get_stock_quote(
    symbol: str,
    market: str = Query(..., description="시장 (KOSPI, KOSDAQ, NASDAQ, NYSE)")
):
    """
    실시간 시세 경량 조회 (자동갱신용)

    전체 상세 정보 대신 현재가, 등락, 거래량만 빠르게 반환합니다.
    """
    loop = asyncio.get_event_loop()

    with ThreadPoolExecutor() as executor:
        result = await loop.run_in_executor(
            executor,
            lambda: stock_service.get_stock_quote(symbol, market)
        )

    return result


@app.get("/api/v1/stock/{symbol}/backtest")
async def run_backtest(
    symbol: str,
    market: str = Query(..., description="시장 (KOSPI, KOSDAQ, NASDAQ, NYSE)"),
    strategy: str = Query("rsi", description="전략 (rsi, ma_cross, rsi_ma)"),
    buy_rsi: float = Query(30, description="RSI 매수 기준"),
    sell_rsi: float = Query(70, description="RSI 매도 기준"),
    period: str = Query("2y", description="백테스트 기간 (1y, 2y, 3y, 5y)"),
    initial_capital: float = Query(10000000, description="초기 투자금")
):
    """
    백테스트 시뮬레이터

    - **symbol**: 종목코드/심볼
    - **market**: 시장
    - **strategy**: 전략 타입
        - rsi: RSI 기반 매매 (RSI ≤ buy_rsi 매수, RSI ≥ sell_rsi 매도)
        - ma_cross: 이동평균 교차 (MA5/MA20 골든크로스 매수, 데드크로스 매도)
        - rsi_ma: RSI + 이동평균 복합 전략
    - **buy_rsi**: RSI 매수 기준값
    - **sell_rsi**: RSI 매도 기준값
    - **period**: 백테스트 기간
    - **initial_capital**: 초기 투자금
    """
    loop = asyncio.get_event_loop()

    with ThreadPoolExecutor() as executor:
        result = await loop.run_in_executor(
            executor,
            lambda: stock_service.run_backtest(
                symbol=symbol,
                market=market,
                strategy=strategy,
                buy_rsi=buy_rsi,
                sell_rsi=sell_rsi,
                period=period,
                initial_capital=initial_capital
            )
        )

    return result


@app.get("/api/v1/stock/{symbol}/investor")
async def get_investor_trading(
    symbol: str,
    market: str = Query(..., description="시장 (KOSPI, KOSDAQ만 지원)")
):
    """
    외국인/기관 매매동향 조회 (한국 주식 전용)

    네이버 금융 frgn.naver 크롤링.
    Returns:
        - daily: 일별 외국인/기관 순매수 (주식 수)
        - summary: 5/20일 누적, 외국인 연속 순매수일, 외국인 보유율
    """
    if market.upper() not in ("KOSPI", "KOSDAQ"):
        return {"available": False, "message": "한국 주식만 지원합니다"}

    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as executor:
        result = await loop.run_in_executor(
            executor,
            lambda: stock_service.get_naver_investor_trading(symbol)
        )
    return result


@app.get("/api/v1/stock/{symbol}/rsi")
async def get_stock_rsi(
    symbol: str,
    market: Literal["us", "kr"] = Query("us", description="시장 (us 또는 kr)")
):
    """개별 종목 RSI 조회"""
    loop = asyncio.get_event_loop()

    with ThreadPoolExecutor() as executor:
        if market == "us":
            result = await loop.run_in_executor(
                executor,
                lambda: stock_service.get_us_stock_rsi(symbol.upper())
            )
        else:
            # 한국 주식은 코드만으로 조회
            kr_symbols = stock_service.get_kr_symbols()
            name = kr_symbols.get(symbol, symbol)
            result = await loop.run_in_executor(
                executor,
                lambda: stock_service.get_kr_stock_rsi(symbol, name)
            )

    if not result:
        return {"error": f"Failed to get RSI for {symbol}"}

    return result


@app.get("/api/v1/market/indices")
async def market_indices():
    """KOSPI·KOSDAQ 마감 지수 조회."""
    loop = asyncio.get_event_loop()
    data = await loop.run_in_executor(None, stock_service.get_market_indices)
    return data


@app.get("/api/v1/market/us-indices")
async def us_market_indices():
    """S&P500·NASDAQ·Dow Jones 마감 지수 조회."""
    loop = asyncio.get_event_loop()
    data = await loop.run_in_executor(None, stock_service.get_us_market_indices)
    return data


@app.get("/api/v1/market/crypto")
async def crypto_market():
    """BTC·ETH·SOL·XRP·BNB 현재 가격·등락률 조회."""
    loop = asyncio.get_event_loop()
    data = await loop.run_in_executor(None, stock_service.get_crypto_market)
    return data


# ── 매크로 스냅샷 ─────────────────────────────────────────────────────────────
# 환율·금리·달러인덱스·원자재·변동성 — 경제 채널용 데일리 스냅샷 데이터.
# (그룹, yf심볼, 표시명, 단위) — 단위: won/rate(%)/idx/usd
_MACRO_ITEMS = [
    ("fx",        "USDKRW=X",   "달러/원",    "won"),
    ("fx",        "EURUSD=X",   "유로/달러",  "raw"),
    ("fx",        "JPY=X",      "달러/엔",    "raw2"),
    ("fx",        "DX-Y.NYB",   "달러인덱스", "idx"),
    ("rate",      "^TNX",       "美 10년물",  "rate"),
    ("rate",      "^FVX",       "美 5년물",   "rate"),
    ("rate",      "^TYX",       "美 30년물",  "rate"),
    ("commodity", "GC=F",       "금",         "usd"),
    ("commodity", "SI=F",       "은",         "usd"),
    ("commodity", "CL=F",       "WTI 유가",   "usd"),
    ("commodity", "BZ=F",       "브렌트유",   "usd"),
    ("vol",       "^VIX",       "VIX",        "idx"),
]

_MACRO_CACHE: dict = {"ts": 0.0, "data": None}


@app.get("/api/v1/market/macro")
async def market_macro(refresh: bool = Query(False, description="캐시 무시하고 재조회")):
    """환율·금리·달러인덱스·원자재·VIX 스냅샷 (10분 캐시).

    각 항목: 현재값, 전일 대비 변화(절대/％), 5거래일 추세."""
    import time as _time
    from datetime import datetime as _dt
    import yfinance as yf

    now = _time.time()
    if not refresh and _MACRO_CACHE["data"] and now - _MACRO_CACHE["ts"] < 600:
        return _MACRO_CACHE["data"]

    loop = asyncio.get_event_loop()

    def _fetch():
        syms = [it[1] for it in _MACRO_ITEMS]
        try:
            # 다른 무거운 야후 배치와 직렬화 (rate-limit 회피)
            with _YF_BATCH_LOCK:
                data = yf.download(syms, period="14d", interval="1d",
                                   progress=False, auto_adjust=True)
        except Exception as e:
            logger.error(f"매크로 배치 조회 실패: {e}")
            return {}
        if data.empty or "Close" not in data.columns:
            return {}
        close = data["Close"]

        def _series(sym):
            """배치에서 빠진 심볼은 개별 조회로 보완 (야후 배치 누락 대응)."""
            try:
                col = (close[sym] if hasattr(close, "columns") else close).dropna()
                if len(col) >= 2:
                    return col
            except Exception:
                pass
            try:
                one = yf.download(sym, period="14d", interval="1d",
                                  progress=False, auto_adjust=True)
                if not one.empty and "Close" in one.columns:
                    col = one["Close"].dropna()
                    if hasattr(col, "columns"):
                        col = col.iloc[:, 0].dropna()
                    return col if len(col) >= 2 else None
            except Exception:
                pass
            return None

        groups: dict[str, list] = {"fx": [], "rate": [], "commodity": [], "vol": []}
        as_of = None
        for group, sym, name, unit in _MACRO_ITEMS:
            try:
                col = _series(sym)
                if col is None or len(col) < 2:
                    continue
                curr, prev = float(col.iloc[-1]), float(col.iloc[-2])
                if as_of is None:
                    as_of = col.index[-1].date().isoformat()
                # 금리는 %p 변화가 의미 있으므로 절대차도 함께 제공
                groups[group].append({
                    "symbol": sym,
                    "name": name,
                    "unit": unit,
                    "value": round(curr, 4 if curr < 10 else 2),
                    "change": round(curr - prev, 4 if abs(curr - prev) < 1 else 2),
                    "change_pct": round((curr / prev - 1) * 100, 2) if prev else None,
                    "trend": [round(float(v), 4 if float(v) < 10 else 2) for v in col.tail(5)],
                })
            except Exception:
                continue
        return {"as_of": as_of, "groups": groups}

    result = await loop.run_in_executor(None, _fetch)
    if not result or not any(result.get("groups", {}).values()):
        return {"as_of": None, "groups": {}, "error": "매크로 데이터 조회 실패"}
    result["fetched_at"] = _dt.now().strftime("%Y-%m-%d %H:%M")
    _MACRO_CACHE["ts"] = now
    _MACRO_CACHE["data"] = result
    return result


@app.get("/api/v1/dashboard/stream")
async def dashboard_stream(
    symbols: str = Query(..., description="심볼 목록 (형식: SYMBOL:MARKET, 콤마 구분. 예: 005930:KOSPI,AAPL:NASDAQ)"),
    interval: int = Query(30, description="갱신 주기(초)", ge=10, le=300),
):
    """
    대시보드 실시간 스트림 (SSE)

    watchlist 종목들의 가격·RSI를 주기적으로 push합니다.
    클라이언트가 연결을 끊으면 서버도 자동 종료됩니다.
    """
    items = []
    for part in symbols.split(","):
        part = part.strip()
        if ":" not in part:
            continue
        sym, mkt = part.split(":", 1)
        items.append((sym.strip().upper(), mkt.strip().upper()))

    async def fetch_one(symbol: str, market: str) -> dict:
        loop = asyncio.get_event_loop()
        try:
            data = await loop.run_in_executor(
                None,
                lambda: stock_service.get_stock_detail(symbol, market, "3mo", "1d"),
            )
            return {"symbol": symbol, "market": market, "ok": True, **data}
        except Exception as e:
            return {"symbol": symbol, "market": market, "ok": False, "error": str(e)}

    async def generate():
        yield f"data: {json.dumps({'type': 'connected', 'count': len(items)})}\n\n"

        while True:
            results = await asyncio.gather(*[fetch_one(sym, mkt) for sym, mkt in items])
            payload = json.dumps({"type": "update", "stocks": results}, ensure_ascii=False)
            yield f"data: {payload}\n\n"

            # 지정 주기 대기 (1초씩 나눠서 클라이언트 끊김 감지)
            for _ in range(interval):
                await asyncio.sleep(1)
                yield ": heartbeat\n\n"  # keep-alive (클라이언트는 무시)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )
