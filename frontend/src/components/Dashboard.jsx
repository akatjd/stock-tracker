import { useState, useEffect, useCallback, useRef } from 'react'

const API = 'http://localhost:8001/api/v1'
const STORAGE_KEY = 'dashboard_watchlist'
const REFRESH_SEC = 60

const DEFAULT_WATCHLIST = [
  { symbol: '005930', market: 'KOSPI',  name: '삼성전자' },
  { symbol: '035720', market: 'KOSPI',  name: '카카오'   },
  { symbol: 'AAPL',   market: 'NASDAQ', name: 'Apple'   },
  { symbol: 'NVDA',   market: 'NASDAQ', name: 'NVIDIA'  },
]

function rsiColor(rsi) {
  if (rsi === null || rsi === undefined) return '#888'
  if (rsi <= 30) return '#ef5350'
  if (rsi <= 40) return '#ff9800'
  if (rsi >= 70) return '#ef5350'
  if (rsi >= 60) return '#ff9800'
  return '#26a69a'
}

function rsiLabel(rsi) {
  if (rsi === null || rsi === undefined) return ''
  if (rsi <= 30) return '🚨 과매도'
  if (rsi <= 40) return '👀 관심'
  if (rsi >= 70) return '🔴 과매수'
  return ''
}

function StockCard({ item, data, loading, onClick }) {
  const { symbol, market, name } = item

  if (loading) return (
    <div className="dash-card dash-card--loading" onClick={onClick}>
      <div className="dash-card-header">
        <span className="dash-name">{name || symbol}</span>
        <span className={`dash-market dash-market--${market.toLowerCase()}`}>{market}</span>
      </div>
      <div className="dash-skeleton" />
      <div className="dash-skeleton dash-skeleton--short" />
    </div>
  )

  if (!data || data.error) return (
    <div className="dash-card dash-card--error" onClick={onClick}>
      <div className="dash-card-header">
        <span className="dash-name">{name || symbol}</span>
        <span className={`dash-market dash-market--${market.toLowerCase()}`}>{market}</span>
      </div>
      <div className="dash-error-msg">데이터 없음</div>
    </div>
  )

  const isUS = ['NASDAQ', 'NYSE'].includes(market)
  const price = data.current_price
  const change = data.change_percent ?? 0
  const rsi = data.rsi
  const ma5 = data.moving_averages?.ma5
  const ma20 = data.moving_averages?.ma20
  const fin = data.financials || {}
  const basic = fin.basic || fin
  const per = basic.trailingPE ?? basic.per ?? basic.forwardPE
  const roe = fin.profitability?.roe ?? basic.roe

  const priceStr = isUS
    ? `$${price?.toLocaleString('en', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : `${price?.toLocaleString('ko')}원`

  const maTrend = ma5 && ma20
    ? ma5 > ma20 ? 'up' : 'down'
    : null

  return (
    <div className="dash-card" onClick={onClick} title="클릭하여 상세 보기">
      <div className="dash-card-header">
        <div>
          <span className="dash-name">{data.name || name}</span>
          <span className="dash-symbol">{symbol}</span>
        </div>
        <span className={`dash-market dash-market--${market.toLowerCase()}`}>{market}</span>
      </div>

      <div className="dash-price-row">
        <span className="dash-price">{priceStr}</span>
        <span className={`dash-change ${change >= 0 ? 'dash-change--up' : 'dash-change--down'}`}>
          {change >= 0 ? '▲' : '▼'} {Math.abs(change).toFixed(2)}%
        </span>
      </div>

      {rsi !== null && rsi !== undefined && (
        <div className="dash-rsi-row">
          <div className="dash-rsi-bar-wrap">
            <div
              className="dash-rsi-bar-fill"
              style={{ width: `${rsi}%`, background: rsiColor(rsi) }}
            />
          </div>
          <div className="dash-rsi-info">
            <span className="dash-rsi-num" style={{ color: rsiColor(rsi) }}>
              RSI {rsi.toFixed(1)}
            </span>
            <span className="dash-rsi-label">{rsiLabel(rsi)}</span>
          </div>
        </div>
      )}

      <div className="dash-meta-row">
        {per && (
          <span className="dash-meta-item">
            <span className="dash-meta-key">PER</span>
            <span className="dash-meta-val">{per.toFixed(1)}</span>
          </span>
        )}
        {roe && (
          <span className="dash-meta-item">
            <span className="dash-meta-key">ROE</span>
            <span className="dash-meta-val">{(roe > 1 ? roe : roe * 100).toFixed(1)}%</span>
          </span>
        )}
        {maTrend && (
          <span className="dash-meta-item">
            <span className="dash-meta-key">MA추세</span>
            <span className={`dash-meta-val dash-ma--${maTrend}`}>
              {maTrend === 'up' ? '▲ 골든' : '▼ 데드'}
            </span>
          </span>
        )}
      </div>
    </div>
  )
}

export default function Dashboard({ onSelectStock }) {
  const [watchlist, setWatchlist] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY)
      return saved ? JSON.parse(saved) : DEFAULT_WATCHLIST
    } catch { return DEFAULT_WATCHLIST }
  })
  const [stockData, setStockData] = useState({})
  const [loadingSet, setLoadingSet] = useState(new Set())
  const [countdown, setCountdown] = useState(REFRESH_SEC)
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState([])
  const [isSearching, setIsSearching] = useState(false)
  const timerRef = useRef(null)
  const countRef = useRef(null)

  const fetchOne = useCallback(async (item) => {
    const key = `${item.symbol}_${item.market}`
    setLoadingSet(prev => new Set(prev).add(key))
    try {
      const r = await fetch(
        `${API}/stock/detail/${item.symbol}?market=${item.market}&period=3mo&interval=1d`
      )
      const d = await r.json()
      setStockData(prev => ({ ...prev, [key]: d }))
    } catch {
      setStockData(prev => ({ ...prev, [key]: { error: true } }))
    } finally {
      setLoadingSet(prev => { const s = new Set(prev); s.delete(key); return s })
    }
  }, [])

  const fetchAll = useCallback((list) => {
    list.forEach(item => fetchOne(item))
  }, [fetchOne])

  const resetTimer = useCallback(() => {
    setCountdown(REFRESH_SEC)
    clearInterval(countRef.current)
    countRef.current = setInterval(() => {
      setCountdown(c => {
        if (c <= 1) { return REFRESH_SEC }
        return c - 1
      })
    }, 1000)
  }, [])

  // 최초 로드 + 주기적 갱신
  useEffect(() => {
    fetchAll(watchlist)
    resetTimer()

    timerRef.current = setInterval(() => {
      fetchAll(watchlist)
      resetTimer()
    }, REFRESH_SEC * 1000)

    return () => {
      clearInterval(timerRef.current)
      clearInterval(countRef.current)
    }
  }, [watchlist, fetchAll, resetTimer])

  // watchlist 변경 시 localStorage 저장
  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(watchlist))
  }, [watchlist])

  const addStock = (item) => {
    const key = `${item.symbol}_${item.market}`
    if (watchlist.some(w => `${w.symbol}_${w.market}` === key)) return
    const newList = [...watchlist, item]
    setWatchlist(newList)
    fetchOne(item)
    setSearchQuery('')
    setSearchResults([])
  }

  const removeStock = (item, e) => {
    e.stopPropagation()
    const key = `${item.symbol}_${item.market}`
    setWatchlist(prev => prev.filter(w => `${w.symbol}_${w.market}` !== key))
    setStockData(prev => { const d = { ...prev }; delete d[key]; return d })
  }

  const handleSearch = async (q) => {
    setSearchQuery(q)
    if (q.trim().length < 1) { setSearchResults([]); return }
    setIsSearching(true)
    try {
      const r = await fetch(`${API}/stock/search?query=${encodeURIComponent(q)}&limit=5`)
      const d = await r.json()
      setSearchResults(d.results || [])
    } catch { setSearchResults([]) }
    finally { setIsSearching(false) }
  }

  const sorted = [...watchlist].sort((a, b) => {
    const ka = `${a.symbol}_${a.market}`
    const kb = `${b.symbol}_${b.market}`
    const ra = stockData[ka]?.rsi
    const rb = stockData[kb]?.rsi
    if (ra == null) return 1
    if (rb == null) return -1
    return ra - rb
  })

  return (
    <div className="dashboard">
      <div className="dash-toolbar">
        <div className="dash-search-wrap">
          <input
            className="dash-search-input"
            placeholder="종목 추가 (예: 삼성전자, AAPL)"
            value={searchQuery}
            onChange={e => handleSearch(e.target.value)}
          />
          {isSearching && <span className="dash-search-spinner">⏳</span>}
          {searchResults.length > 0 && (
            <div className="dash-search-dropdown">
              {searchResults.map(r => (
                <div
                  key={`${r.symbol}_${r.market}`}
                  className="dash-search-item"
                  onClick={() => addStock({ symbol: r.symbol, market: r.market, name: r.name })}
                >
                  <span className="dash-search-name">{r.name}</span>
                  <span className="dash-search-meta">{r.symbol} · {r.market}</span>
                </div>
              ))}
            </div>
          )}
        </div>
        <div className="dash-refresh-info">
          <button className="dash-refresh-btn" onClick={() => { fetchAll(watchlist); resetTimer() }}>
            ↻ 새로고침
          </button>
          <span className="dash-countdown">{countdown}초 후 갱신</span>
        </div>
      </div>

      <div className="dash-grid">
        {sorted.map(item => {
          const key = `${item.symbol}_${item.market}`
          return (
            <div key={key} className="dash-card-wrap">
              <button
                className="dash-remove-btn"
                onClick={e => removeStock(item, e)}
                title="삭제"
              >✕</button>
              <StockCard
                item={item}
                data={stockData[key]}
                loading={loadingSet.has(key)}
                onClick={() => onSelectStock?.({ symbol: item.symbol, market: item.market })}
              />
            </div>
          )
        })}
        {watchlist.length === 0 && (
          <div className="dash-empty">위 검색창에서 종목을 추가하세요</div>
        )}
      </div>
    </div>
  )
}
