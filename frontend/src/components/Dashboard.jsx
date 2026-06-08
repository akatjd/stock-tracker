import { useState, useEffect, useCallback, useRef } from 'react'

const API = 'http://localhost:8001/api/v1'
const STORAGE_KEY = 'dashboard_watchlist'
const REFRESH_SEC = 30  // SSE 갱신 주기 (서버와 일치)

const DEFAULT_WATCHLIST = [
  { symbol: '005930', market: 'KOSPI',  name: '삼성전자' },
  { symbol: '035720', market: 'KOSPI',  name: '카카오'   },
  { symbol: 'AAPL',   market: 'NASDAQ', name: 'Apple'   },
  { symbol: 'NVDA',   market: 'NASDAQ', name: 'NVIDIA'  },
]

function rsiColor(rsi) {
  if (rsi == null) return '#888'
  if (rsi <= 30) return '#ef5350'
  if (rsi <= 40) return '#ff9800'
  if (rsi >= 70) return '#ef5350'
  if (rsi >= 60) return '#ff9800'
  return '#26a69a'
}

function rsiLabel(rsi) {
  if (rsi == null) return ''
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

  if (!data || data.error || !data.ok) return (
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
  const profitability = fin.profitability || {}
  const roe = profitability.roe ?? basic.roe

  const priceStr = isUS
    ? `$${price?.toLocaleString('en', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : `${price?.toLocaleString('ko')}원`

  const maTrend = ma5 && ma20 ? (ma5 > ma20 ? 'up' : 'down') : null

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

      {rsi != null && (
        <div className="dash-rsi-row">
          <div className="dash-rsi-bar-wrap">
            <div
              className="dash-rsi-bar-fill"
              style={{ width: `${Math.min(rsi, 100)}%`, background: rsiColor(rsi) }}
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
  const [loadingKeys, setLoadingKeys] = useState(new Set())
  const [status, setStatus] = useState('connecting')  // connecting | live | error
  const [lastUpdated, setLastUpdated] = useState(null)
  const [countdown, setCountdown] = useState(REFRESH_SEC)

  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState([])
  const [isSearching, setIsSearching] = useState(false)

  const esRef = useRef(null)
  const countRef = useRef(null)

  // SSE 연결 — watchlist가 바뀔 때마다 재연결
  const connect = useCallback((list) => {
    if (esRef.current) {
      esRef.current.close()
      esRef.current = null
    }
    if (list.length === 0) {
      setStatus('live')
      return
    }

    const symbolsParam = list.map(w => `${w.symbol}:${w.market}`).join(',')
    const url = `${API}/dashboard/stream?symbols=${encodeURIComponent(symbolsParam)}&interval=${REFRESH_SEC}`
    const es = new EventSource(url)
    esRef.current = es

    // 연결 중 표시
    setStatus('connecting')
    setLoadingKeys(new Set(list.map(w => `${w.symbol}_${w.market}`)))

    es.onmessage = (e) => {
      // heartbeat 코멘트 라인은 onmessage로 안 옴 — 무시
      try {
        const msg = JSON.parse(e.data)

        if (msg.type === 'connected') {
          setStatus('live')
        }

        if (msg.type === 'update') {
          const newData = {}
          msg.stocks.forEach(s => {
            newData[`${s.symbol}_${s.market}`] = s
          })
          setStockData(prev => ({ ...prev, ...newData }))
          setLoadingKeys(new Set())
          setLastUpdated(new Date())

          // 카운트다운 리셋
          setCountdown(REFRESH_SEC)
          clearInterval(countRef.current)
          countRef.current = setInterval(() => {
            setCountdown(c => Math.max(c - 1, 0))
          }, 1000)
        }
      } catch { /* ignore parse errors */ }
    }

    es.onerror = () => {
      setStatus('error')
    }

    return () => es.close()
  }, [])

  // watchlist 변경 시 재연결 + localStorage 저장
  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(watchlist))
    connect(watchlist)
    return () => {
      esRef.current?.close()
      clearInterval(countRef.current)
    }
  }, [watchlist, connect])

  const addStock = useCallback((item) => {
    const key = `${item.symbol}_${item.market}`
    if (watchlist.some(w => `${w.symbol}_${w.market}` === key)) return
    setWatchlist(prev => [...prev, item])
    setSearchQuery('')
    setSearchResults([])
  }, [watchlist])

  const removeStock = useCallback((item, e) => {
    e.stopPropagation()
    const key = `${item.symbol}_${item.market}`
    setWatchlist(prev => prev.filter(w => `${w.symbol}_${w.market}` !== key))
    setStockData(prev => { const d = { ...prev }; delete d[key]; return d })
  }, [])

  const handleSearch = useCallback(async (q) => {
    setSearchQuery(q)
    if (!q.trim()) { setSearchResults([]); return }
    setIsSearching(true)
    try {
      const r = await fetch(`${API}/stock/search?query=${encodeURIComponent(q)}&limit=5`)
      const d = await r.json()
      setSearchResults(d.results || [])
    } catch { setSearchResults([]) }
    finally { setIsSearching(false) }
  }, [])

  const sorted = [...watchlist].sort((a, b) => {
    const ra = stockData[`${a.symbol}_${a.market}`]?.rsi
    const rb = stockData[`${b.symbol}_${b.market}`]?.rsi
    if (ra == null) return 1
    if (rb == null) return -1
    return ra - rb
  })

  const statusDot = {
    connecting: { color: '#ff9800', label: '연결 중' },
    live:       { color: '#26a69a', label: '실시간' },
    error:      { color: '#ef5350', label: '연결 끊김' },
  }[status]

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

        <div className="dash-status-bar">
          <span className="dash-status-dot" style={{ background: statusDot.color }} />
          <span className="dash-status-label">{statusDot.label}</span>
          {status === 'live' && lastUpdated && (
            <span className="dash-countdown">
              다음 갱신 {countdown}초 후
            </span>
          )}
          {status === 'error' && (
            <button className="dash-refresh-btn" onClick={() => connect(watchlist)}>
              재연결
            </button>
          )}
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
                loading={loadingKeys.has(key)}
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
