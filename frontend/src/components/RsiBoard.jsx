import { useState, useEffect, useCallback } from 'react'

const API = 'http://localhost:8001/api/v1'

const GROUPS = [
  { key: 'kr',        label: '🇰🇷 국내증시',   sub: '시총 상위 100' },
  { key: 'us',        label: '🇺🇸 미국증시',   sub: '주요 대형주 48' },
  { key: 'commodity', label: '🛢️ 원자재',      sub: '금·에너지·농산물 선물' },
  { key: 'crypto',    label: '🪙 암호화폐',    sub: '주요 코인 24' },
]

const ZONES = [
  { key: 'all',        label: '전체' },
  { key: 'oversold',   label: '과매도 ≤30' },
  { key: 'watch',      label: '관심 30~40' },
  { key: 'overbought', label: '과열 ≥70' },
]

function zoneOf(rsi) {
  if (rsi == null) return 'mid'
  if (rsi <= 30) return 'oversold'
  if (rsi <= 40) return 'watch'
  if (rsi >= 70) return 'overbought'
  if (rsi >= 60) return 'warm'
  return 'mid'
}

function rsiColor(rsi) {
  const z = zoneOf(rsi)
  if (z === 'oversold') return '#42a5f5'      // 과매도 = 파랑 (매수 관심)
  if (z === 'watch') return '#26c6da'
  if (z === 'overbought') return '#ef5350'    // 과열 = 빨강
  if (z === 'warm') return '#ff9800'
  return '#9e9e9e'
}

function fmtPrice(item) {
  const p = item.price
  if (p == null) return '—'
  const isKr = item.market === 'KOSPI' || item.market === 'KOSDAQ'
  if (isKr) return p.toLocaleString('ko-KR', { maximumFractionDigits: 0 }) + '원'
  if (p < 0.01) return '$' + p.toPrecision(3)
  return '$' + p.toLocaleString('en-US', { maximumFractionDigits: 2 })
}

function RsiBar({ rsi }) {
  const pct = Math.max(0, Math.min(100, rsi ?? 50))
  return (
    <div className="rsib-bar">
      <div className="rsib-bar-zone rsib-bar-low" />
      <div className="rsib-bar-zone rsib-bar-high" />
      <div className="rsib-bar-dot" style={{ left: `${pct}%`, background: rsiColor(rsi) }} />
    </div>
  )
}

function GroupSection({ group, items, zone, search, sortDir, onSelect }) {
  const filtered = items
    .filter(i => {
      if (zone === 'oversold') return i.rsi <= 30
      if (zone === 'watch') return i.rsi > 30 && i.rsi <= 40
      if (zone === 'overbought') return i.rsi >= 70
      return true
    })
    .filter(i => !search || i.name.toLowerCase().includes(search.toLowerCase())
                 || i.symbol.toLowerCase().includes(search.toLowerCase()))
    .sort((a, b) => sortDir === 'asc' ? a.rsi - b.rsi : b.rsi - a.rsi)

  const nOver = items.filter(i => i.rsi <= 30).length
  const nHot  = items.filter(i => i.rsi >= 70).length

  return (
    <section className="rsib-group">
      <div className="rsib-group-head">
        <h3>{group.label} <span className="rsib-sub">{group.sub}</span></h3>
        <span className="rsib-stats">
          <span style={{ color: '#42a5f5' }}>과매도 {nOver}</span>
          <span style={{ color: '#ef5350', marginLeft: 10 }}>과열 {nHot}</span>
        </span>
      </div>
      {filtered.length === 0 ? (
        <div className="rsib-empty">해당 조건 없음</div>
      ) : (
        <table className="rsib-table">
          <thead>
            <tr><th>종목</th><th>가격</th><th>등락</th><th style={{ width: '38%' }}>RSI(14)</th></tr>
          </thead>
          <tbody>
            {filtered.map(i => (
              <tr key={i.yf_symbol} onClick={() => onSelect(i)} title="클릭 시 상세 차트">
                <td>
                  <span className="rsib-name">{i.name}</span>
                  <span className="rsib-sym">{i.symbol}</span>
                </td>
                <td className="rsib-price">{fmtPrice(i)}</td>
                <td style={{ color: i.change_pct >= 0 ? '#26a69a' : '#ef5350' }}>
                  {i.change_pct >= 0 ? '+' : ''}{i.change_pct?.toFixed(2)}%
                </td>
                <td>
                  <div className="rsib-cell">
                    <b style={{ color: rsiColor(i.rsi), width: 42 }}>{i.rsi?.toFixed(1)}</b>
                    <RsiBar rsi={i.rsi} />
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

export default function RsiBoard({ onSelectStock }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [zone, setZone] = useState('all')
  const [search, setSearch] = useState('')
  const [sortDir, setSortDir] = useState('asc')

  const load = useCallback(async (refresh = false) => {
    setLoading(true); setError(null)
    try {
      const r = await fetch(`${API}/rsi/dashboard${refresh ? '?refresh=true' : ''}`)
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      setData(await r.json())
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])
  useEffect(() => {
    const t = setInterval(() => load(), 30 * 60 * 1000)  // 캐시 주기(30분)와 동일 — 야후 경합 방지
    return () => clearInterval(t)
  }, [load])

  const handleSelect = (item) => {
    if (!onSelectStock) return
    const market = (item.market === 'KOSPI' || item.market === 'KOSDAQ') ? item.market : 'NASDAQ'
    const symbol = (item.market === 'KOSPI' || item.market === 'KOSDAQ') ? item.symbol : item.yf_symbol
    onSelectStock({ symbol, market })
  }

  return (
    <div className="rsib-root">
      <div className="rsib-toolbar">
        <div className="rsib-zones">
          {ZONES.map(z => (
            <button key={z.key}
              className={`rsib-chip ${zone === z.key ? 'active' : ''}`}
              onClick={() => setZone(z.key)}>{z.label}</button>
          ))}
        </div>
        <input className="rsib-search" placeholder="종목 검색…"
               value={search} onChange={e => setSearch(e.target.value)} />
        <button className="rsib-chip" onClick={() => setSortDir(d => d === 'asc' ? 'desc' : 'asc')}>
          RSI {sortDir === 'asc' ? '낮은순 ↑' : '높은순 ↓'}
        </button>
        <button className="rsib-chip" onClick={() => load(true)} disabled={loading}>
          {loading ? '갱신 중…' : '🔄 새로고침'}
        </button>
        {data && <span className="rsib-asof">기준 {data.as_of}{data.stale ? ' · 브리핑 시간대(이전 데이터)' : ''}</span>}
      </div>

      {error && <div className="rsib-error">불러오기 실패: {error}</div>}
      {loading && !data && <div className="rsib-loading">전체 자산 RSI 계산 중… 첫 로딩은 1~3분 걸릴 수 있습니다</div>}

      {data && (
        <div className="rsib-grid">
          {GROUPS.map(g => (
            <GroupSection key={g.key} group={g} items={data.groups[g.key] || []}
              zone={zone} search={search} sortDir={sortDir} onSelect={handleSelect} />
          ))}
        </div>
      )}

      <style>{`
        .rsib-root { padding: 16px; }
        .rsib-toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
        .rsib-zones { display: flex; gap: 6px; }
        .rsib-chip { background: #1e222d; border: 1px solid #2a2e39; color: #ccc;
                     border-radius: 16px; padding: 5px 12px; font-size: 13px; cursor: pointer; }
        .rsib-chip.active { background: #2962ff; border-color: #2962ff; color: #fff; }
        .rsib-chip:disabled { opacity: .5; }
        .rsib-search { background: #1e222d; border: 1px solid #2a2e39; color: #eee;
                       border-radius: 8px; padding: 6px 10px; font-size: 13px; width: 150px; }
        .rsib-asof { color: #777; font-size: 12px; margin-left: auto; }
        .rsib-error { color: #ef5350; padding: 12px; }
        .rsib-loading { color: #999; padding: 40px; text-align: center; }
        .rsib-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
        .rsib-group { background: #161a22; border: 1px solid #232734; border-radius: 12px;
                      padding: 12px 14px; max-height: 560px; overflow-y: auto; }
        .rsib-group-head { display: flex; justify-content: space-between; align-items: baseline;
                           position: sticky; top: -12px; background: #161a22; padding: 6px 0; z-index: 1; }
        .rsib-group-head h3 { margin: 0; font-size: 15px; color: #eee; }
        .rsib-sub { color: #666; font-size: 12px; font-weight: normal; margin-left: 6px; }
        .rsib-stats { font-size: 12px; }
        .rsib-empty { color: #666; padding: 16px; text-align: center; font-size: 13px; }
        .rsib-table { width: 100%; border-collapse: collapse; font-size: 13px; }
        .rsib-table th { color: #667; text-align: left; font-weight: normal; font-size: 11px;
                         padding: 4px 6px; border-bottom: 1px solid #232734; }
        .rsib-table td { padding: 6px; border-bottom: 1px solid #1c2029; color: #ddd; }
        .rsib-table tbody tr { cursor: pointer; }
        .rsib-table tbody tr:hover { background: #1c2130; }
        .rsib-name { display: block; }
        .rsib-sym { color: #556; font-size: 11px; }
        .rsib-price { white-space: nowrap; }
        .rsib-cell { display: flex; align-items: center; gap: 8px; }
        .rsib-bar { position: relative; flex: 1; height: 6px; background: #232734; border-radius: 3px; }
        .rsib-bar-zone { position: absolute; top: 0; height: 100%; opacity: .25; }
        .rsib-bar-low { left: 0; width: 30%; background: #42a5f5; border-radius: 3px 0 0 3px; }
        .rsib-bar-high { left: 70%; width: 30%; background: #ef5350; border-radius: 0 3px 3px 0; }
        .rsib-bar-dot { position: absolute; top: 50%; width: 10px; height: 10px; border-radius: 50%;
                        transform: translate(-50%, -50%); box-shadow: 0 0 4px rgba(0,0,0,.6); }
      `}</style>
    </div>
  )
}
