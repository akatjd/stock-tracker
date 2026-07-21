import { useState, useRef, useEffect, useCallback } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  Area, AreaChart, ComposedChart, Bar, ReferenceLine, Legend, Cell
} from 'recharts'
import TradingChart from './components/TradingChart'
import Dashboard from './components/Dashboard'
import RsiBoard from './components/RsiBoard'
import './App.css'

function App() {
  const [stocks, setStocks] = useState([])

  // 종목 상세 모달 상태
  const [selectedStock, setSelectedStock] = useState(null)
  const [stockDetail, setStockDetail] = useState(null)

  // 차트 지표 토글 상태
  const [chartIndicators, setChartIndicators] = useState({
    ma5: true,
    ma20: true,
    ma60: false,
    ma120: false,
    bollinger: true,
    supportResistance: true,
    volume: true,
    rsi: true,
    macd: true
  })
  // 차트 기간/봉 타입 상태
  const [chartPeriod, setChartPeriod] = useState('6mo')  // 1mo, 3mo, 6mo, 1y, 2y, 5y
  const [chartInterval, setChartInterval] = useState('1d')  // 1h, 4h, 1d, 1wk, 1mo
  const [isLoadingDetail, setIsLoadingDetail] = useState(false)
  const [showDetail, setShowDetail] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)
  const [market, setMarket] = useState('all')
  const [rsiThreshold, setRsiThreshold] = useState(30)
  const [limit, setLimit] = useState(500)
  const [scanInfo, setScanInfo] = useState(null)
  const [marketCap, setMarketCap] = useState('all')
  const [sector, setSector] = useState('all')
  const [period, setPeriod] = useState('day')  // 봉 타입: day, week, month

  // 실시간 진행 상황 상태
  const [progress, setProgress] = useState({ current: 0, total: 0, percent: 0 })
  const [currentStock, setCurrentStock] = useState({ symbol: '', market: '' })
  const [foundCount, setFoundCount] = useState(0)
  const eventSourceRef = useRef(null)
  const [showOnlyOversold, setShowOnlyOversold] = useState(false)

  // 정렬 상태
  const [sortColumn, setSortColumn] = useState('rsi')  // 기본 RSI 정렬
  const [sortDirection, setSortDirection] = useState('asc')  // 'asc' | 'desc'

  // 미리보기 상태
  const [previewData, setPreviewData] = useState(null)
  const [isLoadingPreview, setIsLoadingPreview] = useState(false)
  const [showPreview, setShowPreview] = useState(false)
  const [previewPage, setPreviewPage] = useState(1)
  const [previewSearch, setPreviewSearch] = useState('')
  const [searchInput, setSearchInput] = useState('')

  // 커스텀 종목 추가 상태
  const [customStocks, setCustomStocks] = useState([])
  const [addStockInput, setAddStockInput] = useState('')
  const [addStockMarket, setAddStockMarket] = useState('KOSPI')
  const [isValidating, setIsValidating] = useState(false)
  const [validationMessage, setValidationMessage] = useState(null)  // { type: 'error' | 'success', text: string }

  // 종목 직접 검색 상태
  const [directSearchSymbol, setDirectSearchSymbol] = useState('')
  const [directSearchMarket, setDirectSearchMarket] = useState('KOSPI')
  const [isSearching, setIsSearching] = useState(false)
  const [searchError, setSearchError] = useState(null)

  // 백테스트 상태
  const [backtestResult, setBacktestResult] = useState(null)
  const [isBacktesting, setIsBacktesting] = useState(false)
  const [backtestParams, setBacktestParams] = useState({
    strategy: 'rsi',
    buy_rsi: 30,
    sell_rsi: 70,
    period: '2y',
    initial_capital: 10000000
  })
  const [showBacktest, setShowBacktest] = useState(false)

  // 실시간 자동갱신 상태
  const [autoRefresh, setAutoRefresh] = useState(false)
  const [refreshInterval, setRefreshInterval] = useState(30) // 초 단위
  const [lastRefreshTime, setLastRefreshTime] = useState(null)
  const [priceFlash, setPriceFlash] = useState(null) // 'up' | 'down' | null
  const autoRefreshRef = useRef(null)
  const prevPriceRef = useRef(null)

  // 자동완성 상태
  const [suggestions, setSuggestions] = useState([])
  const [showSuggestions, setShowSuggestions] = useState(false)
  const [isLoadingSuggestions, setIsLoadingSuggestions] = useState(false)
  const searchTimeoutRef = useRef(null)
  const searchInputRef = useRef(null)

  // 탭 상태
  const [activeTab, setActiveTab] = useState('scanner')

  // 채팅 상태
  const [chatMessages, setChatMessages] = useState([
    { role: 'assistant', content: '안녕하세요! 주식 분석 AI입니다.\n종목 RSI 조회, 과매도 스캔, 종목 검색을 도와드립니다.\n\n예시: "삼성전자 RSI 알려줘", "나스닥 과매도 종목 찾아줘"' }
  ])
  const [chatInput, setChatInput] = useState('')
  const [isChatLoading, setIsChatLoading] = useState(false)
  const chatBottomRef = useRef(null)

  // === [CLAUDE-PRO ADDON] === 모델 토글 (ollama=로컬, claude=Pro) ===
  const [chatBackend, setChatBackend] = useState('ollama')   // 'ollama' | 'claude'
  const [claudeModel, setClaudeModel] = useState('sonnet')   // 'sonnet' | 'haiku' | 'opus'
  const [toolUseLog, setToolUseLog] = useState([])
  // === [/CLAUDE-PRO ADDON] ===

  // 기업 개요 펼침 상태
  const [overviewExpanded, setOverviewExpanded] = useState(false)

  // 수급 동향 (한국 주식 전용)
  const [investorData, setInvestorData] = useState(null)

  // 채팅 전송
  const sendChat = async () => {
    const msg = chatInput.trim()
    if (!msg || isChatLoading) return

    setChatInput('')
    setChatMessages(prev => [...prev, { role: 'user', content: msg }])
    setIsChatLoading(true)

    // 스트리밍 응답용 빈 assistant 메시지 미리 추가
    setChatMessages(prev => [...prev, { role: 'assistant', content: '' }])

    try {
      // === [CLAUDE-PRO ADDON] === 백엔드 분기 ===
      const url = chatBackend === 'claude'
        ? `http://localhost:8002/chat/claude/stream?message=${encodeURIComponent(msg)}&model=${claudeModel}`
        : `http://localhost:8002/chat/stream?message=${encodeURIComponent(msg)}`
      // 도구 호출 로그 초기화
      if (chatBackend === 'claude') setToolUseLog([])
      // === [/CLAUDE-PRO ADDON] ===
      const es = new EventSource(url)

      es.onmessage = (e) => {
        const data = JSON.parse(e.data)
        if (data.type === 'token') {
          setChatMessages(prev => {
            const updated = [...prev]
            updated[updated.length - 1] = {
              ...updated[updated.length - 1],
              content: updated[updated.length - 1].content + data.content
            }
            return updated
          })
        } else if (data.type === 'tool_use') {
          // === [CLAUDE-PRO ADDON] === 도구 호출 표시 ===
          const niceName = (data.name || '').replace(/^mcp__quant__/, '')
          setToolUseLog(prev => [...prev, niceName])
          // === [/CLAUDE-PRO ADDON] ===
        } else if (data.type === 'error') {
          setChatMessages(prev => {
            const updated = [...prev]
            updated[updated.length - 1] = { role: 'assistant', content: `❌ ${data.message}` }
            return updated
          })
          es.close()
          setIsChatLoading(false)
        } else if (data.type === 'done') {
          es.close()
          setIsChatLoading(false)
        }
      }

      es.onerror = () => {
        es.close()
        setIsChatLoading(false)
        setChatMessages(prev => {
          const updated = [...prev]
          if (updated[updated.length - 1].content === '') {
            updated[updated.length - 1] = { role: 'assistant', content: '오류가 발생했습니다. 에이전트 서버(8002)가 실행 중인지 확인해주세요.' }
          }
          return updated
        })
      }
    } catch (err) {
      setIsChatLoading(false)
    }
  }

  // 채팅 초기화
  const resetChat = async () => {
    await fetch('http://localhost:8002/chat/history', { method: 'DELETE' })
    setChatMessages([{ role: 'assistant', content: '대화가 초기화되었습니다. 무엇을 도와드릴까요?' }])
  }

  // 채팅 스크롤
  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages])

  // 미리보기 함수
  const fetchPreview = async (page = 1, search = '') => {
    setIsLoadingPreview(true)
    setError(null)

    try {
      let url = `http://localhost:8001/api/v1/scan/preview?market=${market}&limit=${limit}&market_cap=${marketCap}&sector=${sector}&page=${page}&page_size=50`
      if (search) {
        url += `&search=${encodeURIComponent(search)}`
      }
      const response = await fetch(url)
      const data = await response.json()
      setPreviewData(data)
      setPreviewPage(page)
      setPreviewSearch(search)
      setShowPreview(true)
    } catch (err) {
      setError('미리보기를 불러오는데 실패했습니다: ' + err.message)
    } finally {
      setIsLoadingPreview(false)
    }
  }

  // 페이지 변경
  const handlePageChange = (newPage) => {
    fetchPreview(newPage, previewSearch)
  }

  // 검색 실행
  const handleSearch = () => {
    setPreviewPage(1)
    fetchPreview(1, searchInput)
  }

  // 검색 초기화
  const handleSearchReset = () => {
    setSearchInput('')
    setPreviewSearch('')
    fetchPreview(1, '')
  }

  // 미리보기 닫기
  const closePreview = () => {
    setShowPreview(false)
    setPreviewData(null)
    setPreviewPage(1)
    setPreviewSearch('')
    setSearchInput('')
    setValidationMessage(null)
  }

  // 커스텀 종목 추가
  const handleAddStock = async () => {
    if (!addStockInput.trim()) return

    const symbol = addStockInput.trim().toUpperCase()
    setValidationMessage(null)

    // 1. 이미 커스텀 목록에 추가된 종목인지 확인
    if (customStocks.some(s => s.symbol === symbol && s.market === addStockMarket)) {
      setValidationMessage({ type: 'error', text: '이미 추가된 종목입니다.' })
      return
    }

    setIsValidating(true)
    try {
      // 2. 미리보기 API로 전체 목록에서 종목 검색 (해당 시장에서만)
      const previewCheckUrl = `http://localhost:8001/api/v1/scan/preview?market=${addStockMarket.toLowerCase()}&limit=500&search=${encodeURIComponent(symbol)}&page=1&page_size=10`
      const previewResponse = await fetch(previewCheckUrl)
      const previewResult = await previewResponse.json()

      // 정확히 같은 종목코드가 있는지 확인
      const existsInPreview = previewResult.stocks.some(
        s => s.symbol === symbol && s.market === addStockMarket
      )
      if (existsInPreview) {
        setValidationMessage({ type: 'error', text: '이미 스캔 목록에 포함된 종목입니다.' })
        setIsValidating(false)
        return
      }

      // 3. 백엔드 API로 종목 존재 여부 검증
      const response = await fetch(
        `http://localhost:8001/api/v1/stock/validate?symbol=${encodeURIComponent(symbol)}&market=${encodeURIComponent(addStockMarket)}`
      )
      const result = await response.json()

      if (!result.valid) {
        setValidationMessage({ type: 'error', text: result.message })
        return
      }

      // 검증 성공: 종목 추가
      const newStock = {
        symbol: result.symbol,
        name: result.name,
        market: addStockMarket,
        isCustom: true
      }

      setCustomStocks(prev => [...prev, newStock])
      setAddStockInput('')
      setValidationMessage({ type: 'success', text: `${result.name} (${result.symbol}) 추가됨` })

      // 성공 메시지 3초 후 제거
      setTimeout(() => setValidationMessage(null), 3000)

    } catch (err) {
      setValidationMessage({ type: 'error', text: '종목 검증 중 오류가 발생했습니다.' })
    } finally {
      setIsValidating(false)
    }
  }

  // 커스텀 종목 삭제
  const handleRemoveStock = (symbol, market) => {
    setCustomStocks(prev => prev.filter(s => !(s.symbol === symbol && s.market === market)))
  }

  // 커스텀 종목 전체 삭제
  const handleClearCustomStocks = () => {
    setCustomStocks([])
  }

  // 종목 상세 정보 조회
  const fetchStockDetail = async (stock, period = chartPeriod, interval = chartInterval) => {
    setSelectedStock(stock)
    setIsLoadingDetail(true)
    setShowDetail(true)
    setStockDetail(null)
    setOverviewExpanded(false)
    // 차트 컨트롤 state도 동기화 (스캐너 봉 타입 → 팝업 봉 타입)
    setChartPeriod(period)
    setChartInterval(interval)

    try {
      const response = await fetch(
        `http://localhost:8001/api/v1/stock/detail/${encodeURIComponent(stock.symbol)}?market=${encodeURIComponent(stock.market)}&period=${period}&interval=${interval}`
      )
      const data = await response.json()

      if (data.error) {
        setStockDetail({ error: data.error })
      } else {
        setStockDetail(data)
      }
    } catch (err) {
      setStockDetail({ error: '상세 정보를 불러오는데 실패했습니다.' })
    } finally {
      setIsLoadingDetail(false)
    }

    // 한국 주식이면 수급 동향도 병렬 조회
    setInvestorData(null)
    if (['KOSPI', 'KOSDAQ'].includes(stock.market)) {
      try {
        const r = await fetch(
          `http://localhost:8001/api/v1/stock/${encodeURIComponent(stock.symbol)}/investor?market=${stock.market}`
        )
        const d = await r.json()
        if (d.available) setInvestorData(d)
      } catch (err) {
        // 수급 데이터 실패는 silent
      }
    }
  }

  // 차트 기간/봉 타입 변경 시 데이터 새로고침
  const refreshChartData = async (newPeriod, newInterval) => {
    if (!selectedStock) return

    setChartPeriod(newPeriod)
    setChartInterval(newInterval)
    setIsLoadingDetail(true)

    try {
      const response = await fetch(
        `http://localhost:8001/api/v1/stock/detail/${encodeURIComponent(selectedStock.symbol)}?market=${encodeURIComponent(selectedStock.market)}&period=${newPeriod}&interval=${newInterval}`
      )
      const data = await response.json()

      if (!data.error) {
        setStockDetail(data)
      }
    } catch (err) {
      console.error('Failed to refresh chart data:', err)
    } finally {
      setIsLoadingDetail(false)
    }
  }

  // 상세 모달 닫기
  const closeDetail = () => {
    setShowDetail(false)
    setSelectedStock(null)
    setStockDetail(null)
    setBacktestResult(null)
    setShowBacktest(false)
    // 초기값으로 리셋
    setChartPeriod('6mo')
    setChartInterval('1d')
  }

  // 백테스트 실행
  const runBacktest = async () => {
    if (!selectedStock) return
    setIsBacktesting(true)
    setBacktestResult(null)

    try {
      const params = new URLSearchParams({
        market: selectedStock.market,
        strategy: backtestParams.strategy,
        buy_rsi: backtestParams.buy_rsi,
        sell_rsi: backtestParams.sell_rsi,
        period: backtestParams.period,
        initial_capital: backtestParams.initial_capital
      })
      const response = await fetch(
        `http://localhost:8001/api/v1/stock/${encodeURIComponent(selectedStock.symbol)}/backtest?${params}`
      )
      const data = await response.json()
      setBacktestResult(data)
    } catch (err) {
      setBacktestResult({ error: '백테스트 실행 중 오류가 발생했습니다.' })
    } finally {
      setIsBacktesting(false)
    }
  }

  // 실시간 시세 조회 (경량)
  const fetchQuote = useCallback(async () => {
    if (!selectedStock) return

    try {
      const response = await fetch(
        `http://localhost:8001/api/v1/stock/${encodeURIComponent(selectedStock.symbol)}/quote?market=${encodeURIComponent(selectedStock.market)}`
      )

      // API 응답 실패 시 무시
      if (!response.ok) return

      const data = await response.json()

      // 에러 응답이거나 current_price가 없으면 무시
      if (data.error || data.detail || data.current_price === undefined) return

      setStockDetail(prev => {
        if (!prev || prev.error) return prev

        // 가격 변동 감지 → 깜빡임 효과
        const oldPrice = prev.current_price
        const newPrice = data.current_price

        if (oldPrice !== newPrice && newPrice !== 0) {
          setPriceFlash(newPrice > oldPrice ? 'up' : 'down')
          setTimeout(() => setPriceFlash(null), 1000)
        }

        prevPriceRef.current = oldPrice

        // 유효한 값만 업데이트 (0이나 undefined면 기존값 유지)
        return {
          ...prev,
          current_price: newPrice || prev.current_price,
          change: data.change ?? prev.change,
          change_percent: data.change_percent ?? prev.change_percent,
          volume: data.volume || prev.volume,
          current_price_krw: data.current_price_krw || prev.current_price_krw,
          exchange_rate: data.exchange_rate || prev.exchange_rate
        }
      })

      setLastRefreshTime(new Date())
    } catch (err) {
      console.error('Quote fetch failed:', err)
    }
  }, [selectedStock])

  // 자동갱신 타이머 관리
  useEffect(() => {
    if (autoRefresh && showDetail && selectedStock) {
      // 시작 시 즉시 한번 조회
      fetchQuote()
      autoRefreshRef.current = setInterval(fetchQuote, refreshInterval * 1000)
    }

    return () => {
      if (autoRefreshRef.current) {
        clearInterval(autoRefreshRef.current)
        autoRefreshRef.current = null
      }
    }
  }, [autoRefresh, showDetail, selectedStock, refreshInterval, fetchQuote])

  // 모달 닫을 때 자동갱신 정리
  useEffect(() => {
    if (!showDetail) {
      setAutoRefresh(false)
      setPriceFlash(null)
      prevPriceRef.current = null
    }
  }, [showDetail])

  // 자동완성 검색
  const fetchSuggestions = async (query) => {
    if (!query || query.length < 1) {
      setSuggestions([])
      setShowSuggestions(false)
      return
    }

    setIsLoadingSuggestions(true)
    try {
      const response = await fetch(
        `http://localhost:8001/api/v1/stock/search?query=${encodeURIComponent(query)}&limit=10`
      )
      const data = await response.json()
      setSuggestions(data.results || [])
      setShowSuggestions(true)
    } catch (err) {
      console.error('Failed to fetch suggestions:', err)
      setSuggestions([])
    } finally {
      setIsLoadingSuggestions(false)
    }
  }

  // 검색어 변경 핸들러 (디바운스 적용)
  const handleSearchInputChange = (e) => {
    const value = e.target.value
    setDirectSearchSymbol(value)
    setSearchError(null)

    // 기존 타이머 취소
    if (searchTimeoutRef.current) {
      clearTimeout(searchTimeoutRef.current)
    }

    // 300ms 후에 자동완성 검색
    searchTimeoutRef.current = setTimeout(() => {
      fetchSuggestions(value)
    }, 300)
  }

  // 자동완성 항목 선택
  const handleSelectSuggestion = (suggestion) => {
    setShowSuggestions(false)
    setSuggestions([])
    setDirectSearchSymbol('')
    setSearchError(null)

    const stock = {
      symbol: suggestion.symbol,
      name: suggestion.name,
      market: suggestion.market
    }
    fetchStockDetail(stock)
  }

  // 종목 직접 검색
  const handleDirectSearch = async () => {
    if (!directSearchSymbol.trim()) {
      setSearchError('종목 코드를 입력해주세요.')
      return
    }

    // 자동완성 숨기기
    setShowSuggestions(false)
    setSuggestions([])

    const symbol = directSearchSymbol.trim().toUpperCase()
    setIsSearching(true)
    setSearchError(null)

    try {
      // 먼저 종목 유효성 검사
      const validateResponse = await fetch(
        `http://localhost:8001/api/v1/stock/validate?symbol=${encodeURIComponent(symbol)}&market=${directSearchMarket}`
      )
      const validateData = await validateResponse.json()

      if (!validateData.valid) {
        setSearchError(validateData.message || '유효하지 않은 종목입니다.')
        setIsSearching(false)
        return
      }

      // 유효한 종목이면 상세 정보 조회
      const stock = {
        symbol: symbol,
        name: validateData.name || symbol,
        market: directSearchMarket
      }

      setDirectSearchSymbol('')
      setSearchError(null)
      fetchStockDetail(stock)
    } catch (err) {
      setSearchError('종목 검색에 실패했습니다: ' + err.message)
    } finally {
      setIsSearching(false)
    }
  }

  // Enter 키로 검색, ESC로 자동완성 닫기
  const handleSearchKeyDown = (e) => {
    if (e.key === 'Enter') {
      // 자동완성 목록에 항목이 있으면 첫 번째 선택
      if (showSuggestions && suggestions.length > 0) {
        handleSelectSuggestion(suggestions[0])
      } else {
        handleDirectSearch()
      }
    } else if (e.key === 'Escape') {
      setShowSuggestions(false)
    }
  }

  // 검색창 포커스 아웃 시 자동완성 숨기기 (약간의 지연)
  const handleSearchBlur = () => {
    setTimeout(() => {
      setShowSuggestions(false)
    }, 200)
  }

  // 숫자 포맷팅 (억/조 단위)
  const formatNumber = (num, isKorean = false) => {
    if (!num) return '-'
    if (isKorean) {
      const billions = num / 100000000
      if (billions >= 10000) return `${(billions / 10000).toFixed(1)}조`
      return `${Math.round(billions).toLocaleString()}억`
    } else {
      if (num >= 1000000000000) return `$${(num / 1000000000000).toFixed(2)}T`
      if (num >= 1000000000) return `$${(num / 1000000000).toFixed(2)}B`
      if (num >= 1000000) return `$${(num / 1000000).toFixed(2)}M`
      return `$${num.toLocaleString()}`
    }
  }

  // 퍼센트 포맷팅
  const formatPercent = (value) => {
    if (value === null || value === undefined) return '-'
    return `${(value * 100).toFixed(2)}%`
  }

  // 미리보기에서 스캔 시작
  const startScanFromPreview = () => {
    setShowPreview(false)
    scanOversold()
  }

  const scanOversold = () => {
    setIsLoading(true)
    setError(null)
    setStocks([])
    setProgress({ current: 0, total: 0, percent: 0 })
    setCurrentStock({ symbol: '', market: '' })
    setFoundCount(0)
    setScanInfo(null)

    // 기존 연결 정리
    if (eventSourceRef.current) {
      eventSourceRef.current.close()
    }

    // 커스텀 종목을 쿼리에 추가
    let url = `http://localhost:8001/api/v1/scan/oversold/stream?market=${market}&rsi_threshold=${rsiThreshold}&limit=${limit}&market_cap=${marketCap}&sector=${sector}&period=${period}`
    if (customStocks.length > 0) {
      url += `&custom_stocks=${encodeURIComponent(JSON.stringify(customStocks))}`
    }
    const eventSource = new EventSource(url)
    eventSourceRef.current = eventSource

    eventSource.onmessage = (event) => {
      const data = JSON.parse(event.data)

      switch (data.type) {
        case 'connected':
          // 연결 성공
          console.log('SSE connected:', data.message)
          break

        case 'start':
          // 스캔 시작, 총 종목 수 수신
          setProgress(prev => ({ ...prev, total: data.total }))
          break

        case 'progress':
          setProgress({
            current: data.current,
            total: data.total,
            percent: data.percent
          })
          setCurrentStock({
            symbol: data.symbol,
            market: data.market
          })
          setFoundCount(data.found)
          break

        case 'found':
          // 실시간으로 발견된 종목 추가
          setStocks(prev => [...prev, data.stock].sort((a, b) => a.rsi - b.rsi))
          break

        case 'complete':
          setStocks(data.results)
          const oversoldCount = data.results.filter(s => s.is_oversold).length
          setScanInfo({
            total: data.total_count,
            oversold: oversoldCount,
            market: market,
            threshold: rsiThreshold
          })
          setIsLoading(false)
          eventSource.close()
          break

        case 'error':
          setError(data.message)
          setIsLoading(false)
          eventSource.close()
          break

        case 'heartbeat':
          // 연결 유지용, 무시
          break
      }
    }

    eventSource.onerror = () => {
      setError('스캔 연결이 끊어졌습니다')
      setIsLoading(false)
      eventSource.close()
    }
  }

  const cancelScan = () => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close()
      eventSourceRef.current = null
    }
    setIsLoading(false)
  }

  const getMarketLabel = (m) => {
    switch (m) {
      case 'US': return '미국'
      case 'KR': return '한국'
      case 'KOSPI': return 'KOSPI'
      case 'KOSDAQ': return 'KOSDAQ'
      case 'NASDAQ': return 'NASDAQ'
      case 'DOW': return 'DOW'
      default: return m
    }
  }

  const getSectorLabel = (sector) => {
    const labels = {
      technology: '기술',
      finance: '금융',
      healthcare: '헬스케어',
      consumer: '소비재',
      industrial: '산업재',
      energy: '에너지',
      utilities: '유틸리티',
      materials: '소재',
      realestate: '부동산',
      communication: '통신'
    }
    return labels[sector] || '-'
  }

  const getMarketCapLabel = (cap) => {
    const labels = {
      large: '대형',
      mid: '중형',
      small: '소형'
    }
    return labels[cap] || '-'
  }

  const formatMarketCap = (marketCap, market) => {
    if (!marketCap) return '-'

    // 한국 주식: 원화 기준으로 억 단위 (1억 = 100,000,000)
    // 미국 주식: 달러 기준으로 억 단위 환산 (환율 약 1,350원 가정)
    const isKorean = ['KOSPI', 'KOSDAQ'].includes(market)

    if (isKorean) {
      // 한국: 원화를 억 단위로 변환
      const billions = marketCap / 100000000
      if (billions >= 10000) {
        return `${(billions / 10000).toFixed(1)}조`
      }
      return `${Math.round(billions).toLocaleString()}억`
    } else {
      // 미국: 달러를 원화 억 단위로 환산 (1달러 = 1,350원)
      const krwValue = marketCap * 1350
      const billions = krwValue / 100000000
      if (billions >= 10000) {
        return `${(billions / 10000).toFixed(1)}조`
      }
      return `${Math.round(billions).toLocaleString()}억`
    }
  }

  const getRsiColor = (rsi) => {
    if (rsi <= 20) return '#dc2626'
    if (rsi <= 30) return '#f97316'
    return '#22c55e'
  }

  const getPeriodLabel = (p) => {
    switch (p) {
      case 'day': return '일봉'
      case 'week': return '주봉'
      case 'month': return '월봉'
      default: return p
    }
  }

  // 정렬 핸들러
  const handleSort = (column) => {
    if (sortColumn === column) {
      // 같은 칼럼 클릭 시 방향 전환
      setSortDirection(prev => prev === 'asc' ? 'desc' : 'asc')
    } else {
      // 다른 칼럼 클릭 시 해당 칼럼으로 오름차순 정렬
      setSortColumn(column)
      setSortDirection('asc')
    }
  }

  // 정렬된 주식 목록 반환
  const getSortedStocks = () => {
    const filtered = showOnlyOversold ? stocks.filter(s => s.is_oversold) : stocks

    return [...filtered].sort((a, b) => {
      let aVal, bVal

      switch (sortColumn) {
        case 'market':
          aVal = a.market || ''
          bVal = b.market || ''
          break
        case 'symbol':
          aVal = a.symbol || ''
          bVal = b.symbol || ''
          break
        case 'name':
          aVal = a.name || ''
          bVal = b.name || ''
          break
        case 'sector':
          aVal = a.sector || ''
          bVal = b.sector || ''
          break
        case 'market_cap':
          aVal = a.market_cap || 0
          bVal = b.market_cap || 0
          break
        case 'price':
          aVal = a.price || 0
          bVal = b.price || 0
          break
        case 'change_percent':
          aVal = a.change_percent || 0
          bVal = b.change_percent || 0
          break
        case 'rsi':
          aVal = a.rsi || 0
          bVal = b.rsi || 0
          break
        default:
          return 0
      }

      // 문자열 비교
      if (typeof aVal === 'string') {
        const cmp = aVal.localeCompare(bVal, 'ko')
        return sortDirection === 'asc' ? cmp : -cmp
      }

      // 숫자 비교
      const cmp = aVal - bVal
      return sortDirection === 'asc' ? cmp : -cmp
    })
  }

  // 정렬 아이콘
  const SortIcon = ({ column }) => {
    if (sortColumn !== column) {
      return <span className="sort-icon inactive">⇅</span>
    }
    return <span className="sort-icon active">{sortDirection === 'asc' ? '↑' : '↓'}</span>
  }

  return (
    <div className="app">
      <header className="header">
        <div className="header-top">
          <div className="header-title">
            <h1>RSI 과매도 스캐너</h1>
            <p>일봉/주봉/월봉 RSI가 30 이하인 종목을 찾아보세요</p>
          </div>
          <div className="stock-search">
            <div className="search-inputs">
              <div className="search-input-wrapper">
                <input
                  ref={searchInputRef}
                  type="text"
                  value={directSearchSymbol}
                  onChange={handleSearchInputChange}
                  onKeyDown={handleSearchKeyDown}
                  onBlur={handleSearchBlur}
                  onFocus={() => directSearchSymbol && fetchSuggestions(directSearchSymbol)}
                  placeholder="종목명/코드 (예: 삼성전자, APPLE, 005930)"
                  className="search-input"
                  autoComplete="off"
                />
                {/* 자동완성 드롭다운 */}
                {showSuggestions && suggestions.length > 0 && (
                  <div className="search-suggestions">
                    {suggestions.map((suggestion, index) => (
                      <div
                        key={`${suggestion.symbol}-${suggestion.market}-${index}`}
                        className="suggestion-item"
                        onMouseDown={() => handleSelectSuggestion(suggestion)}
                      >
                        <span className="suggestion-symbol">{suggestion.symbol}</span>
                        <span className="suggestion-name">{suggestion.name}</span>
                        <span className={`suggestion-market ${suggestion.market.toLowerCase()}`}>
                          {suggestion.market}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
                {isLoadingSuggestions && (
                  <div className="search-loading">검색중...</div>
                )}
              </div>
              <button
                onClick={handleDirectSearch}
                disabled={isSearching}
                className="search-button"
              >
                {isSearching ? '검색중...' : '검색'}
              </button>
            </div>
            {searchError && <div className="search-error">{searchError}</div>}
          </div>
        </div>
      </header>

      <div className="tab-bar">
        <button
          className={`tab-btn ${activeTab === 'dashboard' ? 'active' : ''}`}
          onClick={() => setActiveTab('dashboard')}
        >
          📊 대시보드
        </button>
        <button
          className={`tab-btn ${activeTab === 'scanner' ? 'active' : ''}`}
          onClick={() => setActiveTab('scanner')}
        >
          🔍 RSI 스캐너
        </button>
        <button
          className={`tab-btn ${activeTab === 'rsiboard' ? 'active' : ''}`}
          onClick={() => setActiveTab('rsiboard')}
        >
          📉 RSI 보드
        </button>
        <button
          className={`tab-btn ${activeTab === 'chat' ? 'active' : ''}`}
          onClick={() => setActiveTab('chat')}
        >
          🤖 AI 어시스턴트
        </button>
      </div>

      <main className="main">
        {activeTab === 'dashboard' && (
          <Dashboard
            onSelectStock={({ symbol, market }) => fetchStockDetail({ symbol, market })}
          />
        )}
        {activeTab === 'rsiboard' && (
          <RsiBoard
            onSelectStock={({ symbol, market }) => fetchStockDetail({ symbol, market })}
          />
        )}
        {activeTab === 'chat' && (
          <div className="chat-container">
            {/* === [CLAUDE-PRO ADDON] === 백엔드/모델 토글 === */}
            <div style={{
              display: 'flex', alignItems: 'center', gap: '8px',
              padding: '8px 12px', borderBottom: '1px solid #2a2e39',
              background: '#1a1d24', fontSize: '13px'
            }}>
              <span style={{ color: '#888' }}>모델:</span>
              <button
                onClick={() => setChatBackend('ollama')}
                style={{
                  padding: '4px 10px', borderRadius: '4px', cursor: 'pointer',
                  border: 'none', fontSize: '12px',
                  background: chatBackend === 'ollama' ? '#2962ff' : '#2a2e39',
                  color: chatBackend === 'ollama' ? '#fff' : '#aaa'
                }}
              >🖥️ Ollama (로컬)</button>
              <button
                onClick={() => setChatBackend('claude')}
                style={{
                  padding: '4px 10px', borderRadius: '4px', cursor: 'pointer',
                  border: 'none', fontSize: '12px',
                  background: chatBackend === 'claude' ? '#d97706' : '#2a2e39',
                  color: chatBackend === 'claude' ? '#fff' : '#aaa'
                }}
              >☁️ Claude (Pro)</button>
              {chatBackend === 'claude' && (
                <select
                  value={claudeModel}
                  onChange={e => setClaudeModel(e.target.value)}
                  style={{
                    padding: '4px 8px', borderRadius: '4px',
                    background: '#2a2e39', color: '#eee', border: '1px solid #444',
                    fontSize: '12px', marginLeft: '4px'
                  }}
                >
                  <option value="haiku">Haiku (빠름)</option>
                  <option value="sonnet">Sonnet (균형)</option>
                  <option value="opus">Opus (최고 성능)</option>
                </select>
              )}
              {chatBackend === 'claude' && toolUseLog.length > 0 && (
                <span style={{ marginLeft: 'auto', color: '#888', fontSize: '11px' }}>
                  🔧 {toolUseLog.slice(-3).join(' → ')}
                </span>
              )}
            </div>
            {/* === [/CLAUDE-PRO ADDON] === */}
            <div className="chat-messages">
              {chatMessages.map((msg, i) => (
                <div key={i} className={`chat-message ${msg.role}`}>
                  <div className="chat-bubble">
                    {msg.content.split('\n').map((line, j) => (
                      <span key={j}>{line}{j < msg.content.split('\n').length - 1 && <br />}</span>
                    ))}
                    {isChatLoading && i === chatMessages.length - 1 && msg.role === 'assistant' && (
                      <span className="chat-cursor">▍</span>
                    )}
                  </div>
                </div>
              ))}
              <div ref={chatBottomRef} />
            </div>
            <div className="chat-input-area">
              <button className="chat-reset-btn" onClick={resetChat} title="대화 초기화">↺</button>
              <input
                className="chat-input"
                type="text"
                value={chatInput}
                onChange={e => setChatInput(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && sendChat()}
                placeholder="질문을 입력하세요 (예: 삼성전자 RSI 알려줘)"
                disabled={isChatLoading}
              />
              <button
                className="chat-send-btn"
                onClick={sendChat}
                disabled={isChatLoading || !chatInput.trim()}
              >
                {isChatLoading ? '...' : '전송'}
              </button>
            </div>
          </div>
        )}

        <div className="scanner-content" style={activeTab === 'scanner' ? {} : {height: 0, overflow: 'hidden', pointerEvents: 'none'}}>
        <div className="controls">
          <div className="control-group">
            <label>시장 선택</label>
            <select value={market} onChange={(e) => setMarket(e.target.value)}>
              <option value="all">전체</option>
              <optgroup label="한국">
                <option value="kr">한국 전체 (KOSPI + KOSDAQ)</option>
                <option value="kospi">KOSPI</option>
                <option value="kosdaq">KOSDAQ</option>
              </optgroup>
              <optgroup label="미국">
                <option value="us">미국 전체 (NASDAQ + DOW)</option>
                <option value="nasdaq">NASDAQ</option>
                <option value="dow">DOW (다우존스 30)</option>
              </optgroup>
            </select>
          </div>

          <div className="control-group">
            <label>봉 타입</label>
            <select value={period} onChange={(e) => setPeriod(e.target.value)}>
              <option value="day">일봉</option>
              <option value="week">주봉</option>
              <option value="month">월봉</option>
            </select>
          </div>

          <div className="control-group">
            <label>RSI 기준값</label>
            <input
              type="number"
              value={rsiThreshold}
              onChange={(e) => setRsiThreshold(Number(e.target.value))}
              min="1"
              max="100"
            />
          </div>

          <div className="control-group">
            <label>스캔 종목 수 (시장당)</label>
            <input
              type="number"
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
              min="10"
              max="2000"
              step="100"
            />
          </div>

          <div className="control-group">
            <label>시가총액</label>
            <select value={marketCap} onChange={(e) => setMarketCap(e.target.value)}>
              <option value="all">전체</option>
              <option value="large">대형주 (한국 10조↑ / 미국 $10B↑)</option>
              <option value="mid">중형주 (한국 1~10조 / 미국 $2~10B)</option>
              <option value="small">소형주 (한국 1조↓ / 미국 $2B↓)</option>
            </select>
          </div>

          <div className="control-group">
            <label>섹터</label>
            <select value={sector} onChange={(e) => setSector(e.target.value)}>
              <option value="all">전체</option>
              <option value="technology">기술</option>
              <option value="finance">금융</option>
              <option value="healthcare">헬스케어</option>
              <option value="consumer">소비재</option>
              <option value="industrial">산업재</option>
              <option value="energy">에너지</option>
              <option value="utilities">유틸리티</option>
              <option value="materials">소재</option>
              <option value="realestate">부동산</option>
              <option value="communication">통신</option>
            </select>
          </div>

          <button
            className="preview-button"
            onClick={() => fetchPreview()}
            disabled={isLoading || isLoadingPreview}
          >
            {isLoadingPreview ? '불러오는 중...' : '종목 미리보기'}
          </button>

          <button
            className={`scan-button ${isLoading ? 'scanning' : ''}`}
            onClick={isLoading ? cancelScan : scanOversold}
          >
            {isLoading ? '스캔 중지' : '스캔 시작'}
          </button>
        </div>

        {/* 미리보기 모달 */}
        {showPreview && previewData && (
          <div className="preview-modal">
            <div className="preview-content">
              <div className="preview-header">
                <h3>스캔 대상 종목 미리보기</h3>
                <button className="close-button" onClick={closePreview}>×</button>
              </div>

              <div className="preview-summary">
                <div className="preview-total">
                  총 <strong>{previewData.total_count.toLocaleString()}</strong>개 종목
                  {previewSearch && (
                    <span className="search-result-count">
                      {' '}(검색 결과: {previewData.filtered_count}개)
                    </span>
                  )}
                </div>
                <div className="preview-markets">
                  {Object.entries(previewData.market_counts).map(([m, count]) => (
                    <span key={m} className={`market-badge ${m.toLowerCase()}`}>
                      {m}: {count}개
                    </span>
                  ))}
                </div>
              </div>

              {/* 검색 영역 */}
              <div className="preview-search">
                <input
                  type="text"
                  placeholder="종목코드 또는 종목명 검색..."
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
                />
                <button className="search-button" onClick={handleSearch}>
                  검색
                </button>
                {previewSearch && (
                  <button className="search-reset-button" onClick={handleSearchReset}>
                    초기화
                  </button>
                )}
              </div>

              {/* 종목 추가 영역 */}
              <div className="add-stock-section">
                <div className="add-stock-header">
                  <span>종목 직접 추가</span>
                  {customStocks.length > 0 && (
                    <button className="clear-all-button" onClick={handleClearCustomStocks}>
                      전체 삭제
                    </button>
                  )}
                </div>
                <div className="add-stock-form">
                  <select
                    value={addStockMarket}
                    onChange={(e) => {
                      setAddStockMarket(e.target.value)
                      setValidationMessage(null)
                    }}
                    className="market-select"
                    disabled={isValidating}
                  >
                    <option value="KOSPI">KOSPI</option>
                    <option value="KOSDAQ">KOSDAQ</option>
                    <option value="NASDAQ">NASDAQ</option>
                    <option value="NYSE">NYSE</option>
                  </select>
                  <input
                    type="text"
                    placeholder="종목코드 입력 (예: 005930, AAPL)"
                    value={addStockInput}
                    onChange={(e) => {
                      setAddStockInput(e.target.value)
                      setValidationMessage(null)
                    }}
                    onKeyDown={(e) => e.key === 'Enter' && !isValidating && handleAddStock()}
                    disabled={isValidating}
                  />
                  <button
                    className="add-stock-button"
                    onClick={handleAddStock}
                    disabled={isValidating}
                  >
                    {isValidating ? '검증중...' : '추가'}
                  </button>
                </div>
                {validationMessage && (
                  <div className={`validation-message ${validationMessage.type}`}>
                    {validationMessage.text}
                  </div>
                )}
                {customStocks.length > 0 && (
                  <div className="custom-stocks-list">
                    {customStocks.map((stock, idx) => (
                      <div key={`custom-${stock.symbol}-${idx}`} className="custom-stock-item">
                        <span className={`market-badge small ${stock.market.toLowerCase()}`}>
                          {stock.market}
                        </span>
                        <span className="custom-stock-symbol">{stock.symbol}</span>
                        <button
                          className="remove-stock-button"
                          onClick={() => handleRemoveStock(stock.symbol, stock.market)}
                        >
                          ×
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="preview-list">
                {isLoadingPreview ? (
                  <div className="preview-loading">불러오는 중...</div>
                ) : previewData.stocks.length === 0 ? (
                  <div className="preview-empty">검색 결과가 없습니다</div>
                ) : (
                  <table>
                    <thead>
                      <tr>
                        <th>시장</th>
                        <th>종목코드</th>
                        <th>종목명</th>
                      </tr>
                    </thead>
                    <tbody>
                      {previewData.stocks.map((stock, idx) => (
                        <tr key={`${stock.symbol}-${idx}`}>
                          <td>
                            <span className={`market-badge small ${stock.market.toLowerCase()}`}>
                              {stock.market}
                            </span>
                          </td>
                          <td className="symbol">{stock.symbol}</td>
                          <td className="name">{stock.name}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              {/* 페이지네이션 */}
              {previewData.total_pages > 1 && (
                <div className="preview-pagination">
                  <button
                    className="page-button"
                    onClick={() => handlePageChange(1)}
                    disabled={!previewData.has_prev}
                  >
                    ««
                  </button>
                  <button
                    className="page-button"
                    onClick={() => handlePageChange(previewPage - 1)}
                    disabled={!previewData.has_prev}
                  >
                    «
                  </button>
                  <span className="page-info">
                    {previewPage} / {previewData.total_pages} 페이지
                  </span>
                  <button
                    className="page-button"
                    onClick={() => handlePageChange(previewPage + 1)}
                    disabled={!previewData.has_next}
                  >
                    »
                  </button>
                  <button
                    className="page-button"
                    onClick={() => handlePageChange(previewData.total_pages)}
                    disabled={!previewData.has_next}
                  >
                    »»
                  </button>
                </div>
              )}

              <div className="preview-actions">
                <button className="cancel-button" onClick={closePreview}>
                  취소
                </button>
                <button className="scan-button" onClick={startScanFromPreview}>
                  이 종목들 스캔 시작
                </button>
              </div>
            </div>
          </div>
        )}

        {/* 종목 상세 모달 */}
        {showDetail && (
          <div className="detail-modal">
            <div className="detail-content">
              <div className="detail-header">
                <div className="detail-title">
                  {selectedStock && (
                    <>
                      <span className={`market-badge ${selectedStock.market.toLowerCase()}`}>
                        {selectedStock.market}
                      </span>
                      <h2>{selectedStock.name}</h2>
                      <span className="detail-symbol">{selectedStock.symbol}</span>
                    </>
                  )}
                </div>
                <div className="detail-header-actions">
                    {/* 실시간 자동갱신 토글 */}
                    <div className="auto-refresh-control">
                      <button
                        className={`auto-refresh-btn ${autoRefresh ? 'active' : ''}`}
                        onClick={() => setAutoRefresh(!autoRefresh)}
                        title={autoRefresh ? '자동갱신 중지' : '실시간 자동갱신'}
                      >
                        <span className={`refresh-icon ${autoRefresh ? 'spinning' : ''}`}>&#x21bb;</span>
                        {autoRefresh ? 'ON' : 'OFF'}
                      </button>
                      {autoRefresh && (
                        <select
                          className="refresh-interval-select"
                          value={refreshInterval}
                          onChange={(e) => setRefreshInterval(Number(e.target.value))}
                        >
                          <option value={10}>10초</option>
                          <option value={30}>30초</option>
                          <option value={60}>1분</option>
                        </select>
                      )}
                      {lastRefreshTime && autoRefresh && (
                        <span className="last-refresh-time">
                          {lastRefreshTime.toLocaleTimeString('ko-KR')}
                        </span>
                      )}
                    </div>
                    <button className="close-button" onClick={closeDetail}>×</button>
                  </div>
              </div>

              {/* 초기 로딩 (데이터가 없을 때만 전체 스피너 표시) */}
              {isLoadingDetail && !stockDetail && (
                <div className="detail-loading">
                  <div className="spinner"></div>
                  <p>상세 정보를 불러오는 중...</p>
                </div>
              )}
              {stockDetail?.error ? (
                <div className="detail-error">
                  <p>{stockDetail.error}</p>
                </div>
              ) : stockDetail && (
                <div className="detail-body">
                  {/* 가격 정보 */}
                  <div className="price-section">
                    <div className={`current-price-large ${priceFlash ? `price-flash-${priceFlash}` : ''}`}>
                      {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                        ? `₩${stockDetail.current_price?.toLocaleString()}`
                        : `$${stockDetail.current_price?.toFixed(2)}`
                      }
                      {/* 미국 주식: 원화 환산 */}
                      {!['KOSPI', 'KOSDAQ'].includes(stockDetail.market) && stockDetail.current_price_krw && (
                        <span className="price-krw">
                          ≈ ₩{stockDetail.current_price_krw?.toLocaleString()}
                        </span>
                      )}
                    </div>
                    <div className={`price-change-large ${stockDetail.change >= 0 ? 'positive' : 'negative'}`}>
                      {stockDetail.change >= 0 ? '+' : ''}
                      {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                        ? `₩${stockDetail.change?.toLocaleString()}`
                        : `$${stockDetail.change?.toFixed(2)}`
                      }
                      {' '}({stockDetail.change_percent >= 0 ? '+' : ''}{stockDetail.change_percent?.toFixed(2)}%)
                    </div>
                    {/* 환율 정보 */}
                    {!['KOSPI', 'KOSDAQ'].includes(stockDetail.market) && stockDetail.exchange_rate && (
                      <div className="exchange-rate-info">
                        USD/KRW: ₩{stockDetail.exchange_rate?.toLocaleString()}
                      </div>
                    )}
                  </div>

                  {/* 기업 개요 */}
                  {stockDetail.financials?.available && (stockDetail.financials.description || stockDetail.financials.sector) && (
                    <div style={{
                      margin: '12px 0',
                      padding: '12px 14px',
                      background: '#1a1d24',
                      border: '1px solid #2a2e39',
                      borderRadius: '6px',
                      fontSize: '13px',
                      lineHeight: '1.6',
                    }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: stockDetail.financials.description ? '8px' : '0' }}>
                        <strong style={{ color: '#eee' }}>📋 기업 개요</strong>
                        {stockDetail.financials.sector && (
                          <span style={{
                            padding: '2px 8px', borderRadius: '10px',
                            background: '#2962ff33', color: '#5b8def',
                            fontSize: '11px',
                          }}>{stockDetail.financials.sector}</span>
                        )}
                        {stockDetail.financials.industry && (
                          <span style={{
                            padding: '2px 8px', borderRadius: '10px',
                            background: '#2a2e39', color: '#aaa',
                            fontSize: '11px',
                          }}>{stockDetail.financials.industry}</span>
                        )}
                        {stockDetail.financials.website && (
                          <a
                            href={stockDetail.financials.website}
                            target="_blank"
                            rel="noopener noreferrer"
                            style={{ marginLeft: 'auto', fontSize: '11px', color: '#5b8def' }}
                          >🔗 홈페이지</a>
                        )}
                      </div>
                      {stockDetail.financials.description ? (
                        <>
                          <p style={{ margin: 0, color: '#ccc', whiteSpace: 'pre-wrap' }}>
                            {overviewExpanded || stockDetail.financials.description.length <= 200
                              ? stockDetail.financials.description
                              : stockDetail.financials.description.slice(0, 200) + '…'}
                          </p>
                          {stockDetail.financials.description.length > 200 && (
                            <button
                              onClick={() => setOverviewExpanded(!overviewExpanded)}
                              style={{
                                marginTop: '6px', padding: '2px 8px', cursor: 'pointer',
                                background: 'transparent', color: '#5b8def',
                                border: '1px solid #2a4880', borderRadius: '4px',
                                fontSize: '11px',
                              }}
                            >{overviewExpanded ? '접기 ▲' : '더 보기 ▼'}</button>
                          )}
                        </>
                      ) : (
                        <p style={{ margin: 0, color: '#888', fontSize: '12px' }}>기업 설명 데이터가 없습니다.</p>
                      )}
                    </div>
                  )}

                  {/* 수급 동향 (한국 주식만) */}
                  {investorData?.available && (
                    <div style={{
                      margin: '12px 0',
                      padding: '12px 14px',
                      background: '#1a1d24',
                      border: '1px solid #2a2e39',
                      borderRadius: '6px',
                      fontSize: '13px',
                    }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '10px' }}>
                        <strong style={{ color: '#eee' }}>📊 수급 동향</strong>
                        {investorData.summary.foreign_streak !== 0 && (
                          <span style={{
                            padding: '2px 8px', borderRadius: '10px', fontSize: '11px',
                            background: investorData.summary.foreign_streak > 0 ? '#d9362233' : '#2962ff33',
                            color: investorData.summary.foreign_streak > 0 ? '#ff6b6b' : '#5b8def',
                          }}>
                            외국인 {Math.abs(investorData.summary.foreign_streak)}일 연속 {investorData.summary.foreign_streak > 0 ? '순매수 🔥' : '순매도'}
                          </span>
                        )}
                        <span style={{ marginLeft: 'auto', color: '#aaa', fontSize: '12px' }}>
                          외국인 보유율 <strong style={{ color: '#eee' }}>{investorData.summary.foreign_ratio_latest?.toFixed(2)}%</strong>
                        </span>
                      </div>

                      {/* 5일/20일 누적 순매수 */}
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', marginBottom: '10px' }}>
                        {[
                          { label: '외국인 5일 누적', val: investorData.summary.foreign_5d },
                          { label: '외국인 20일 누적', val: investorData.summary.foreign_20d },
                          { label: '기관 5일 누적', val: investorData.summary.institution_5d },
                          { label: '기관 20일 누적', val: investorData.summary.institution_20d },
                        ].map((it, idx) => (
                          <div key={idx} style={{
                            padding: '6px 10px',
                            background: '#0f1116',
                            borderRadius: '4px',
                            borderLeft: `3px solid ${it.val > 0 ? '#ff6b6b' : it.val < 0 ? '#5b8def' : '#444'}`,
                          }}>
                            <div style={{ color: '#888', fontSize: '11px' }}>{it.label}</div>
                            <div style={{
                              color: it.val > 0 ? '#ff6b6b' : it.val < 0 ? '#5b8def' : '#aaa',
                              fontSize: '13px', fontWeight: 600,
                            }}>
                              {it.val >= 0 ? '+' : ''}{(it.val / 10000).toFixed(1)}만주
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* 일별 막대 미니차트 (최근 20일) */}
                      <div style={{ display: 'flex', alignItems: 'flex-end', gap: '2px', height: '50px', marginTop: '8px' }}>
                        {(() => {
                          const days = [...investorData.daily].reverse()  // 오래된 순
                          const maxAbs = Math.max(...days.map(d => Math.abs(d.foreign_net || 0)), 1)
                          return days.map((d, i) => {
                            const v = d.foreign_net || 0
                            const heightPct = (Math.abs(v) / maxAbs) * 100
                            return (
                              <div key={i} style={{ flex: 1, height: '100%', display: 'flex', flexDirection: 'column', justifyContent: 'center' }} title={`${d.date} 외국인 ${v >= 0 ? '+' : ''}${(v/10000).toFixed(1)}만주`}>
                                <div style={{
                                  height: v >= 0 ? `${heightPct/2}%` : '0',
                                  background: '#ff6b6b',
                                  marginTop: 'auto',
                                }} />
                                <div style={{ height: '1px', background: '#444' }} />
                                <div style={{
                                  height: v < 0 ? `${heightPct/2}%` : '0',
                                  background: '#5b8def',
                                }} />
                              </div>
                            )
                          })
                        })()}
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', color: '#666', marginTop: '4px' }}>
                        <span>외국인 일별 순매수 (최근 20일)</span>
                        <span><span style={{ color: '#ff6b6b' }}>■</span> 매수 / <span style={{ color: '#5b8def' }}>■</span> 매도</span>
                      </div>
                    </div>
                  )}

                  {/* 주요 지표 */}
                  <div className="indicators-grid">
                    <div className="indicator-card">
                      <div className="indicator-label">RSI (14)</div>
                      <div className="indicator-value" style={{ color: getRsiColor(stockDetail.rsi) }}>
                        {stockDetail.rsi?.toFixed(1)}
                      </div>
                    </div>
                    <div className="indicator-card">
                      <div className="indicator-label">52주 최고</div>
                      <div className="indicator-value">
                        {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                          ? `₩${stockDetail.high_52w?.toLocaleString()}`
                          : `$${stockDetail.high_52w?.toFixed(2)}`
                        }
                      </div>
                    </div>
                    <div className="indicator-card">
                      <div className="indicator-label">52주 최저</div>
                      <div className="indicator-value">
                        {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                          ? `₩${stockDetail.low_52w?.toLocaleString()}`
                          : `$${stockDetail.low_52w?.toFixed(2)}`
                        }
                      </div>
                    </div>
                    <div className="indicator-card">
                      <div className="indicator-label">시가총액</div>
                      <div className="indicator-value">
                        {formatNumber(stockDetail.market_cap, ['KOSPI', 'KOSDAQ'].includes(stockDetail.market))}
                      </div>
                    </div>
                  </div>

                  {/* 이동평균 */}
                  <div className="ma-section">
                    <h4>이동평균</h4>
                    <div className="ma-grid">
                      <div className="ma-item">
                        <span className="ma-label">MA5</span>
                        <span className="ma-value">
                          {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                            ? `₩${stockDetail.moving_averages?.ma5?.toLocaleString()}`
                            : `$${stockDetail.moving_averages?.ma5?.toFixed(2)}`
                          }
                        </span>
                      </div>
                      <div className="ma-item">
                        <span className="ma-label">MA20</span>
                        <span className="ma-value">
                          {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                            ? `₩${stockDetail.moving_averages?.ma20?.toLocaleString()}`
                            : `$${stockDetail.moving_averages?.ma20?.toFixed(2)}`
                          }
                        </span>
                      </div>
                      {stockDetail.moving_averages?.ma60 && (
                        <div className="ma-item">
                          <span className="ma-label">MA60</span>
                          <span className="ma-value">
                            {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                              ? `₩${stockDetail.moving_averages?.ma60?.toLocaleString()}`
                              : `$${stockDetail.moving_averages?.ma60?.toFixed(2)}`
                            }
                          </span>
                        </div>
                      )}
                      {stockDetail.moving_averages?.ma120 && (
                        <div className="ma-item">
                          <span className="ma-label">MA120</span>
                          <span className="ma-value">
                            {['KOSPI', 'KOSDAQ'].includes(stockDetail.market)
                              ? `₩${stockDetail.moving_averages?.ma120?.toLocaleString()}`
                              : `$${stockDetail.moving_averages?.ma120?.toFixed(2)}`
                            }
                          </span>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* 차트 지표 토글 */}
                  <div className="chart-section">
                    {/* 기간/봉 타입 선택 */}
                    <div className="chart-controls">
                      <div className="control-group">
                        <span className="control-label">기간</span>
                        <div className="control-buttons">
                          {[
                            { value: '1mo', label: '1개월' },
                            { value: '3mo', label: '3개월' },
                            { value: '6mo', label: '6개월' },
                            { value: '1y', label: '1년' },
                            { value: '2y', label: '2년' },
                            { value: '5y', label: '5년' }
                          ].map(p => (
                            <button
                              key={p.value}
                              className={`control-btn ${chartPeriod === p.value ? 'active' : ''}`}
                              onClick={() => refreshChartData(p.value, chartInterval)}
                              disabled={isLoadingDetail}
                            >
                              {p.label}
                            </button>
                          ))}
                        </div>
                      </div>
                      <div className="control-group">
                        <span className="control-label">봉 타입</span>
                        <div className="control-buttons">
                          {[
                            { value: '1h', label: '1시간' },
                            { value: '4h', label: '4시간' },
                            { value: '1d', label: '일봉' },
                            { value: '1wk', label: '주봉' },
                            { value: '1mo', label: '월봉' }
                          ].map(i => (
                            <button
                              key={i.value}
                              className={`control-btn ${chartInterval === i.value ? 'active' : ''}`}
                              onClick={() => refreshChartData(chartPeriod, i.value)}
                              disabled={isLoadingDetail}
                            >
                              {i.label}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    <div className="chart-header">
                      <h4>기술적 분석 차트 {stockDetail.interval && `(${stockDetail.interval})`}</h4>
                      <div className="indicator-toggles">
                        <label className={`toggle-btn ${chartIndicators.ma5 ? 'active' : ''}`}>
                          <input
                            type="checkbox"
                            checked={chartIndicators.ma5}
                            onChange={(e) => setChartIndicators({...chartIndicators, ma5: e.target.checked})}
                          />
                          <span style={{color: '#ff6b6b'}}>MA5</span>
                        </label>
                        <label className={`toggle-btn ${chartIndicators.ma20 ? 'active' : ''}`}>
                          <input
                            type="checkbox"
                            checked={chartIndicators.ma20}
                            onChange={(e) => setChartIndicators({...chartIndicators, ma20: e.target.checked})}
                          />
                          <span style={{color: '#ffd93d'}}>MA20</span>
                        </label>
                        <label className={`toggle-btn ${chartIndicators.ma60 ? 'active' : ''}`}>
                          <input
                            type="checkbox"
                            checked={chartIndicators.ma60}
                            onChange={(e) => setChartIndicators({...chartIndicators, ma60: e.target.checked})}
                          />
                          <span style={{color: '#6bcb77'}}>MA60</span>
                        </label>
                        <label className={`toggle-btn ${chartIndicators.ma120 ? 'active' : ''}`}>
                          <input
                            type="checkbox"
                            checked={chartIndicators.ma120}
                            onChange={(e) => setChartIndicators({...chartIndicators, ma120: e.target.checked})}
                          />
                          <span style={{color: '#9d4edd'}}>MA120</span>
                        </label>
                        <label className={`toggle-btn ${chartIndicators.bollinger ? 'active' : ''}`}>
                          <input
                            type="checkbox"
                            checked={chartIndicators.bollinger}
                            onChange={(e) => setChartIndicators({...chartIndicators, bollinger: e.target.checked})}
                          />
                          <span style={{color: '#4ecdc4'}}>볼린저</span>
                        </label>
                        <label className={`toggle-btn ${chartIndicators.supportResistance ? 'active' : ''}`}>
                          <input
                            type="checkbox"
                            checked={chartIndicators.supportResistance}
                            onChange={(e) => setChartIndicators({...chartIndicators, supportResistance: e.target.checked})}
                          />
                          <span style={{color: '#f472b6'}}>지지/저항</span>
                        </label>
                      </div>
                    </div>

                    {/* 메인 가격 차트 (캔들스틱 + 추세선 그리기) */}
                    <div style={{ position: 'relative' }}>
                      <TradingChart
                        data={stockDetail.chart_data}
                        indicators={chartIndicators}
                        supportResistance={chartIndicators.supportResistance ? stockDetail.support_resistance : {}}
                        height={400}
                        period={chartPeriod}
                        interval={chartInterval}
                        onPeriodChange={(p) => refreshChartData(p, chartInterval)}
                        onIntervalChange={(i) => refreshChartData(chartPeriod, i)}
                        onIndicatorToggle={(key, value) => setChartIndicators(prev => ({...prev, [key]: value}))}
                        isLoading={isLoadingDetail}
                      />
                      {/* 데이터 새로고침 중 오버레이 */}
                      {isLoadingDetail && (
                        <div style={{
                          position: 'absolute',
                          top: 0,
                          left: 0,
                          right: 0,
                          bottom: 0,
                          background: 'rgba(26, 26, 46, 0.7)',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          zIndex: 100,
                          borderRadius: '8px'
                        }}>
                          <div className="spinner" style={{ width: '30px', height: '30px' }}></div>
                        </div>
                      )}
                    </div>

                    {/* 거래량 차트 */}
                    {chartIndicators.volume && (
                      <div className="chart-container sub-chart">
                        <div className="sub-chart-title">거래량</div>
                        <ResponsiveContainer width="100%" height={80}>
                          <ComposedChart data={stockDetail.chart_data}>
                            <XAxis dataKey="date" tick={false} axisLine={false} />
                            <YAxis tick={{ fill: '#a0a0a0', fontSize: 9 }} tickFormatter={(v) => `${(v / 1000000).toFixed(0)}M`} width={40} />
                            <Tooltip
                              contentStyle={{ background: 'rgba(26, 26, 46, 0.95)', border: '1px solid rgba(255,255,255,0.2)', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                              formatter={(value) => [`${(value / 1000000).toFixed(2)}M`, '거래량']}
                            />
                            <Bar dataKey="volume" fill="#667eea" fillOpacity={0.6} />
                          </ComposedChart>
                        </ResponsiveContainer>
                      </div>
                    )}

                    {/* RSI 차트 */}
                    {chartIndicators.rsi && (
                      <div className="chart-container sub-chart">
                        <div className="sub-chart-title">RSI (14)</div>
                        <ResponsiveContainer width="100%" height={100}>
                          <ComposedChart data={stockDetail.chart_data}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                            <XAxis dataKey="date" tick={false} axisLine={false} />
                            <YAxis domain={[0, 100]} ticks={[30, 50, 70]} tick={{ fill: '#a0a0a0', fontSize: 9 }} width={30} />
                            <Tooltip
                              contentStyle={{ background: 'rgba(26, 26, 46, 0.95)', border: '1px solid rgba(255,255,255,0.2)', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                              formatter={(value) => [value?.toFixed(2), 'RSI']}
                            />
                            <ReferenceLine y={70} stroke="#ef4444" strokeDasharray="3 3" />
                            <ReferenceLine y={30} stroke="#22c55e" strokeDasharray="3 3" />
                            <Area type="monotone" dataKey="rsi" stroke="#f59e0b" strokeWidth={1.5} fill="#f59e0b" fillOpacity={0.2} />
                          </ComposedChart>
                        </ResponsiveContainer>
                      </div>
                    )}

                    {/* MACD 차트 */}
                    {chartIndicators.macd && (
                      <div className="chart-container sub-chart">
                        <div className="sub-chart-title">MACD (12, 26, 9)</div>
                        <ResponsiveContainer width="100%" height={100}>
                          <ComposedChart data={stockDetail.chart_data}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                            <XAxis dataKey="date" tick={{ fill: '#a0a0a0', fontSize: 9 }} tickFormatter={(v) => v.slice(5)} interval={20} />
                            <YAxis tick={{ fill: '#a0a0a0', fontSize: 9 }} width={40} />
                            <Tooltip
                              contentStyle={{ background: 'rgba(26, 26, 46, 0.95)', border: '1px solid rgba(255,255,255,0.2)', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                              formatter={(value, name) => {
                                const labels = { macd: 'MACD', macd_signal: 'Signal', macd_histogram: 'Histogram' }
                                return [value?.toFixed(2), labels[name] || name]
                              }}
                            />
                            <ReferenceLine y={0} stroke="rgba(255,255,255,0.3)" />
                            <Bar dataKey="macd_histogram">
                              {stockDetail.chart_data.map((entry, index) => (
                                <Cell key={index} fill={entry.macd_histogram >= 0 ? '#22c55e' : '#ef4444'} />
                              ))}
                            </Bar>
                            <Line type="monotone" dataKey="macd" stroke="#3b82f6" strokeWidth={1.5} dot={false} />
                            <Line type="monotone" dataKey="macd_signal" stroke="#f59e0b" strokeWidth={1.5} dot={false} />
                          </ComposedChart>
                        </ResponsiveContainer>
                      </div>
                    )}

                    {/* 지표 토글 (하단) */}
                    <div className="indicator-toggles bottom-toggles">
                      <label className={`toggle-btn ${chartIndicators.volume ? 'active' : ''}`}>
                        <input
                          type="checkbox"
                          checked={chartIndicators.volume}
                          onChange={(e) => setChartIndicators({...chartIndicators, volume: e.target.checked})}
                        />
                        거래량
                      </label>
                      <label className={`toggle-btn ${chartIndicators.rsi ? 'active' : ''}`}>
                        <input
                          type="checkbox"
                          checked={chartIndicators.rsi}
                          onChange={(e) => setChartIndicators({...chartIndicators, rsi: e.target.checked})}
                        />
                        RSI
                      </label>
                      <label className={`toggle-btn ${chartIndicators.macd ? 'active' : ''}`}>
                        <input
                          type="checkbox"
                          checked={chartIndicators.macd}
                          onChange={(e) => setChartIndicators({...chartIndicators, macd: e.target.checked})}
                        />
                        MACD
                      </label>
                    </div>
                  </div>

                  {/* 재무제표 (5개년) */}
                  {stockDetail.financials?.available && (
                    <div className="financials-section">
                      <h4>재무 정보 (5개년)</h4>

                      {/* 기본 정보 */}
                      {stockDetail.financials.basic && (
                        <div className="financials-subsection">
                          <h5>투자 지표</h5>
                          <div className="financials-grid">
                            {stockDetail.financials.basic.trailingPE && (
                              <div className="financial-item">
                                <span className="financial-label">PER</span>
                                <span className="financial-value">{stockDetail.financials.basic.trailingPE}</span>
                              </div>
                            )}
                            {stockDetail.financials.basic.forwardPE && (
                              <div className="financial-item">
                                <span className="financial-label">Forward PER</span>
                                <span className="financial-value">{stockDetail.financials.basic.forwardPE}</span>
                              </div>
                            )}
                            {stockDetail.financials.basic.priceToBook && (
                              <div className="financial-item">
                                <span className="financial-label">PBR</span>
                                <span className="financial-value">{stockDetail.financials.basic.priceToBook}</span>
                              </div>
                            )}
                            {stockDetail.financials.basic.dividendYield && (
                              <div className="financial-item">
                                <span className="financial-label">배당수익률</span>
                                <span className="financial-value">{stockDetail.financials.basic.dividendYield}%</span>
                              </div>
                            )}
                            {stockDetail.financials.basic.marketCapFormatted && (
                              <div className="financial-item">
                                <span className="financial-label">시가총액</span>
                                <span className="financial-value">{stockDetail.financials.basic.marketCapFormatted}</span>
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* 5개년 손익계산서 */}
                      {stockDetail.financials.incomeStatementYearly?.length > 0 && (
                        <div className="financials-subsection">
                          <h5>손익계산서 (연간)</h5>
                          <div className="financials-table-wrapper">
                            <table className="financials-table">
                              <thead>
                                <tr>
                                  <th>항목</th>
                                  {stockDetail.financials.incomeStatementYearly.map(y => (
                                    <th key={y.year}>{y.year}</th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                <tr>
                                  <td>매출액</td>
                                  {stockDetail.financials.incomeStatementYearly.map(y => (
                                    <td key={y.year}>{y.totalRevenueFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>매출총이익</td>
                                  {stockDetail.financials.incomeStatementYearly.map(y => (
                                    <td key={y.year}>{y.grossProfitFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>영업이익</td>
                                  {stockDetail.financials.incomeStatementYearly.map(y => (
                                    <td key={y.year}>{y.operatingIncomeFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>순이익</td>
                                  {stockDetail.financials.incomeStatementYearly.map(y => (
                                    <td key={y.year}>{y.netIncomeFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>EBITDA</td>
                                  {stockDetail.financials.incomeStatementYearly.map(y => (
                                    <td key={y.year}>{y.ebitdaFormatted || '-'}</td>
                                  ))}
                                </tr>
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {/* 5개년 대차대조표 */}
                      {stockDetail.financials.balanceSheetYearly?.length > 0 && (
                        <div className="financials-subsection">
                          <h5>대차대조표 (연간)</h5>
                          <div className="financials-table-wrapper">
                            <table className="financials-table">
                              <thead>
                                <tr>
                                  <th>항목</th>
                                  {stockDetail.financials.balanceSheetYearly.map(y => (
                                    <th key={y.year}>{y.year}</th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                <tr>
                                  <td>총자산</td>
                                  {stockDetail.financials.balanceSheetYearly.map(y => (
                                    <td key={y.year}>{y.totalAssetsFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>총부채</td>
                                  {stockDetail.financials.balanceSheetYearly.map(y => (
                                    <td key={y.year}>{y.totalLiabilitiesFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>자기자본</td>
                                  {stockDetail.financials.balanceSheetYearly.map(y => (
                                    <td key={y.year}>{y.totalEquityFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>현금</td>
                                  {stockDetail.financials.balanceSheetYearly.map(y => (
                                    <td key={y.year}>{y.cashFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>총부채</td>
                                  {stockDetail.financials.balanceSheetYearly.map(y => (
                                    <td key={y.year}>{y.totalDebtFormatted || '-'}</td>
                                  ))}
                                </tr>
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {/* 5개년 현금흐름표 */}
                      {stockDetail.financials.cashFlowYearly?.length > 0 && (
                        <div className="financials-subsection">
                          <h5>현금흐름표 (연간)</h5>
                          <div className="financials-table-wrapper">
                            <table className="financials-table">
                              <thead>
                                <tr>
                                  <th>항목</th>
                                  {stockDetail.financials.cashFlowYearly.map(y => (
                                    <th key={y.year}>{y.year}</th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                <tr>
                                  <td>영업활동</td>
                                  {stockDetail.financials.cashFlowYearly.map(y => (
                                    <td key={y.year}>{y.operatingCashFlowFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>투자활동</td>
                                  {stockDetail.financials.cashFlowYearly.map(y => (
                                    <td key={y.year}>{y.investingCashFlowFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>재무활동</td>
                                  {stockDetail.financials.cashFlowYearly.map(y => (
                                    <td key={y.year}>{y.financingCashFlowFormatted || '-'}</td>
                                  ))}
                                </tr>
                                <tr>
                                  <td>잉여현금흐름</td>
                                  {stockDetail.financials.cashFlowYearly.map(y => (
                                    <td key={y.year}>{y.freeCashFlowFormatted || '-'}</td>
                                  ))}
                                </tr>
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {/* 수익성 지표 */}
                      {stockDetail.financials.profitability && (
                        <div className="financials-subsection">
                          <h5>수익성 지표 (현재)</h5>
                          <div className="financials-grid">
                            {stockDetail.financials.profitability.grossMargin && (
                              <div className="financial-item">
                                <span className="financial-label">매출총이익률</span>
                                <span className="financial-value">{stockDetail.financials.profitability.grossMargin}%</span>
                              </div>
                            )}
                            {stockDetail.financials.profitability.operatingMargin && (
                              <div className="financial-item">
                                <span className="financial-label">영업이익률</span>
                                <span className="financial-value">{stockDetail.financials.profitability.operatingMargin}%</span>
                              </div>
                            )}
                            {stockDetail.financials.profitability.profitMargin && (
                              <div className="financial-item">
                                <span className="financial-label">순이익률</span>
                                <span className="financial-value">{stockDetail.financials.profitability.profitMargin}%</span>
                              </div>
                            )}
                            {stockDetail.financials.profitability.returnOnAssets && (
                              <div className="financial-item">
                                <span className="financial-label">ROA</span>
                                <span className="financial-value">{stockDetail.financials.profitability.returnOnAssets}%</span>
                              </div>
                            )}
                            {stockDetail.financials.profitability.returnOnEquity && (
                              <div className="financial-item">
                                <span className="financial-label">ROE</span>
                                <span className="financial-value">{stockDetail.financials.profitability.returnOnEquity}%</span>
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* 기존 형식 지원 (미국 주식) */}
                      {!stockDetail.financials.basic && stockDetail.financials.per && (
                        <div className="financials-grid">
                          {stockDetail.financials.per && (
                            <div className="financial-item">
                              <span className="financial-label">PER</span>
                              <span className="financial-value">{stockDetail.financials.per.toFixed(2)}</span>
                            </div>
                          )}
                          {stockDetail.financials.pbr && (
                            <div className="financial-item">
                              <span className="financial-label">PBR</span>
                              <span className="financial-value">{stockDetail.financials.pbr.toFixed(2)}</span>
                            </div>
                          )}
                          {stockDetail.financials.eps && (
                            <div className="financial-item">
                              <span className="financial-label">EPS</span>
                              <span className="financial-value">${stockDetail.financials.eps.toFixed(2)}</span>
                            </div>
                          )}
                          {stockDetail.financials.roe && (
                            <div className="financial-item">
                              <span className="financial-label">ROE</span>
                              <span className="financial-value">{formatPercent(stockDetail.financials.roe)}</span>
                            </div>
                          )}
                        </div>
                      )}
                      {stockDetail.financials.sector && (
                        <div className="company-info">
                          <p><strong>섹터:</strong> {stockDetail.financials.sector}</p>
                          <p><strong>산업:</strong> {stockDetail.financials.industry}</p>
                        </div>
                      )}
                    </div>
                  )}

                  {stockDetail.financials && !stockDetail.financials.available && (
                    <div className="financials-unavailable">
                      <p>{stockDetail.financials.message}</p>
                    </div>
                  )}

                  {/* 백테스트 시뮬레이터 */}
                  <div className="backtest-section">
                    <div className="backtest-header" onClick={() => setShowBacktest(!showBacktest)}>
                      <h4>백테스트 시뮬레이터</h4>
                      <span className="backtest-toggle">{showBacktest ? '▲' : '▼'}</span>
                    </div>

                    {showBacktest && (
                      <div className="backtest-body">
                        {/* 전략 설정 */}
                        <div className="backtest-config">
                          <div className="config-row">
                            <label>전략</label>
                            <select
                              value={backtestParams.strategy}
                              onChange={(e) => setBacktestParams({...backtestParams, strategy: e.target.value})}
                            >
                              <option value="rsi">RSI 매매</option>
                              <option value="ma_cross">이동평균 교차 (MA5/MA20)</option>
                              <option value="rsi_ma">RSI + 이동평균 복합</option>
                            </select>
                          </div>

                          {(backtestParams.strategy === 'rsi' || backtestParams.strategy === 'rsi_ma') && (
                            <>
                              <div className="config-row">
                                <label>매수 RSI (이하)</label>
                                <input
                                  type="number"
                                  min="5"
                                  max="50"
                                  value={backtestParams.buy_rsi}
                                  onChange={(e) => setBacktestParams({...backtestParams, buy_rsi: Number(e.target.value)})}
                                />
                              </div>
                              <div className="config-row">
                                <label>매도 RSI (이상)</label>
                                <input
                                  type="number"
                                  min="50"
                                  max="95"
                                  value={backtestParams.sell_rsi}
                                  onChange={(e) => setBacktestParams({...backtestParams, sell_rsi: Number(e.target.value)})}
                                />
                              </div>
                            </>
                          )}

                          <div className="config-row">
                            <label>테스트 기간</label>
                            <select
                              value={backtestParams.period}
                              onChange={(e) => setBacktestParams({...backtestParams, period: e.target.value})}
                            >
                              <option value="1y">1년</option>
                              <option value="2y">2년</option>
                              <option value="3y">3년</option>
                              <option value="5y">5년</option>
                            </select>
                          </div>

                          <div className="config-row">
                            <label>초기 투자금</label>
                            <select
                              value={backtestParams.initial_capital}
                              onChange={(e) => setBacktestParams({...backtestParams, initial_capital: Number(e.target.value)})}
                            >
                              <option value={1000000}>100만원</option>
                              <option value={5000000}>500만원</option>
                              <option value={10000000}>1,000만원</option>
                              <option value={50000000}>5,000만원</option>
                              <option value={100000000}>1억원</option>
                            </select>
                          </div>

                          <button
                            className="backtest-run-btn"
                            onClick={runBacktest}
                            disabled={isBacktesting}
                          >
                            {isBacktesting ? '시뮬레이션 중...' : '백테스트 실행'}
                          </button>
                        </div>

                        {/* 백테스트 결과 */}
                        {isBacktesting && (
                          <div className="backtest-loading">
                            <div className="spinner"></div>
                            <p>백테스트 실행 중...</p>
                          </div>
                        )}

                        {backtestResult && !backtestResult.error && (
                          <div className="backtest-results">
                            <div className="backtest-summary">
                              <div className="backtest-period-info">
                                {backtestResult.data_start} ~ {backtestResult.data_end}
                              </div>

                              <div className="backtest-stats-grid">
                                <div className="backtest-stat">
                                  <span className="stat-label">초기 투자금</span>
                                  <span className="stat-value">
                                    {backtestResult.initial_capital?.toLocaleString()}원
                                    {backtestResult.exchange_rate && (
                                      <small style={{display:'block',fontSize:'0.65rem',color:'#888'}}>
                                        (≈${Math.round(backtestResult.initial_capital / backtestResult.exchange_rate).toLocaleString()})
                                      </small>
                                    )}
                                  </span>
                                </div>
                                <div className="backtest-stat">
                                  <span className="stat-label">최종 자산</span>
                                  <span className={`stat-value ${backtestResult.total_return >= 0 ? 'positive' : 'negative'}`}>
                                    {backtestResult.final_value?.toLocaleString()}원
                                  </span>
                                </div>
                                <div className="backtest-stat highlight">
                                  <span className="stat-label">전략 수익률</span>
                                  <span className={`stat-value big ${backtestResult.total_return_percent >= 0 ? 'positive' : 'negative'}`}>
                                    {backtestResult.total_return_percent >= 0 ? '+' : ''}{backtestResult.total_return_percent?.toFixed(2)}%
                                  </span>
                                </div>
                                <div className="backtest-stat">
                                  <span className="stat-label">Buy & Hold 수익률</span>
                                  <span className={`stat-value ${backtestResult.buy_hold_return_percent >= 0 ? 'positive' : 'negative'}`}>
                                    {backtestResult.buy_hold_return_percent >= 0 ? '+' : ''}{backtestResult.buy_hold_return_percent?.toFixed(2)}%
                                  </span>
                                </div>
                                <div className="backtest-stat">
                                  <span className="stat-label">총 거래 횟수</span>
                                  <span className="stat-value">{backtestResult.total_trades}회</span>
                                </div>
                                <div className="backtest-stat">
                                  <span className="stat-label">승률</span>
                                  <span className={`stat-value ${backtestResult.win_rate >= 50 ? 'positive' : 'negative'}`}>
                                    {backtestResult.win_rate?.toFixed(1)}%
                                  </span>
                                </div>
                                <div className="backtest-stat">
                                  <span className="stat-label">승/패</span>
                                  <span className="stat-value">
                                    <span className="positive">{backtestResult.winning_trades}승</span>
                                    {' / '}
                                    <span className="negative">{backtestResult.losing_trades}패</span>
                                  </span>
                                </div>
                                <div className="backtest-stat">
                                  <span className="stat-label">최대 낙폭 (MDD)</span>
                                  <span className="stat-value negative">
                                    -{backtestResult.max_drawdown?.toFixed(2)}%
                                  </span>
                                </div>
                              </div>

                              {backtestResult.still_holding && (
                                <div className="backtest-holding-notice">
                                  현재 {backtestResult.holding_shares}주 보유 중 (평가금액: {backtestResult.holding_value?.toLocaleString()}원
                                  {backtestResult.exchange_rate && ` / 환율: ₩${backtestResult.exchange_rate?.toLocaleString()}`})
                                </div>
                              )}
                            </div>

                            {/* 포트폴리오 가치 차트 */}
                            {backtestResult.chart_data && backtestResult.chart_data.length > 0 && (
                              <div className="backtest-chart">
                                <h5>포트폴리오 가치 변화</h5>
                                <ResponsiveContainer width="100%" height={200}>
                                  <AreaChart data={backtestResult.chart_data}>
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                                    <XAxis
                                      dataKey="date"
                                      tick={{ fill: '#a0a0a0', fontSize: 9 }}
                                      tickFormatter={(v) => v.slice(2, 7)}
                                      interval={Math.floor(backtestResult.chart_data.length / 6)}
                                    />
                                    <YAxis
                                      tick={{ fill: '#a0a0a0', fontSize: 9 }}
                                      tickFormatter={(v) => `${(v / 10000).toFixed(0)}만`}
                                      width={50}
                                    />
                                    <Tooltip
                                      contentStyle={{
                                        background: 'rgba(26, 26, 46, 0.95)',
                                        border: '1px solid rgba(255,255,255,0.2)',
                                        borderRadius: '8px',
                                        color: '#fff',
                                        fontSize: '11px'
                                      }}
                                      formatter={(value, name) => {
                                        if (name === 'value_krw' || name === 'value') {
                                          return [`${value?.toLocaleString()}원`, '포트폴리오']
                                        }
                                        return [value, name]
                                      }}
                                      labelFormatter={(label) => `날짜: ${label}`}
                                    />
                                    <Area
                                      type="monotone"
                                      dataKey={backtestResult.exchange_rate ? 'value_krw' : 'value'}
                                      stroke="#667eea"
                                      strokeWidth={2}
                                      fill="#667eea"
                                      fillOpacity={0.2}
                                    />
                                    <ReferenceLine
                                      y={backtestResult.initial_capital}
                                      stroke="#f59e0b"
                                      strokeDasharray="3 3"
                                      label={{ value: '초기자본', fill: '#f59e0b', fontSize: 10 }}
                                    />
                                  </AreaChart>
                                </ResponsiveContainer>
                              </div>
                            )}

                            {/* 거래 내역 */}
                            {backtestResult.trades && backtestResult.trades.length > 0 && (
                              <div className="backtest-trades">
                                <h5>거래 내역 ({backtestResult.trades.length}건)</h5>
                                <div className="trades-table-wrapper">
                                  <table className="trades-table">
                                    <thead>
                                      <tr>
                                        <th>유형</th>
                                        <th>날짜</th>
                                        <th>가격</th>
                                        <th>수량</th>
                                        <th>금액</th>
                                        <th>RSI</th>
                                        <th>손익</th>
                                      </tr>
                                    </thead>
                                    <tbody>
                                      {backtestResult.trades.map((trade, idx) => (
                                        <tr key={idx} className={trade.type === 'BUY' ? 'trade-buy' : 'trade-sell'}>
                                          <td>
                                            <span className={`trade-badge ${trade.type.toLowerCase()}`}>
                                              {trade.type === 'BUY' ? '매수' : '매도'}
                                            </span>
                                          </td>
                                          <td>{trade.date}</td>
                                          <td>
                                            {backtestResult.is_korean
                                              ? `₩${trade.price?.toLocaleString()}`
                                              : `$${trade.price?.toFixed(2)}`
                                            }
                                          </td>
                                          <td>{trade.shares}</td>
                                          <td>
                                            {trade.amount_krw
                                              ? `₩${trade.amount_krw?.toLocaleString()}`
                                              : `₩${trade.amount?.toLocaleString()}`
                                            }
                                          </td>
                                          <td>{trade.rsi?.toFixed(1)}</td>
                                          <td className={trade.profit > 0 ? 'positive' : trade.profit < 0 ? 'negative' : ''}>
                                            {trade.profit !== null
                                              ? `${trade.profit_percent >= 0 ? '+' : ''}${trade.profit_percent}%`
                                              : '-'
                                            }
                                          </td>
                                        </tr>
                                      ))}
                                    </tbody>
                                  </table>
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        {backtestResult?.error && (
                          <div className="backtest-error">
                            <p>{backtestResult.error}</p>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* 뉴스 섹션 */}
                  {stockDetail.news && stockDetail.news.length > 0 && (
                    <div className="news-section">
                      <h4>관련 뉴스</h4>
                      <div className="news-list">
                        {stockDetail.news.map((item, index) => (
                          <a
                            key={index}
                            href={item.link}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="news-item"
                          >
                            {item.thumbnail && (
                              <img src={item.thumbnail} alt="" className="news-thumbnail" />
                            )}
                            <div className="news-content">
                              <div className="news-title">{item.title}</div>
                              <div className="news-meta">
                                <span className="news-publisher">{item.publisher}</span>
                                {item.pubDate && (
                                  <span className="news-time">
                                    {new Date(item.pubDate).toLocaleDateString('ko-KR')}
                                  </span>
                                )}
                              </div>
                            </div>
                          </a>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {isLoading && (
          <div className="loading">
            <div className="progress-container">
              <div className="progress-bar">
                <div
                  className="progress-fill"
                  style={{ width: `${progress.percent}%` }}
                />
              </div>
              <div className="progress-text">
                {progress.current} / {progress.total} ({progress.percent}%)
              </div>
            </div>

            <div className="current-stock">
              <span className="scanning-label">스캔 중:</span>
              <span className={`market-badge ${currentStock.market.toLowerCase()}`}>
                {currentStock.market}
              </span>
              <span className="stock-symbol">{currentStock.symbol}</span>
            </div>

            <div className="found-count">
              발견된 과매도 종목: <strong>{foundCount}</strong>개
            </div>

            {stocks.length > 0 && (
              <div className="found-stocks-preview">
                <h4>실시간 발견 종목</h4>
                <div className="found-list">
                  {stocks.slice(0, 10).map((stock, idx) => (
                    <div key={`${stock.symbol}-${idx}`} className="found-item">
                      <span className={`market-badge small ${stock.market.toLowerCase()}`}>
                        {stock.market}
                      </span>
                      <span className="found-symbol">{stock.symbol}</span>
                      <span className="found-name">{stock.name}</span>
                      <span className="found-rsi" style={{ backgroundColor: getRsiColor(stock.rsi) }}>
                        RSI {stock.rsi.toFixed(1)}
                      </span>
                    </div>
                  ))}
                  {stocks.length > 10 && (
                    <div className="more-count">+{stocks.length - 10}개 더...</div>
                  )}
                </div>
              </div>
            )}

            <p className="loading-hint">스캔을 중지하려면 '스캔 중지' 버튼을 클릭하세요</p>
          </div>
        )}

        {error && (
          <div className="error">
            <p>오류: {error}</p>
          </div>
        )}

        {scanInfo && !isLoading && (
          <div className="scan-summary">
            <div className="summary-card oversold">
              <div className="summary-number">{stocks.filter(s => s.is_oversold).length}</div>
              <div className="summary-label">과매도 종목 (RSI ≤ {scanInfo.threshold})</div>
            </div>
            <div className="summary-card total">
              <div className="summary-number">{stocks.length}</div>
              <div className="summary-label">전체 스캔 종목</div>
            </div>
          </div>
        )}

        {stocks.length > 0 && !isLoading && (
          <div className="results">
            <div className="results-header">
              <h3>스캔 결과</h3>
              <div className="filter-toggle">
                <button
                  className={`toggle-btn ${!showOnlyOversold ? 'active' : ''}`}
                  onClick={() => setShowOnlyOversold(false)}
                >
                  전체 ({stocks.length})
                </button>
                <button
                  className={`toggle-btn ${showOnlyOversold ? 'active' : ''}`}
                  onClick={() => setShowOnlyOversold(true)}
                >
                  과매도만 ({stocks.filter(s => s.is_oversold).length})
                </button>
              </div>
            </div>
            <table>
              <thead>
                <tr>
                  <th className="sortable" onClick={() => handleSort('market')}>
                    시장 <SortIcon column="market" />
                  </th>
                  <th className="sortable" onClick={() => handleSort('symbol')}>
                    종목코드 <SortIcon column="symbol" />
                  </th>
                  <th className="sortable" onClick={() => handleSort('name')}>
                    종목명 <SortIcon column="name" />
                  </th>
                  <th className="sortable" onClick={() => handleSort('sector')}>
                    섹터 <SortIcon column="sector" />
                  </th>
                  <th className="sortable" onClick={() => handleSort('market_cap')}>
                    시총 <SortIcon column="market_cap" />
                  </th>
                  <th className="sortable" onClick={() => handleSort('price')}>
                    현재가 <SortIcon column="price" />
                  </th>
                  <th className="sortable" onClick={() => handleSort('change_percent')}>
                    등락률 <SortIcon column="change_percent" />
                  </th>
                  <th className="sortable" onClick={() => handleSort('rsi')}>
                    RSI ({getPeriodLabel(period)}) <SortIcon column="rsi" />
                  </th>
                </tr>
              </thead>
              <tbody>
                {getSortedStocks().map((stock, index) => (
                  <tr
                    key={`${stock.symbol}-${index}`}
                    className={`clickable-row ${stock.is_oversold ? 'oversold-row' : ''}`}
                    onClick={() => {
                      // 스캐너 봉 타입(day/week/month) → 팝업 interval(1d/1wk/1mo) 매핑
                      const intervalMap = { day: '1d', week: '1wk', month: '1mo' }
                      fetchStockDetail(stock, chartPeriod, intervalMap[period] || '1d')
                    }}
                  >
                    <td>
                      <span className={`market-badge ${stock.market.toLowerCase()}`}>
                        {getMarketLabel(stock.market)}
                      </span>
                    </td>
                    <td className="symbol">{stock.symbol}</td>
                    <td className="name">{stock.name}</td>
                    <td className="sector">{getSectorLabel(stock.sector)}</td>
                    <td className="market-cap-cell">
                      <span className="market-cap-value">{formatMarketCap(stock.market_cap, stock.market)}</span>
                      <span className="market-cap-label">{getMarketCapLabel(stock.market_cap_label)}</span>
                    </td>
                    <td className="price">
                      {['KOSPI', 'KOSDAQ'].includes(stock.market)
                        ? `₩${stock.price.toLocaleString()}`
                        : `$${stock.price.toFixed(2)}`
                      }
                    </td>
                    <td className={`change ${stock.change_percent >= 0 ? 'positive' : 'negative'}`}>
                      {stock.change_percent >= 0 ? '+' : ''}{stock.change_percent.toFixed(2)}%
                    </td>
                    <td>
                      <span
                        className="rsi-badge"
                        style={{ backgroundColor: getRsiColor(stock.rsi) }}
                      >
                        {stock.rsi.toFixed(1)}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {!isLoading && stocks.length === 0 && scanInfo && (
          <div className="no-results">
            <p>스캔된 종목이 없습니다</p>
          </div>
        )}
        </div>
      </main>

      <footer className="footer">
        <p>Stock Tracker - RSI 과매도 스캐너 v1.0</p>
        <p className="disclaimer">투자 권유가 아닙니다. 투자 결정은 본인 책임입니다.</p>
      </footer>
    </div>
  )
}

export default App
