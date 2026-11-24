import { isDividendBandStrategy, isValuationStrategy, strategyNavLabel } from './strategyPresentation.js'

export const REFERENCE_CAPITAL = 1000000
const TOLERANCE = 1e-6

function validNumber(value, label) {
  if (!Number.isFinite(value) || value < 0) throw new Error(`${label}缺失或无效`)
  return value
}

function position(asset, weight, strategy, model = false) {
  let name = asset.name, code = asset.code || asset.symbol.replace(/^SH|^SZ/, '')
  let tone = { SH510300: 'pe', SH515880: 'telecom', SH518880: 'gold', SH512890: 'dividend', H20269: 'dividend', SH511260: 'bond' }[asset.symbol] || 'other'
  if (model && isDividendBandStrategy(strategy)) {
    name = asset.asset === 'red' || asset.symbol === 'H20269' ? '红利低波' : '十年国债'
    code = asset.asset === 'red' || asset.symbol === 'H20269' ? '指数等值' : '复权等值'
  }
  return { symbol: asset.symbol, name, code, tone, weight }
}

function complete(positions, cash, receivable = 0) {
  const total = positions.reduce((sum, item) => sum + item.weight, cash + receivable)
  if (Math.abs(total - 1) > TOLERANCE) throw new Error('持仓与现金比例未对平，暂不展示配置')
  if (receivable > 0) positions.push({ symbol: 'receivable', name: '分红应收', code: '尚不可用', tone: 'receivable', weight: receivable })
  positions.push({ symbol: 'cash', name: '现金', code: '', tone: 'cash', weight: Math.max(0, cash) })
  return positions
}

export function referenceAllocation(strategy, preview) {
  if (!preview?.targets || typeof preview.targets !== 'object' || Array.isArray(preview.targets)) throw new Error('未取得策略目标配置，请重新获取')
  if (preview.run_id !== strategy.run_id || preview.signal_date !== strategy.advice?.signal_date) throw new Error('策略快照已更新，请刷新页面后重新获取')
  const assets = strategy.preview_assets || []
  for (const [symbol, weight] of Object.entries(preview.targets)) {
    validNumber(weight, '目标比例')
    if (!assets.some(asset => asset.symbol === symbol)) throw new Error('目标配置包含未识别的标的')
  }
  const positions = assets.map(asset => position(asset, preview.targets[asset.symbol] ?? 0, strategy))
    .filter(item => strategy.id !== 'trend200_vol15' || item.symbol !== 'SH510300' || item.weight > 0)
  const invested = positions.reduce((sum, item) => sum + item.weight, 0)
  if (invested > 1 + TOLERANCE) throw new Error('目标配置超过100%，暂不展示配置')
  return complete(positions, 1 - invested)
}

export function modelAllocation(strategy) {
  const account = validNumber(strategy.metrics?.final_account, '模型总资产')
  if (!account) throw new Error('模型总资产必须大于0')
  const cash = validNumber(strategy.cash, '模型现金') / account
  const receivable = validNumber(strategy.dividend_receivable ?? 0, '分红应收') / account
  const holdings = strategy.holdings || []
  let assets = holdings
  if (!isDividendBandStrategy(strategy)) {
    assets = (strategy.preview_assets || []).map(asset => ({ ...asset, value: 0, ...holdings.find(holding => holding.symbol === asset.symbol) }))
    assets.push(...holdings.filter(holding => !assets.some(asset => asset.symbol === holding.symbol)))
  }
  const positions = assets.map(asset => position(asset, validNumber(asset.value, '持仓市值') / account, strategy, true))
    .filter(item => strategy.id !== 'trend200_vol15' || item.symbol !== 'SH510300' || item.weight > 0)
  return complete(positions, cash, receivable)
}

export function overviewIdentity(strategy) {
  return { title: strategyNavLabel(strategy), subtitle: isDividendBandStrategy(strategy) ? '红利低波＋国债' : isValuationStrategy(strategy) ? '沪深300PE（等权）' : '通信 / 黄金' }
}

export function allocationState(strategy, positions, mode) {
  if (strategy.runtime?.stale || strategy.runtime?.valuation_stale) return '待更新'
  if (strategy.advice?.blocked) return '建议阻断'
  if (!positions.some(item => !['cash', 'receivable'].includes(item.symbol) && item.weight > 0)) return '现金等待'
  if (isDividendBandStrategy(strategy)) return strategy.advice?.orders_count ? '配比调整' : '维持配比'
  if (isValuationStrategy(strategy)) return mode === 'entry' ? '分批建仓' : '继续持有'
  return '趋势配置'
}
