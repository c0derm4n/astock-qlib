import test from 'node:test'
import assert from 'node:assert/strict'
import { modelAllocation, referenceAllocation } from '../src/holdingsOverview.js'

const stock = { symbol: 'SH510300', code: '510300', name: '沪深300ETF' }
const pe = {
  id: 'valuation', kind: 'valuation_bands', run_id: 'run-1', advice: { signal_date: '2026-11-09' },
  preview_assets: [stock], metrics: { final_account: 1000000 }, cash: 810000,
  holdings: [{ ...stock, value: 190000 }],
}
const preview = targets => ({ run_id: 'run-1', signal_date: '2026-11-09', targets })
const weight = (rows, symbol) => rows.find(row => row.symbol === symbol)?.weight

test('首次接入目标和模型实际持仓独立展示', () => {
  assert.equal(weight(referenceAllocation(pe, preview({ SH510300: .2 })), 'SH510300'), .2)
  assert.equal(weight(referenceAllocation(pe, preview({ SH510300: .2 })), 'cash'), .8)
  assert.equal(weight(modelAllocation(pe), 'SH510300'), .19)
  assert.equal(weight(modelAllocation(pe), 'cash'), .81)
})

test('合法空目标表示现金等待，缺少目标不能伪装成100%现金', () => {
  assert.equal(weight(referenceAllocation(pe, preview({})), 'cash'), 1)
  assert.throws(() => referenceAllocation(pe, { run_id: 'run-1' }), /未取得/)
})

test('过期运行及其他信号日期不能混入当前总览', () => {
  assert.throws(() => referenceAllocation(pe, { ...preview({}), run_id: 'old-run' }), /快照已更新/)
  assert.throws(() => referenceAllocation(pe, { ...preview({}), signal_date: '2026-11-02' }), /快照已更新/)
})

test('负比例、缺失值、未识别标的及超过100%的配置不展示', () => {
  for (const value of [-.1, NaN, Infinity, null, '0.2']) assert.throws(() => referenceAllocation(pe, preview({ SH510300: value })))
  assert.throws(() => referenceAllocation(pe, preview({ UNKNOWN: .1 })), /未识别/)
  assert.throws(() => referenceAllocation(pe, preview({ SH510300: 1.1 })), /超过100%/)
})

test('分红应收单列，不与可用现金混算', () => {
  const rows = modelAllocation({ ...pe, cash: 800000, dividend_receivable: 10000 })
  assert.equal(weight(rows, 'cash'), .8)
  assert.equal(weight(rows, 'receivable'), .01)
  assert.equal(rows.reduce((sum, row) => sum + row.weight, 0), 1)
})

test('账本未对平或现金缺失时不发布错误比例', () => {
  assert.throws(() => modelAllocation({ ...pe, cash: 900000 }), /未对平/)
  assert.throws(() => modelAllocation({ ...pe, cash: undefined }), /模型现金/)
  assert.throws(() => modelAllocation({ ...pe, metrics: { final_account: 0 } }), /必须大于0/)
})

test('红利实际ETF目标和指数等值历史仓位保留各自的标识', () => {
  const strategy = {
    ...pe, id: 'dividend_band_a', kind: 'dividend_band',
    preview_assets: [{ symbol: 'SH512890', name: '红利低波ETF' }, { symbol: 'SH511260', name: '十年国债ETF' }],
    cash: 50000, holdings: [{ symbol: 'H20269', asset: 'red', value: 850000 }, { symbol: 'SH511260', asset: 'bond', value: 100000 }],
  }
  const target = referenceAllocation(strategy, preview({ SH512890: .85, SH511260: .1 }))
  assert.equal(target[0].code, '512890')
  assert.ok(Math.abs(weight(target, 'cash') - .05) < 1e-12)
  const actual = modelAllocation(strategy)
  assert.equal(actual[0].code, '指数等值')
  assert.equal(actual[1].code, '复权等值')
})

test('通信策略的沪深300替代标的仅在有配置时显示', () => {
  const strategy = { ...pe, id: 'trend200_vol15', preview_assets: [{ symbol: 'SH515880', name: '通信ETF' }, { symbol: 'SH518880', name: '黄金ETF' }, stock] }
  assert.equal(weight(referenceAllocation(strategy, preview({})), 'SH510300'), undefined)
  const rows = referenceAllocation(strategy, preview({ SH510300: .6, SH518880: .35 }))
  assert.equal(weight(rows, 'SH510300'), .6)
  assert.ok(Math.abs(weight(rows, 'cash') - .05) < 1e-12)
})
