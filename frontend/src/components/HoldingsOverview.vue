<template>
  <section class="holdings-overview" aria-labelledby="holdings-overview-title">
    <div class="overview-heading">
      <h2 id="holdings-overview-title">当前建议持仓</h2>
      <div class="basis-switch" role="group" aria-label="总览展示口径">
        <button type="button" :aria-pressed="mode === 'entry'" @click="mode = 'entry'">新资金参考</button>
        <button type="button" :aria-pressed="mode === 'model'" @click="mode = 'model'">模型当前仓位</button>
      </div>
    </div>
    <p class="overview-subtitle">{{ mode === 'entry' ? '以100万元现金、无现有持仓为例，展示三种策略各自的目标配比。' : `${snapshot.data_end}收盘的历史模型实际仓位；稳健策略为指数及复权等值。` }}</p>
    <div class="allocation-cards">
      <article v-for="card in cards" :key="card.strategy.id" class="allocation-card" :style="{ '--strategy-color': card.strategy.color }" :aria-label="card.title">
        <div class="card-identity"><h3>{{ card.title }}</h3><span v-if="card.positions" class="strategy-state">{{ card.state }}</span></div>
        <p class="strategy-subtitle">{{ card.subtitle }}</p>
        <div v-if="card.loading" class="allocation-pending" role="status">正在读取建议配置…</div>
        <div v-else-if="card.error" class="allocation-error" role="alert"><p>{{ card.error }}</p><button v-if="mode === 'entry'" type="button" @click="loadPreviews">重新获取配置</button></div>
        <template v-else>
          <div class="allocation-track" role="img" :aria-label="card.positions.map(item => `${item.name}${pct(item.weight)}%`).join('，')"><span v-for="item in card.positions" :key="item.symbol" :class="`asset-${item.tone}`" :style="{ width: `${item.weight * 100}%` }"></span></div>
          <dl class="allocation-list"><div v-for="item in card.positions" :key="item.symbol"><dt><i class="swatch" :class="`asset-${item.tone}`" aria-hidden="true"></i><span>{{ item.name }}<small v-if="item.code">{{ item.code }}</small></span></dt><dd>{{ pct(item.weight) }}<small>%</small></dd></div></dl>
          <p class="signal-reason">{{ card.reason }}</p>
        </template>
        <div class="card-links"><a :href="`#${card.strategy.id}`" @click.prevent="$emit('details', card.strategy.id)">策略详情 <span aria-hidden="true">↓</span></a><button type="button" :disabled="card.strategy.capabilities?.account_preview === false" :aria-label="`${card.title}账户试算`" @click="openPreview(card.strategy.id)">账户试算 <span aria-hidden="true">↗</span></button></div>
      </article>
    </div>
    <div class="overview-foot"><span>信号 {{ signalDates }} <span class="meta-divider">·</span> 下次评估 {{ nextDates }}</span><span>三项独立配置，不代表三种策略之间的资金分配。</span></div>
    <details class="overview-disclosure"><summary>配比口径与执行时间</summary><p>新资金参考展示策略目标比例，实际持有比例会受100份整手、费用与现有持仓影响；具体数量请使用账户试算。模型当前仓位来自{{ snapshot.data_end }}收盘的历史回放账户，稳健策略使用指数及复权等值。平衡、积极按下一交易日开盘，稳健按下一交易日收盘模拟执行。{{ executionNote }}</p></details>
  </section>
</template>

<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import api from '../api'
import { requestError } from '../composables/useFormalSnapshot'
import { allocationState, modelAllocation, overviewIdentity, referenceAllocation, REFERENCE_CAPITAL } from '../holdingsOverview'

const props = defineProps({ snapshot: { type: Object, required: true } })
defineEmits(['details'])
const mode = ref('entry'), previews = ref({})
let controller, revision = 0
const pct = value => (value * 100).toFixed(2)
const dates = getter => [...new Set(props.snapshot.strategies.map(getter).filter(Boolean))].join(' / ') || '—'
const signalDates = computed(() => dates(strategy => strategy.advice?.signal_date))
const nextDates = computed(() => dates(strategy => strategy.runtime?.next_signal_date))
const executionNote = computed(() => props.snapshot.strategies.every(strategy => strategy.runtime?.advice_status === 'elapsed') ? '本周计划执行窗口已过，请结合下次周度信号评估。' : '各策略的执行时效请查看下方最新调仓建议。')
const cards = computed(() => props.snapshot.strategies.map(strategy => {
  const card = { strategy, ...overviewIdentity(strategy) }
  const preview = previews.value[strategy.id]
  if (mode.value === 'entry' && (!preview || preview.loading)) return { ...card, loading: true }
  if (mode.value === 'entry' && preview.error) return { ...card, error: preview.error }
  try {
    const positions = mode.value === 'entry' ? referenceAllocation(strategy, preview.data) : modelAllocation(strategy)
    const invested = positions.some(item => !['cash', 'receivable'].includes(item.symbol) && item.weight > 0)
    let reason = mode.value === 'entry'
      ? preview.data.rows?.find(row => row.side === 'buy')?.reason || (invested ? '按最新周度信号配置，具体份额请使用账户试算。' : '本周未产生买入指令，保留现金等待。')
      : strategy.advice?.decision_detail || (invested ? '历史模型当前持仓，市值随行情变化。' : '历史模型当前空仓，全部持有现金。')
    return { ...card, positions, reason, state: allocationState(strategy, positions, mode.value) }
  } catch (error) { return { ...card, error: error.message } }
}))

function openPreview(id) {
  const target = document.getElementById(id)?.querySelector('.personal-preview, .account-details')
  if (!target) return
  target.open = true
  const headerHeight = document.querySelector('.desk-header')?.offsetHeight || 0
  window.scrollTo({ top: window.scrollY + target.getBoundingClientRect().top - headerHeight - 16,
    behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
  target.querySelector('summary')?.focus({ preventScroll: true })
}

async function loadPreviews() {
  const current = ++revision, runId = props.snapshot.run_id
  controller?.abort()
  controller = new AbortController()
  const signal = controller.signal
  previews.value = Object.fromEntries(props.snapshot.strategies.map(strategy => [strategy.id, { loading: true }]))
  await Promise.allSettled(props.snapshot.strategies.map(async strategy => {
    try {
      if (strategy.advice?.blocked) throw new Error(strategy.advice.blocked_reason || '当前策略建议已阻断，请更新行情后重试。')
      const data = await api.post(`/strategies/${strategy.id}/preview`, { run_id: runId, cash: REFERENCE_CAPITAL, holdings: [] }, { signal, silentErrors: true })
      if (current === revision) previews.value[strategy.id] = { data }
    } catch (error) {
      if (current === revision && error.code !== 'ERR_CANCELED') previews.value[strategy.id] = { error: requestError(error, error.message || '参考配置暂不可用，请稍后重试。') }
    }
  }))
}
watch(() => props.snapshot.run_id, loadPreviews, { immediate: true })
onBeforeUnmount(() => { revision++; controller?.abort() })
</script>

<style scoped>
.holdings-overview { padding:23px 24px 16px; background:#fff; border:1px solid var(--line); border-radius:10px; margin-bottom:24px; color:#25364a; }
.overview-heading { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; }h2 { margin:0; font-size:20px; font-weight:600; }
.basis-switch { padding:3px; display:flex; background:#f7f9fb; border:1px solid var(--line); border-radius:6px; }.basis-switch button { padding:7px 11px; border:0; border-radius:4px; color:#728195; background:transparent; font-size:11px; white-space:nowrap; cursor:pointer; }.basis-switch button[aria-pressed="true"] { background:#253a53; color:#fff; }
.overview-subtitle { color:#728195; font-size:11px; margin:9px 0 0; line-height:1.8; }
.allocation-cards { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; margin-top:18px; }.allocation-card { padding:18px 17px 0; border:1px solid var(--line); border-radius:7px; display:flex; flex-direction:column; min-width:0; background:#fff; }
.card-identity { display:flex; flex-wrap:wrap; gap:6px 10px; justify-content:space-between; align-items:center; }h3 { margin:0; font-size:15px; font-weight:600; }.strategy-state { font-size:11px; color:var(--strategy-color); background:color-mix(in srgb,var(--strategy-color) 7%,white); border-radius:4px; padding:3px 7px; white-space:nowrap; }.strategy-subtitle { color:#728195; font-size:11px; margin:4px 0 0; }
.allocation-track { height:7px; display:flex; overflow:hidden; border-radius:3px; margin:16px 0 8px; background:#f7f9fb; }.allocation-track>span { flex-shrink:0; }
.asset-pe { background:#167d8d; }.asset-telecom { background:#718fac; }.asset-gold { background:#ae761d; }.asset-dividend { background:#a84c54; }.asset-bond { background:#7893ac; }.asset-cash { background:#dfe6ed; }.asset-receivable { background:#c8b990; }.asset-other { background:#8a81a3; }
.allocation-list { min-height:105px; margin:0; }.allocation-list>div { display:flex; align-items:center; justify-content:space-between; gap:5px; padding:7px 0; }dt { display:flex; align-items:center; gap:8px; font-size:12px; min-width:0; }dt small { display:inline-block; margin-left:6px; color:#728195; font-size:11px; }.swatch { display:block; width:6px; height:6px; border-radius:2px; flex-shrink:0; }dd { margin:0; white-space:nowrap; font-size:17px; font-weight:500; font-variant-numeric:tabular-nums; }dd small { color:#728195; font-size:11px; margin-left:2px; font-weight:400; }
.signal-reason { margin:6px 0 12px; min-height:36px; font-size:11px; line-height:1.8; color:#728195; overflow-wrap:anywhere; }.card-links { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:8px 0; margin-top:auto; border-top:1px solid var(--line); font-size:11px; }.card-links a { color:#728195; padding:4px 0; text-decoration:none; }.card-links button { padding:4px 0; border:0; color:var(--strategy-color); background:transparent; font-size:11px; cursor:pointer; }.card-links button:disabled { opacity:.5; cursor:default; }.card-links span { margin-left:4px; }
.overview-foot { display:flex; justify-content:space-between; flex-wrap:wrap; gap:7px 15px; margin-top:14px; color:#728195; font-size:11px; }.meta-divider { padding:0 5px; }.overview-disclosure { color:#728195; font-size:11px; margin-top:9px; }.overview-disclosure summary { width:fit-content; padding:2px 0; cursor:pointer; }.overview-disclosure p { margin:7px 0 0; max-width:850px; line-height:1.9; }
.allocation-pending,.allocation-error { min-height:200px; padding:28px 0 16px; font-size:12px; color:#728195; line-height:1.8; }.allocation-error { color:#a45046; }.allocation-error p { margin:0 0 10px; overflow-wrap:anywhere; }.allocation-error button { border:1px solid var(--line); border-radius:4px; padding:6px 10px; background:white; color:#536579; cursor:pointer; font-size:11px; }
@media(max-width:850px) { .holdings-overview { padding:20px 19px 15px; }.allocation-cards { gap:12px; }.allocation-card { padding:15px 12px 0; }.card-identity { align-items:flex-start; } }
@media(max-width:650px) { .holdings-overview { padding:18px 15px 15px; }.overview-heading { align-items:flex-start; }.basis-switch button { padding:8px 10px; }.allocation-cards { grid-template-columns:1fr; gap:12px; margin-top:15px; }.allocation-card { padding:16px 17px 0; }.allocation-list { min-height:0; }.signal-reason { min-height:0; margin:7px 0 13px; }.overview-foot { gap:5px; }.allocation-pending,.allocation-error { min-height:120px; } }
@media(pointer:coarse) { .basis-switch button,.card-links button,.card-links a,.allocation-error button { min-height:44px; } }
</style>
