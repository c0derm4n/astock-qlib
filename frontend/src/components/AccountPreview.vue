<template>
  <details class="personal-preview" :open="expanded">
    <summary>用我的账户试算 <span>按可用现金和现有持仓计算建议配置</span></summary>
    <div class="preview-body">
      <p class="preview-basis">首次接入投资 · 使用 {{ strategy.advice?.signal_date }} 周度信号和 {{ strategy.data_end }} ETF收盘价。输入仅用于本次计算。</p>
      <form @submit.prevent="calculate">
        <label class="cash-input">可用现金（元）<input :id="`${strategy.id}-personal-cash`" v-model.number="cash" type="number" min="0" max="1000000000000" step="0.01" required></label>
        <div v-for="(holding, index) in holdings" :key="holding.key" class="position-input">
          <label>ETF<select v-model="holding.symbol" required><option v-for="asset in assets" :key="asset.symbol" :value="asset.symbol">{{ asset.code }} {{ asset.name }}</option></select></label>
          <label>现有份额<input v-model.number="holding.quantity" type="number" min="0" max="10000000000" step="1" required></label>
          <button type="button" class="remove-position" :aria-label="`移除第${index + 1}项持仓`" @click="holdings.splice(index, 1)">移除</button>
        </div>
        <div class="preview-actions"><button type="button" class="secondary" :disabled="holdings.length >= assets.length" @click="addHolding">＋ 添加现有持仓</button><button type="submit" class="primary" :disabled="calculating">{{ calculating ? '正在计算…' : '计算建议持仓' }}</button></div>
      </form>
      <p v-if="error" class="preview-error" role="alert">{{ error }}</p>
      <div v-if="result" class="preview-result" aria-live="polite">
        <div class="result-summary"><div><span>输入账户总资产</span><b>{{ money(result.account) }}<small>元</small></b></div><div><span>预计交易成本</span><b>{{ money(result.estimated_cost) }}<small>元</small></b></div><div><span>估算调整后总资产</span><b>{{ money(result.projected_account) }}<small>元</small></b></div><div><span>预计保留现金</span><b>{{ money(result.suggested_cash) }}<small>元</small></b></div></div>
        <h4>建议持仓</h4><p class="result-note">目标配置来自策略；建议持有份额已考虑100份整手、预计交易成本和可用资金。</p>
        <div class="result-scroll"><table><thead><tr><th>ETF / 代码</th><th>现有份额</th><th>策略目标 / 金额</th><th>建议持有份额</th><th>估算市值 / 占比</th></tr></thead><tbody><tr v-for="position in result.suggested_holdings" :key="position.symbol"><td>{{ position.name }}<small>{{ position.code }}</small></td><td>{{ quantity(position.current_quantity) }}</td><td>{{ pct(position.target_weight) }}<small>{{ money(position.target_amount) }}元</small></td><td><b>{{ quantity(position.suggested_quantity) }}</b></td><td>{{ money(position.suggested_amount) }}元<small>{{ pct(position.suggested_weight) }}</small></td></tr><tr class="cash-row"><td>现金</td><td>—</td><td>{{ pct(result.cash_target) }}<small>{{ money(result.account * result.cash_target) }}元</small></td><td>—</td><td>{{ money(result.suggested_cash) }}元<small>{{ pct(result.suggested_cash / result.projected_account) }}</small></td></tr></tbody></table></div>
        <h4>需要怎样调整</h4><div class="result-scroll"><table><thead><tr><th>ETF / 代码</th><th>动作</th><th>本次买卖份额</th><th>估算金额</th><th>预计成本</th><th>原因</th></tr></thead><tbody><tr v-for="row in result.rows" :key="row.symbol"><td>{{ row.name }}<small>{{ row.code }}</small></td><td><span class="action" :class="row.side">{{ sideName(row.side) }}</span></td><td>{{ quantity(row.quantity) }}</td><td>{{ money(row.estimated_amount) }}元</td><td>{{ money(row.cost) }}元</td><td class="reason">{{ row.reason }}</td></tr></tbody></table></div>
        <p v-for="assumption in result.assumptions" :key="assumption" class="result-note">{{ assumption }}</p>
        <p class="pricing-note">信号日 {{ result.signal_date }} · 报价日 {{ result.price_date }}<span v-for="quote in result.pricing" :key="quote.symbol"> · {{ quote.symbol.slice(2) }} {{ money(quote.price, 3) }}元</span>。估算以参考价格成交，实际交易时需重新核价。</p>
      </div>
    </div>
  </details>
</template>

<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import api from '../api'
import { requestError, sideName } from '../composables/useFormalSnapshot'

const props = defineProps({ strategy: { type: Object, required: true }, expanded: Boolean })
const assets = computed(() => props.strategy.preview_assets || [])
const cash = ref(1000000), holdings = ref([]), result = ref(null), error = ref(''), calculating = ref(false)
let controller, revision = 0, nextKey = 0
const money = (value, digits = 2) => Number(value).toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const quantity = value => Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 0 })
const pct = value => (Number(value) * 100).toFixed(2) + '%'
function addHolding() {
  const asset = assets.value.find(asset => !holdings.value.some(holding => holding.symbol === asset.symbol))
  if (asset) holdings.value.push({ key: nextKey++, symbol: asset.symbol, quantity: 0 })
}
function invalidate() {
  revision++; controller?.abort(); result.value = null; error.value = ''; calculating.value = false
}
watch([cash, holdings, () => props.strategy.run_id], invalidate, { deep: true, flush: 'sync' })
watch(() => props.strategy.id, () => { holdings.value = []; invalidate() })
onBeforeUnmount(invalidate)
async function calculate() {
  controller?.abort(); controller = new AbortController()
  const current = ++revision
  calculating.value = true; error.value = ''; result.value = null
  try {
    const response = await api.post(`/strategies/${props.strategy.id}/preview`, {
      run_id: props.strategy.run_id, cash: cash.value,
      holdings: holdings.value.map(({ symbol, quantity }) => ({ symbol, quantity })),
    }, { signal: controller.signal, silentErrors: true })
    if (current === revision) result.value = response
  } catch (err) {
    if (current === revision && err.code !== 'ERR_CANCELED') error.value = requestError(err, '账户试算失败，请核对输入或更新行情。')
  } finally { if (current === revision) calculating.value = false }
}
</script>

<style scoped>
.personal-preview { margin-top: 28px; border: 1px solid #dce5ee; border-radius: 7px; background: #fafcfe; color: #334b63; }
summary { padding: 17px 20px; font-size: 13px; font-weight: 600; cursor: pointer; } summary span { margin-left: 14px; color: #8190a0; font-size: 11px; font-weight: 400; }
.preview-body { padding: 0 20px 20px; }.preview-basis, .result-note, .pricing-note { font-size: 11px; color: #7a8998; line-height: 1.9; margin: 0 0 14px; }
label { display: flex; flex-direction: column; gap: 8px; font-size: 12px; }.cash-input { max-width: 260px; }input, select { min-width: 0; width: 100%; box-sizing: border-box; padding: 10px 12px; border: 1px solid #dce5ee; border-radius: 4px; background: white; color: #334b63; font: inherit; }input:focus, select:focus { outline: 2px solid #8eabc8; outline-offset: 1px; }
.position-input { display: grid; grid-template-columns: minmax(180px, 1.5fr) minmax(120px, 1fr) auto; gap: 15px; align-items: end; max-width: 680px; margin-top: 15px; }
button { border: 1px solid #d6e1eb; border-radius: 4px; padding: 10px 15px; font: inherit; font-size: 12px; cursor: pointer; }button:disabled { cursor: default; opacity: .55; }.preview-actions { display: flex; gap: 12px; margin-top: 20px; }.primary { color: white; background: #243b52; border-color: #243b52; }.secondary { background: white; color: #4b657e; }.remove-position { padding: 10px 6px; border: 0; background: none; color: #a36d65; }
.preview-error { font-size: 12px; color: #a45046; padding: 12px; background: #fff1ee; border-radius: 4px; }.preview-result { margin-top: 24px; padding-top: 20px; border-top: 1px solid #dce5ee; }.result-summary { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }.result-summary span { display: block; color: #7b8c9d; font-size: 11px; }.result-summary b { display: block; margin-top: 8px; font-size: 18px; font-weight: 500; font-variant-numeric: tabular-nums; }.result-summary small { font-size: 10px; margin-left: 5px; font-weight: 400; }
h4 { margin: 24px 0 10px; font-size: 14px; font-weight: 600; }.result-scroll { overflow-x: auto; }table { width: 100%; min-width: 620px; border-collapse: collapse; font-size: 11px; background: white; }th, td { padding: 12px 10px; text-align: right; border-bottom: 1px solid #e6edf3; white-space: nowrap; font-variant-numeric: tabular-nums; }th { color: #7b8c9d; font-weight: 500; background: #f3f7fa; }th:first-child, td:first-child, .reason { text-align: left; }td small { display: block; margin-top: 4px; color: #8190a0; }.reason { white-space: normal; min-width: 180px; line-height: 1.7; }.cash-row { background: #f5f8fb; }.action { padding: 4px 7px; border-radius: 3px; }.buy { color: #3b709c; background: #edf4fb; }.sell { color: #a45f59; background: #faefec; }.hold { color: #7b8894; background: #f1f4f6; }.result-note { margin-top: 12px; margin-bottom: 0; }.pricing-note { margin-top: 14px; margin-bottom: 0; }
@media(max-width: 720px) { .result-summary { grid-template-columns: repeat(2, 1fr); }summary span { display: block; margin: 7px 0 0 14px; }.preview-body { padding: 0 14px 16px; }.position-input { grid-template-columns: 1fr 1fr auto; gap: 8px; } }
</style>
