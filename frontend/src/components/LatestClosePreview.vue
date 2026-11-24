<template>
  <section class="latest-close" aria-labelledby="latest-close-title">
    <div class="latest-heading">
      <div>
        <div class="latest-eyebrow">LATEST CLOSE SIGNAL</div>
        <h2 id="latest-close-title">最新收盘信号预览</h2>
        <p>{{ preview?.notice || '按最新完整交易日指标计算，仅用于观察；不改变正式周度快照、历史回测或准入结论。' }}</p>
      </div>
      <span class="latest-badge">非正式周度信号</span>
    </div>
    <div v-if="loading" class="latest-state" role="status"><span class="latest-spinner"></span>正在计算最新收盘信号…</div>
    <div v-else-if="error" class="latest-state latest-error" role="alert">
      <span>{{ error }}</span><button type="button" @click="load">重新获取</button>
    </div>
    <template v-else-if="preview">
      <div class="latest-meta">
        <span>最新完整交易日 <b>{{ preview.latest_completed_session }}</b></span>
        <span>预览信号日 <b>{{ preview.preview_signal_date }}</b></span>
        <span>正式周度信号 <b>{{ preview.formal_signal_date }}</b></span>
        <span>行情截止 <b>{{ preview.data_end }}</b></span>
      </div>
      <div v-if="preview.needs_refresh" class="latest-warning" role="status">
        最新完整交易日已到 {{ preview.latest_completed_session }}，但行情快照仅到 {{ preview.data_end }}；请先点击“更新行情与建议”后再判断。
      </div>
      <div class="latest-cards">
        <article v-for="item in preview.strategies" :key="item.id" class="latest-card">
          <div class="latest-card-head"><h3>{{ displayName(item) }}</h3><span>{{ item.signal_date }}</span></div>
          <p v-if="item.error" class="latest-card-error">{{ item.error }}</p>
          <template v-else>
            <p class="latest-detail">{{ item.decision_detail || '最新收盘信号未产生新的调仓指令。' }}</p>
            <div class="latest-track" aria-hidden="true">
              <span v-for="position in allocation(item)" :key="position.symbol"
                    :class="`latest-${tone(position.symbol)}`" :style="{ width: `${position.weight * 100}%` }"></span>
            </div>
            <dl class="latest-list">
              <div v-for="position in allocation(item)" :key="position.symbol">
                <dt><i :class="`latest-${tone(position.symbol)}`"></i>{{ position.name }}<small v-if="position.code">{{ position.code }}</small></dt>
                <dd>{{ percent(position.weight) }}</dd>
              </div>
            </dl>
            <p class="latest-basis">
              信号日 {{ item.signal_date }} · {{ item.pricing_basis === 'index_equivalent' ? '指数等值口径' : `报价日 ${item.price_date}` }}
            </p>
          </template>
        </article>
      </div>
    </template>
  </section>
</template>

<script setup>
import { onBeforeUnmount, ref, watch } from 'vue'
import api from '../api'
import { requestError } from '../composables/useFormalSnapshot'
import { strategyDisplayName } from '../strategyPresentation'

const props = defineProps({ snapshot: { type: Object, required: true } })
const preview = ref(null), loading = ref(true), error = ref('')
let controller

const percent = value => (Number(value) * 100).toFixed(2) + '%'
const tone = symbol => ({ SH510300: 'pe', SH515880: 'telecom', SH518880: 'gold',
  SH512890: 'dividend', SH511260: 'bond', cash: 'cash' }[symbol] || 'other')

function displayName(item) {
  const strategy = props.snapshot.strategies.find(strategy => strategy.id === item.id)
  return strategy ? strategyDisplayName(strategy) : item.name
}

function allocation(item) {
  const strategy = props.snapshot.strategies.find(strategy => strategy.id === item.id)
  const assets = strategy?.preview_assets || []
  const targets = item.targets || {}
  const positions = assets.map(asset => ({ ...asset, weight: Number(targets[asset.symbol] ?? 0) }))
    .filter(position => position.weight > 1e-9)
  const invested = positions.reduce((sum, position) => sum + position.weight, 0)
  positions.push({ symbol: 'cash', name: '现金', code: '', weight: Math.max(0, 1 - invested) })
  return positions
}

async function load() {
  controller?.abort()
  controller = new AbortController()
  loading.value = true
  error.value = ''
  try {
    preview.value = await api.get('/strategies/latest-close', {
      params: { run_id: props.snapshot.run_id }, signal: controller.signal, silentErrors: true,
    })
  } catch (err) {
    if (err.code !== 'ERR_CANCELED') error.value = requestError(err, '最新收盘信号暂不可用，请稍后重试。')
  } finally {
    loading.value = false
  }
}

watch(() => props.snapshot?.run_id, load, { immediate: true })
onBeforeUnmount(() => controller?.abort())
</script>

<style scoped>
.latest-close { margin-bottom: 24px; padding: 22px 24px 20px; background: #fff; border: 1px solid var(--line); border-radius: 10px; color: #25364a; }
.latest-heading { display: flex; justify-content: space-between; align-items: flex-start; gap: 18px; }
.latest-eyebrow { color: #8a97a5; font-size: 9px; letter-spacing: 2.1px; }
.latest-heading h2 { margin: 8px 0 7px; font-size: 19px; font-weight: 600; }
.latest-heading p { margin: 0; max-width: 760px; color: #728195; font-size: 11px; line-height: 1.9; }
.latest-badge { flex-shrink: 0; padding: 5px 8px; border: 1px solid #e5d9c8; border-radius: 4px; background: #fbf7f0; color: #9a7341; font-size: 10px; white-space: nowrap; }
.latest-meta { display: flex; flex-wrap: wrap; gap: 8px 22px; margin-top: 16px; padding: 11px 0; border-block: 1px solid #edf1f4; color: #84909d; font-size: 10px; }
.latest-meta b { margin-left: 4px; color: #4d6177; font-weight: 500; }
.latest-warning { margin-top: 13px; padding: 10px 12px; border: 1px solid #efdcc5; border-radius: 5px; background: #fdf8f1; color: #926b37; font-size: 11px; line-height: 1.8; }
.latest-cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 15px; }
.latest-card { min-width: 0; padding: 14px 14px 12px; border: 1px solid #e5ebf0; border-radius: 6px; background: #fcfdfe; }
.latest-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
.latest-card-head h3 { margin: 0; font-size: 13px; font-weight: 600; line-height: 1.5; }
.latest-card-head span { flex-shrink: 0; color: #9aa5b0; font-size: 10px; }
.latest-detail { min-height: 38px; margin: 9px 0 10px; color: #728195; font-size: 11px; line-height: 1.8; overflow-wrap: anywhere; }
.latest-track { display: flex; height: 6px; overflow: hidden; border-radius: 3px; background: #f2f5f7; }
.latest-track span { display: block; flex-shrink: 0; }
.latest-pe { background: #167d8d; }.latest-telecom { background: #718fac; }.latest-gold { background: #ae761d; }.latest-dividend { background: #a84c54; }.latest-bond { background: #7893ac; }.latest-cash { background: #dfe6ed; }.latest-other { background: #8a81a3; }
.latest-list { margin: 8px 0 0; }.latest-list > div { display: flex; justify-content: space-between; gap: 8px; padding: 5px 0; color: #687988; font-size: 11px; }
.latest-list dt { display: flex; align-items: center; gap: 6px; min-width: 0; }.latest-list dt small { color: #9aa5b0; font-size: 10px; }
.latest-list i { width: 6px; height: 6px; border-radius: 2px; flex-shrink: 0; }
.latest-list dd { margin: 0; flex-shrink: 0; color: #3d566e; font-variant-numeric: tabular-nums; }
.latest-basis { margin: 9px 0 0; color: #9aa5b0; font-size: 10px; }
.latest-state { display: flex; align-items: center; gap: 10px; min-height: 80px; color: #728195; font-size: 12px; }
.latest-spinner { width: 13px; height: 13px; border: 2px solid #d4dfea; border-top-color: #3d6d9d; border-radius: 50%; animation: latest-rotate 1.2s linear infinite; }
.latest-error { color: #a45046; }.latest-error button { border: 1px solid #e5d7d2; border-radius: 4px; padding: 5px 9px; background: #fff; color: #8f5a50; font-size: 11px; cursor: pointer; }
.latest-card-error { margin: 9px 0 0; color: #a45046; font-size: 11px; line-height: 1.8; overflow-wrap: anywhere; }
@keyframes latest-rotate { to { transform: rotate(360deg); } }
@media(max-width: 850px) { .latest-close { padding: 19px; }.latest-cards { gap: 10px; }.latest-card { padding: 12px; } }
@media(max-width: 650px) { .latest-heading { flex-direction: column; gap: 9px; }.latest-cards { grid-template-columns: 1fr; } }
</style>
