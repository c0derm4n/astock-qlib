"""个人账户首次接入试算；使用实际ETF价格，不改变冻结回放账户。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import requests
from filelock import FileLock

from src.artifacts import write_json_atomic
from src.datasource.free_source import fetch_recent_bars
from src.runs import sha256
from src.valuation.signals import AccountSnapshot, SignalContext, StrategyState, evaluate_weekly

ROOT = Path(__file__).resolve().parents[1]
PE_ID = 'csi300_pe_equal'
DIVIDEND_ID = 'dividend_band_a'
ASSETS = {
    PE_ID: [('SH510300', '沪深300ETF')],
    DIVIDEND_ID: [('SH512890', '红利低波ETF'), ('SH511260', '十年国债ETF')],
    'trend200_vol15': [('SH515880', '通信ETF'), ('SH518880', '黄金ETF'), ('SH510300', '沪深300ETF')],
}


def decorate_strategy(payload):
    """运行时能力独立于历史模型账本；不修改磁盘上的旧快照。"""
    sid = payload['id']
    if sid in ASSETS:
        payload['preview_assets'] = [{'symbol': s, 'code': s[2:], 'name': n} for s, n in ASSETS[sid]]
    if sid in (PE_ID, DIVIDEND_ID):
        payload['capabilities'] = {**payload.get('capabilities', {}), 'account_preview': True,
            'executable_orders': False, 'preview_mode': 'fresh_entry', 'reason': ''}
    return payload


def _external_quote(symbol, date, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f'{symbol}-{date}.json'
    with FileLock(str(path) + '.lock', timeout=30):
        if path.exists():
            quote = json.loads(path.read_text(encoding='utf-8'))
            raw = path.with_suffix('.csv')
            if quote.get('symbol') != symbol or quote.get('date') != date or not raw.exists() \
                    or sha256(raw) != quote.get('source_sha256'):
                raise ValueError('账户试算ETF报价缓存校验失败，请重新获取行情')
            frame = pd.read_csv(raw)
        else:
            frame = fetch_recent_bars(symbol, date)
            frame = frame.copy()
            frame['date'] = pd.to_datetime(frame['date']).dt.strftime('%Y-%m-%d')
            if frame.empty or frame.iloc[-1]['date'] != date:
                raise ValueError(f'{symbol} 缺少{date}实际收盘价，不能用指数点位代替')
            raw = path.with_suffix('.csv')
            frame.to_csv(raw, index=False)
            quote = {'symbol': symbol, 'date': date, 'price': float(frame.iloc[-1]['close']),
                'source': '腾讯不复权日线', 'fetched_at': pd.Timestamp.now(tz='Asia/Shanghai').isoformat(),
                'source_sha256': sha256(raw)}
            write_json_atomic(path, quote)
        last = frame.iloc[-1]
        if str(last['date']) != date or str(last['symbol']) != symbol \
                or float(last['close']) != quote.get('price'):
            raise ValueError('ETF报价与原始日线不一致')
        if not np.isfinite(quote['price']) or quote['price'] <= 0 or float(last['volume']) <= 0:
            raise ValueError(f'{symbol} 缺少可用的实际成交价格')
        return quote


def reference_quotes(sid, date, root=ROOT):
    """使用正式行情截止日的原价；红利ETF报价另存，不加入历史模型交易池。"""
    result = {}
    try:
        with duckdb.connect(str(root / 'data/formal/market.duckdb'), read_only=True) as db:
            for symbol, _ in ASSETS[sid]:
                if symbol == 'SH512890':
                    continue
                row = db.execute('SELECT close, volume, source FROM bars_raw WHERE symbol=? AND date=?',
                                 [symbol, date]).fetchone()
                if not row or not np.isfinite(row[0]) or row[0] <= 0 or not row[1] or row[1] <= 0:
                    raise ValueError(f'{symbol} 缺少{date}有效收盘价，请先更新行情')
                result[symbol] = {'symbol': symbol, 'date': date, 'price': float(row[0]),
                                  'source': str(row[2]) or '正式不复权日线'}
        if sid == DIVIDEND_ID:
            result['SH512890'] = _external_quote('SH512890', date, root / 'data/formal/account_preview_quotes')
    except (duckdb.Error, OSError, requests.RequestException) as exc:
        raise ValueError('账户试算报价暂不可用，请更新行情或稍后重试') from exc
    return result


def _pe_decision(context, definition, quantities, prices, cash, nav, state=None, session_pos=None,
                 fresh_entry=True):
    symbol = definition['symbol']
    valuation = dict(context['valuation'])
    thresholds = {key: float(valuation[field]) for key, field in
                  [('L1', 'entry_upper'), ('L2', 'entry_mid'), ('L3', 'entry_low'), ('S', 'exit_level')]}
    cap = float(definition['policy']['max_equity_weight'])
    held = quantities.get(symbol, 0)
    weight = held * prices[symbol] / nav
    tolerance = min(.03, 100 * prices[symbol] / nav)
    steps = min(3, max(0, math.floor((weight + tolerance) / (cap / 3)))) if held else 0
    if state is None:
        state = StrategyState(phase='holding' if held else 'flat', buy_steps=steps)
    else:
        steps = state.buy_steps
    valuation['available_at'] = pd.Timestamp(valuation['available_at'])
    valuation['trade_date'] = pd.Timestamp(valuation['trade_date'])
    session_pos = session_pos or (lambda date: 0)
    data = SimpleNamespace(eligibility=lambda s, date: {'eligible': s in context['eligible'], 'reason': '正式信号资格'},
                           session_pos=session_pos)
    policy = definition['policy']
    decision = evaluate_weekly(SignalContext(strategy=definition['case_id'], session=pd.Timestamp(context['date']),
        data=data, snapshot=SimpleNamespace(thresholds=lambda: thresholds), calibration_failure=None,
        valuation=valuation, account=AccountSnapshot(nav, cash, 0., quantities, prices), state=state,
        primary_symbol=symbol, w_cap=cap, cooldown_sessions=policy['cooldown_sessions'], exit_q=policy['exit_quantile'],
        min_cash_share=policy['min_cash_share'], commission_rate=policy['commission'],
        min_commission=policy['minimum_commission'], slippage=policy['slippage']))
    desired = dict(quantities)
    target = weight
    for order in decision.orders:
        if order.side == 'buy':
            desired[symbol] = held + int(order.requested_qty)
            target = float(order.target_weight)
        else:
            desired[symbol] = 0 if order.requested_qty is None else max(0, held - int(order.requested_qty))
            target = desired[symbol] * prices[symbol] / nav
    summary = (f'首次接入按现有仓位折算为{steps}档，本次最多推进一档；'
               f'新买入后按{policy["cooldown_sessions"]}个交易日冷却规则跟踪。')
    detail = decision.detail
    if any(order.side == 'buy' for order in decision.orders):
        if fresh_entry:
            detail = f'等权PE {valuation["value"]:.4f}，当前估值带允许{decision.allowed_steps}档；首次接入补至{target:.0%}仓位'
        else:
            detail = f'等权PE {valuation["value"]:.4f}，当前估值带允许{decision.allowed_steps}档；最新收盘信号建议补至{target:.0%}仓位'
    return {symbol: target}, desired, detail, summary, decision


def calculate(context, definition, cash, holdings, quotes):
    sid = definition['id']
    names = dict(ASSETS[sid])
    prices = {s: float(quotes[s]['price']) for s in names}
    dates = {q['date'] for q in quotes.values()}
    if len(dates) != 1 or next(iter(dates)) < context['date'] \
            or any(quotes[s]['symbol'] != s for s in names):
        raise ValueError('ETF报价日期或代码不一致')
    if not np.isfinite(cash) or cash < 0 or any(not np.isfinite(p) or p <= 0 for p in prices.values()):
        raise ValueError('现金和ETF价格必须有效')
    if len({h['symbol'] for h in holdings}) != len(holdings):
        raise ValueError('持仓代码不能重复')
    quantities = {h['symbol']: h['quantity'] for h in holdings}
    if set(quantities) - set(names):
        raise ValueError('持仓包含当前策略不支持的ETF')
    if any(not np.isfinite(q) or q < 0 or int(q) != q for q in quantities.values()):
        raise ValueError('持有份额必须为非负整数')
    quantities = {s: int(quantities.get(s, 0)) for s in names}
    nav = float(cash) + sum(quantities[s] * prices[s] for s in names)
    if not np.isfinite(nav) or nav <= 0:
        raise ValueError('账户总资产必须大于0')
    policy = definition['policy']
    if sid == PE_ID:
        targets, desired, reason, summary, _ = _pe_decision(context, definition, quantities, prices, cash, nav)
        rate, minimum, slippage = policy['commission'], policy['minimum_commission'], policy['slippage']
    elif sid == DIVIDEND_ID:
        signal = context['dividend_signal']
        targets = {'SH512890': float(signal['red_target']), 'SH511260': float(signal['bond_target'])}
        if any(not np.isfinite(w) or w < 0 for w in targets.values()) or sum(targets.values()) > .950000001:
            raise ValueError('红利低波目标权重无效')
        desired = {}
        for s, target in targets.items():
            current = quantities[s] * prices[s] / nav
            keep = current > 0 and target > 0 and abs(current-target) < policy['rebalance_band']
            desired[s] = quantities[s] if keep else math.floor(nav*target/prices[s]/100)*100
        reason = '按隐含股息率七档目标与5个百分点漂移带计算'
        summary = '红利低波使用512890、国债使用511260；金额按实际ETF不复权收盘价和100份整手换算。'
        rate, minimum, slippage = policy['transaction_cost'], policy['minimum_fee'], 0.
    else:
        raise ValueError('该策略不支持首次接入试算')
    reserve = float(policy.get('min_cash_share', 1-policy.get('max_gross_weight', .95))) * nav
    post = dict(quantities)
    available = float(cash)
    fees = 0.
    trades = {}

    def cost(q, s):
        amount = q * prices[s]
        return max(float(minimum), amount*float(rate)) + amount*float(slippage) if q else 0.

    # 这是按卖出完成后资金计算的两步模拟，未成交卖单不能直接用于真实买入。
    for s in names:
        q = max(0, post[s]-desired.get(s, 0))
        if q:
            fee = cost(q, s)
            if available + q*prices[s] < fee:
                continue
            available += q*prices[s]-fee
            post[s] -= q
            fees += fee
            trades[s] = ('sell', q, fee)
    # 高单价ETF先安排整手，再用低单价ETF吸收费用与取整余量。
    for s in sorted(names, key=lambda s: prices[s], reverse=True):
        wanted = max(0, desired.get(s, 0)-post[s])
        budget = max(0., available-reserve)
        q = min(wanted, max(0, math.floor(budget/(prices[s]*(1+rate+slippage))/100)*100))
        while q and q*prices[s]+cost(q, s) > budget+1e-8:
            q -= 100
        if q:
            fee = cost(q, s)
            available -= q*prices[s]+fee
            post[s] += q
            fees += fee
            trades[s] = ('buy', q, fee)
    projected = available + sum(post[s]*prices[s] for s in names)
    if available < -1e-7 or not np.isclose(projected, nav-fees, rtol=1e-12, atol=1e-6):
        raise ValueError('试算现金与持仓未对平')
    positions, rows = [], []
    for s in names:
        common = {'symbol': s, 'code': s[2:], 'name': names[s], 'reference_price': prices[s],
                  'current_weight': quantities[s]*prices[s]/nav, 'target_weight': targets.get(s, 0.)}
        positions.append({**common, 'current_quantity': quantities[s], 'target_amount': nav*targets.get(s, 0.),
            'suggested_quantity': post[s], 'suggested_amount': post[s]*prices[s],
            'suggested_weight': post[s]*prices[s]/projected})
        side, q, fee = trades.get(s, ('hold', 0, 0.))
        detail = reason
        if not q:
            detail += '；当前无需调整或受漂移带、整手、现金限制'
            if not quantities[s] and 0 < nav*targets.get(s, 0) < 100*prices[s]:
                detail = f'目标金额{nav*targets[s]:.2f}元不足一手100份（{100*prices[s]:.2f}元），对应资金保留现金'
        rows.append({**common, 'side': side, 'quantity': q, 'estimated_amount': q*prices[s], 'cost': fee,
            'reason': detail})
    rows.sort(key=lambda row: {'sell': 0, 'hold': 1, 'buy': 2}[row['side']])
    return {'account': nav, 'cash': cash, 'signal_date': context['date'], 'price_date': next(iter(quotes.values()))['date'],
        'mode': 'fresh_entry', 'targets': targets, 'suggested_holdings': positions, 'rows': rows,
        'cash_target': 1-sum(targets.values()), 'suggested_cash': available,
        'projected_account': projected, 'estimated_cost': fees, 'pricing': list(quotes.values()), 'paper_only': True,
        'assumptions': [summary, '先按参考价估算卖出完成，再计算买入；买单以卖出完成及实际可用资金为前提。'],
        'basis': '首次接入配置建议；使用已发布周度信号及行情截止日实际ETF收盘价，费用与整手取整后展示估算持仓'}
