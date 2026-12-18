"""最新完整交易日信号预览。

只读取当前正式快照及其已审计数据，不写入运行目录、不改变历史回放或准入结论。
"""
from __future__ import annotations

import json
import math
import threading

import numpy as np
import pandas as pd

from src import account_preview as personal
from src.formal_dividend import ASSETS as DIVIDEND_ASSETS
from src.formal_dividend import allocation_advice, signal_detail, signal_frame
from src.formal_rules import registry
from src.formal_service import OUT, ROOT, completed_day, context_at, preview
from src.valuation.data import session_ts
from src.market import load_market
from src.valuation.signals import StrategyState

_market_lock = threading.Lock()
_market_cache: dict[tuple[str, int, int], object] = {}
_preview_lock = threading.Lock()
_preview_cache: dict[tuple[str, str, str], dict] = {}


def _market():
    path = ROOT / 'data/formal/market.duckdb'
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _market_lock:
        if key not in _market_cache:
            _market_cache.clear()
            _market_cache[key] = load_market(path)
        return _market_cache[key]


def _session_at_or_before(market, date):
    sessions = market.calendar[market.calendar <= pd.Timestamp(date)]
    if not len(sessions):
        raise ValueError('行情日历未覆盖预览日期')
    return pd.Timestamp(sessions[-1])


def _latest_available_valuation(run_dir, definition, signal_date, market):
    frame = pd.read_csv(run_dir / 'valuation_data/index_valuation.csv',
                        parse_dates=['trade_date', 'effective_available_at'])
    index_id = '000300' if definition['id'] == personal.PE_ID else '399006'
    frame = frame[(frame['index_id'].astype(str).str.zfill(6) == index_id)
                  & (frame['metric'] == definition['valuation_metric'])].copy()
    cutoff = session_ts(pd.Timestamp(signal_date))
    frame = frame[(frame['trade_date'] <= signal_date)
                  & (frame['effective_available_at'] <= cutoff)]
    if frame.empty:
        raise ValueError('估值数据未覆盖请求的信号日')
    row = frame.sort_values('trade_date').iloc[-1]
    trade_date = pd.Timestamp(row['trade_date']).normalize()
    lag = int(market.calendar.get_loc(signal_date)) - int(market.calendar.get_loc(trade_date))
    return {'value': float(row['value']), 'trade_date': trade_date,
            'available_at': pd.Timestamp(row['effective_available_at']), 'lag_sessions': lag}


def _last_buy_session(run_dir, strategy_id):
    path = run_dir / f'{strategy_id}_trades.csv'
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=['date', 'side'])
    frame = frame[frame['side'].astype(str).str.lower().eq('buy')]
    if frame.empty:
        return None
    return pd.Timestamp(frame['date'].max()).normalize()


def _last_phase(run_dir, strategy_id):
    path = run_dir / f'{strategy_id}_signals.csv'
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=['phase_after_intent'])
    return str(frame.iloc[-1]['phase_after_intent']) if not frame.empty else None


def _pe_preview(run_dir, payload, definition, signal_date, market):
    symbol = definition['symbol']
    price_date = pd.Timestamp(payload['data_end'])
    quotes = personal.reference_quotes(personal.PE_ID, str(price_date.date()), ROOT)
    prices = {symbol: float(quotes[symbol]['price'])}
    quantities = {symbol: int(next((h.get('quantity', 0) for h in payload.get('holdings', [])
                                    if h.get('symbol') == symbol), 0))}
    cash = float(payload['cash'])
    nav = cash + quantities[symbol] * prices[symbol]
    if not np.isfinite(nav) or nav <= 0:
        raise ValueError('模型账户净值无效')
    valuation = _latest_available_valuation(run_dir, definition, signal_date, market)
    valuation.update({field: float(payload['valuation'][field]) for field in
                      ['entry_upper', 'entry_mid', 'entry_low', 'exit_level']})
    eligibility = market.eligibility
    eligible_rows = eligibility[(eligibility['date'] == signal_date) & (eligibility['symbol'] == symbol)]
    eligible = bool(eligible_rows.iloc[0]['eligible']) if not eligible_rows.empty else False
    held = quantities[symbol]
    weight = held * prices[symbol] / nav
    cap = float(definition['policy']['max_equity_weight'])
    tolerance = min(.03, 100 * prices[symbol] / nav)
    derived_steps = min(3, max(0, math.floor((weight + tolerance) / (cap / 3)))) if held else 0
    steps = min(3, max(0, int(payload.get('valuation', {}).get('buy_steps', derived_steps)))) if held else 0
    phase = _last_phase(run_dir, personal.PE_ID) or ('holding' if held else 'flat')
    if phase not in ('flat', 'holding', 'exiting'):
        phase = 'holding' if held else 'flat'
    state = StrategyState(phase=phase, buy_steps=steps,
                          last_buy_session=_last_buy_session(run_dir, personal.PE_ID))
    context = {'date': str(signal_date.date()), 'valuation': valuation,
               'eligible': [symbol] if eligible else []}
    targets, _, detail, _, decision = personal._pe_decision(
        context, definition, quantities, prices, cash, nav, state=state,
        session_pos=market.calendar.get_loc)
    rows = []
    for order in decision.orders:
        quantity = order.requested_qty
        if quantity is None:
            quantity = held if order.side == 'sell' else 0
        quantity = int(quantity or 0)
        target = order.target_weight
        if target is None:
            target = max(0., (held + (quantity if order.side == 'buy' else -quantity))
                         * prices[symbol] / nav)
        rows.append({'symbol': symbol, 'code': symbol[2:],
                     'name': definition['name'].split('·')[-1].strip(),
                     'side': order.side, 'quantity': quantity,
                     'reference_price': prices[symbol],
                     'estimated_amount': quantity * prices[symbol],
                     'current_weight': weight, 'target_weight': float(target),
                     'reason': detail or order.reason})
    if not rows and held:
        rows.append({'symbol': symbol, 'code': symbol[2:],
                     'name': definition['name'].split('·')[-1].strip(),
                     'side': 'hold', 'quantity': 0, 'reference_price': prices[symbol],
                     'estimated_amount': 0., 'current_weight': weight,
                     'target_weight': weight, 'reason': detail or '保持现有仓位'})
    return {'targets': targets, 'rows': rows, 'decision_detail': detail,
            'valuation': {'value': valuation['value'],
                          'trade_date': str(valuation['trade_date'].date()),
                          'available_at': str(valuation['available_at']),
                          'lag_sessions': valuation['lag_sessions']},
            'price_date': str(price_date.date()), 'pricing_basis': 'actual_etf_close'}


def _trend_preview(run_dir, payload, definition, signal_date, market):
    session = _session_at_or_before(market, signal_date)
    context = context_at(market, session, pd.Series(dtype=float),
                         ['SH515880', 'SH518880', 'SH510300'])
    old_context_path = run_dir / 'trend200_vol15_context.json'
    if old_context_path.exists():
        old_context = json.loads(old_context_path.read_text(encoding='utf-8'))
        context['exiting'] = old_context.get('exiting', [])
    holdings = [{'symbol': h['symbol'], 'quantity': int(h.get('quantity', 0)),
                 'holding_days': 0} for h in payload.get('holdings', []) if h.get('quantity')]
    answer = preview(context, definition, float(payload['cash']), holdings)
    if answer['targets']:
        answer['decision_detail'] = '按200日趋势与15%波动预算配置：' + '、'.join(
            f'{symbol} {weight:.0%}' for symbol, weight in answer['targets'].items())
    else:
        answer['decision_detail'] = '200日趋势门槛未满足或资格不合格，最新收盘信号保留现金等待。'
    answer.update(signal_date=str(session.date()), price_date=str(session.date()),
                  pricing_basis='signal_session_close')
    return answer


def _dividend_preview(run_dir, payload, definition, signal_date):
    panel = pd.read_csv(run_dir / 'dividend_data/panel.csv', index_col=0, parse_dates=True)
    signals = signal_frame(panel, definition)
    available = signals[signals.index <= pd.Timestamp(signal_date)]
    if available.empty:
        raise ValueError('股息率数据未覆盖请求的信号日')
    session = pd.Timestamp(available.index[-1])
    signal = signals.loc[session]
    if not np.isfinite(float(signal['implied_yield'])):
        raise ValueError('最新信号日的隐含股息率不可用')
    detail = signal_detail(signal, session)
    values = {asset: 0. for asset in DIVIDEND_ASSETS}
    for holding in payload.get('holdings', []):
        asset = holding.get('asset')
        if asset not in values:
            asset = 'red' if holding.get('symbol') == 'H20269' else 'bond'
        values[asset] += float(holding.get('value', 0.))
    cash = float(payload['cash'])
    nav = sum(values.values()) + cash
    if not np.isfinite(nav) or nav <= 0:
        raise ValueError('模型账户净值无效')
    row = pd.Series({'red_value': values['red'], 'bond_value': values['bond'],
                     'cash': cash, 'nav': nav})
    advice = allocation_advice(row, signal, definition)
    mapping = {'red': ('SH512890', '红利低波ETF'), 'bond': ('SH511260', '十年国债ETF')}
    rows = []
    for item in advice:
        symbol, name = mapping[item['asset']]
        rows.append({**item, 'symbol': symbol, 'code': symbol[2:], 'name': name})
    targets = {'SH512890': float(signal['red_target']),
               'SH511260': float(signal['bond_target'])}
    return {'targets': targets, 'rows': rows,
            'decision_detail': f"隐含股息率{float(signal['implied_yield']):.2%}；"
                               f"红利{float(signal['red_target']):.0%}、"
                               f"国债{float(signal['bond_target']):.0%}、"
                               f"现金{float(signal['cash_target']):.0%}",
            'dividend_signal': detail, 'price_date': str(session.date()),
            'pricing_basis': 'index_equivalent'}


def build(snapshot, at=None):
    """基于当前正式快照生成三项最新收盘信号预览。"""
    run_id = snapshot['run_id']
    data_end = pd.Timestamp(snapshot['data_end'])
    latest_completed = completed_day(at)
    signal_date = min(data_end, latest_completed)
    run_dir = OUT / 'runs' / run_id
    definitions = {d['id']: d for d in registry()['strategies']}
    market = _market()
    latest_completed = _session_at_or_before(market, latest_completed)
    signal_date = _session_at_or_before(market, signal_date)
    key = (run_id, str(data_end.date()), str(signal_date.date()),
           str(latest_completed.date()))
    with _preview_lock:
        if key in _preview_cache:
            return _preview_cache[key]
    result = {'run_id': run_id, 'data_end': str(data_end.date()),
              'latest_completed_session': str(latest_completed.date()),
              'preview_signal_date': str(signal_date.date()),
              'formal_signal_date': snapshot['strategies'][0]['advice']['signal_date'],
              'needs_refresh': bool(latest_completed > data_end),
              'non_formal': True,
              'label': '最新收盘信号预览（非正式周度信号）',
              'notice': '按最新完整交易日指标计算，仅用于观察；不改变正式快照、历史回测或准入结论。',
              'strategies': []}
    if result['needs_refresh']:
        result['notice'] = (f"行情快照仅到{result['data_end']}，最新完整交易日"
                            f"{result['latest_completed_session']}尚未刷新；当前预览基于快照截止日。")

    for payload in snapshot['strategies']:
        definition = definitions[payload['id']]
        item = {'id': payload['id'], 'name': payload['name'],
                'risk_label': payload.get('risk_label'), 'kind': payload.get('kind'),
                'targets': {}, 'rows': [], 'error': None}
        try:
            if payload.get('kind') == 'valuation_bands':
                item.update(_pe_preview(run_dir, payload, definition, signal_date, market))
            elif payload.get('kind') == 'dividend_band':
                item.update(_dividend_preview(run_dir, payload, definition, signal_date))
            else:
                item.update(_trend_preview(run_dir, payload, definition, signal_date, market))
        except Exception as exc:
            item['error'] = f'{type(exc).__name__}: {exc}'
        item.setdefault('signal_date', str(signal_date.date()))
        item.setdefault('price_date', str(signal_date.date()))
        result['strategies'].append(item)
    with _preview_lock:
        _preview_cache.clear()
        _preview_cache[key] = result
    return result
