"""首次接入：真实ETF、分批规则、整手、费用、自融资及失效拦截。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend import strategy_service
from src import account_preview as preview
from src.formal_rules import registry


class AccountPreviewTests(unittest.TestCase):
    def setUp(self):
        self.definitions = {d['id']: d for d in registry()['strategies']}
        self.pe = self.definitions[preview.PE_ID]
        self.dividend = self.definitions[preview.DIVIDEND_ID]
        self.context = {'date': '2026-11-09', 'eligible': ['SH510300'], 'valuation': {
            'value': 20., 'trade_date': '2026-11-06', 'available_at': '2026-11-09 19:00', 'lag_sessions': 1,
            'entry_upper': 22., 'entry_mid': 18., 'entry_low': 14., 'exit_level': 26.}}
        self.dividend_context = {'date': '2026-11-09', 'dividend_signal': {'red_target': .85, 'bond_target': .10}}
        self.pe_quotes = self.quotes({'SH510300': 4.})
        self.dividend_quotes = self.quotes({'SH512890': 2., 'SH511260': 100.})

    def quotes(self, prices):
        return {s: {'symbol': s, 'date': '2026-11-11', 'price': p, 'source': 'test raw close'} for s, p in prices.items()}

    def assert_financed(self, result, cash, holdings):
        old = {h['symbol']: h['quantity'] for h in holdings}
        trade = {row['symbol']: row for row in result['rows']}
        expected_cash = cash
        value = 0.
        for row in result['suggested_holdings']:
            order = trade[row['symbol']]
            signed = order['quantity'] * (-1 if order['side'] == 'sell' else 1)
            self.assertEqual(row['suggested_quantity'], old.get(row['symbol'], 0) + signed)
            if order['side'] == 'buy':
                self.assertEqual(order['quantity'] % 100, 0)
            expected_cash -= signed * row['reference_price'] + order['cost']
            value += row['suggested_quantity'] * row['reference_price']
        self.assertAlmostEqual(expected_cash, result['suggested_cash'])
        self.assertAlmostEqual(value + expected_cash, result['account'] - result['estimated_cost'])
        self.assertGreaterEqual(expected_cash, 0.)

    def test_pe_new_cash_uses_first_batch_and_actual_share_price(self):
        r = preview.calculate(self.context, self.pe, 100000., [], self.pe_quotes)
        p = r['suggested_holdings'][0]
        self.assertAlmostEqual(p['target_weight'], .2)
        self.assertEqual(p['suggested_quantity'], 4900)
        self.assertIn('允许1档', r['rows'][0]['reason'])
        self.assertAlmostEqual(r['estimated_cost'], 15.68)
        self.assertEqual(r['signal_date'], '2026-11-09')
        self.assertEqual(r['price_date'], '2026-11-11')
        self.assert_financed(r, 100000., [])

    def test_pe_deep_discount_still_only_advances_one_batch(self):
        self.context['valuation']['value'] = 12.
        r = preview.calculate(self.context, self.pe, 100000., [], self.pe_quotes)
        self.assertAlmostEqual(r['targets']['SH510300'], .2)

    def test_pe_existing_first_batch_can_advance_to_second(self):
        self.context['valuation']['value'] = 16.
        holdings = [{'symbol': 'SH510300', 'quantity': 5000}]
        r = preview.calculate(self.context, self.pe, 80000., holdings, self.pe_quotes)
        self.assertAlmostEqual(r['targets']['SH510300'], .4)
        self.assertIn('折算为1档', r['assumptions'][0])
        self.assert_financed(r, 80000., holdings)

    def test_pe_above_buy_band_keeps_existing_holdings(self):
        self.context['valuation']['value'] = 24.
        holdings = [{'symbol': 'SH510300', 'quantity': 1000}]
        r = preview.calculate(self.context, self.pe, 96000., holdings, self.pe_quotes)
        self.assertEqual(r['suggested_holdings'][0]['suggested_quantity'], 1000)
        self.assertEqual(r['estimated_cost'], 0.)

    def test_pe_high_valuation_exits_including_odd_lot(self):
        self.context['valuation']['value'] = 27.
        holdings = [{'symbol': 'SH510300', 'quantity': 1234}]
        r = preview.calculate(self.context, self.pe, 10000., holdings, self.pe_quotes)
        self.assertEqual(r['rows'][0]['side'], 'sell')
        self.assertEqual(r['rows'][0]['quantity'], 1234)
        self.assertEqual(r['suggested_holdings'][0]['suggested_quantity'], 0)
        self.assert_financed(r, 10000., holdings)

    def test_pe_excessive_equity_is_trimmed_before_adding(self):
        holdings = [{'symbol': 'SH510300', 'quantity': 20000}]
        r = preview.calculate(self.context, self.pe, 20000., holdings, self.pe_quotes)
        self.assertEqual(r['rows'][0]['side'], 'sell')
        self.assertEqual(r['suggested_holdings'][0]['suggested_quantity'], 15000)
        self.assert_financed(r, 20000., holdings)

    def test_dividend_orders_expensive_lot_before_flexible_stock_budget(self):
        r = preview.calculate(self.dividend_context, self.dividend, 100000., [], self.dividend_quotes)
        positions = {p['symbol']: p for p in r['suggested_holdings']}
        self.assertEqual(positions['SH511260']['suggested_quantity'], 100)
        self.assertEqual(positions['SH512890']['suggested_quantity'], 42400)
        self.assertGreaterEqual(r['suggested_cash'], 5000.)
        self.assert_financed(r, 100000., [])

    def test_dividend_target_below_one_lot_stays_cash(self):
        self.dividend_quotes['SH511260']['price'] = 136.
        r = preview.calculate(self.dividend_context, self.dividend, 100000., [], self.dividend_quotes)
        bond = next(p for p in r['suggested_holdings'] if p['symbol'] == 'SH511260')
        self.assertEqual(bond['suggested_quantity'], 0)
        self.assertAlmostEqual(bond['target_amount'], 10000.)
        self.assertIn('不足一手', next(row for row in r['rows'] if row['symbol'] == 'SH511260')['reason'])
        self.assert_financed(r, 100000., [])

    def test_dividend_rotation_is_conditional_sells_then_buys_and_self_financing(self):
        self.dividend_context['dividend_signal'].update(red_target=.2, bond_target=.75)
        holdings = [{'symbol': 'SH512890', 'quantity': 47500}]
        r = preview.calculate(self.dividend_context, self.dividend, 5000., holdings, self.dividend_quotes)
        self.assertEqual(r['rows'][0]['side'], 'sell')
        self.assertEqual(r['rows'][-1]['side'], 'buy')
        self.assertGreater(next(p for p in r['suggested_holdings'] if p['symbol'] == 'SH511260')['suggested_quantity'], 0)
        self.assert_financed(r, 5000., holdings)

    def test_dividend_per_asset_drift_band_avoids_unnecessary_trades(self):
        holdings = [{'symbol': 'SH512890', 'quantity': 43000}, {'symbol': 'SH511260', 'quantity': 90}]
        r = preview.calculate(self.dividend_context, self.dividend, 5000., holdings, self.dividend_quotes)
        self.assertEqual(r['estimated_cost'], 0.)
        self.assertTrue(all(row['side'] == 'hold' for row in r['rows']))
        self.assert_financed(r, 5000., holdings)

    def test_small_account_does_not_invent_fractional_lots_or_charge_empty_orders(self):
        r = preview.calculate(self.dividend_context, self.dividend, 100., [], self.dividend_quotes)
        self.assertEqual(r['suggested_cash'], 100.)
        self.assertEqual(r['estimated_cost'], 0.)
        self.assertTrue(all(p['suggested_quantity'] == 0 for p in r['suggested_holdings']))

    def test_invalid_account_and_quote_identity_are_rejected(self):
        for cash, holdings in [(0., []), (-1., []), (float('nan'), []),
                (1000., [{'symbol': 'H20269', 'quantity': 1}]),
                (1000., [{'symbol': 'SH510300', 'quantity': 1.5}]),
                (1000., [{'symbol': 'SH510300', 'quantity': 1}]*2)]:
            with self.subTest(cash=cash, holdings=holdings), self.assertRaises(ValueError):
                preview.calculate(self.context, self.pe, cash, holdings, self.pe_quotes)
        quotes = copy.deepcopy(self.dividend_quotes)
        quotes['SH512890']['date'] = '2026-11-10'
        with self.assertRaisesRegex(ValueError, '日期'):
            preview.calculate(self.dividend_context, self.dividend, 1000., [], quotes)

    def test_live_capabilities_use_actual_etfs_without_rewriting_model(self):
        original = {'id': preview.DIVIDEND_ID, 'capabilities': {'account_preview': False, 'executable_orders': False}}
        result = preview.decorate_strategy(copy.deepcopy(original))
        self.assertTrue(result['capabilities']['account_preview'])
        self.assertFalse(original['capabilities']['account_preview'])
        self.assertEqual(result['preview_assets'][0]['symbol'], 'SH512890')
        self.assertFalse(result['capabilities']['executable_orders'])

    def test_raw_quote_cache_is_validated_and_must_match_requested_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = pd.DataFrame([{'symbol': 'SH512890', 'date': pd.Timestamp('2026-11-11'), 'close': 1.23, 'volume': 100.}])
            with patch.object(preview, 'fetch_recent_bars', return_value=frame) as fetch:
                quote = preview._external_quote('SH512890', '2026-11-11', Path(tmp))
                self.assertEqual(preview._external_quote('SH512890', '2026-11-11', Path(tmp)), quote)
                self.assertEqual(fetch.call_count, 1)
                with self.assertRaisesRegex(ValueError, '收盘价'):
                    preview._external_quote('SH512890', '2026-11-12', Path(tmp))
            raw = Path(tmp) / 'SH512890-2026-11-11.csv'
            raw.write_text(raw.read_text().replace('1.23', '1.25'))
            with self.assertRaisesRegex(ValueError, '校验'):
                preview._external_quote('SH512890', '2026-11-11', Path(tmp))

    def test_service_uses_bound_snapshot_and_blocks_stale_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_id = '20261112-100000-12345678'
            directory = Path(tmp) / 'runs' / run_id
            directory.mkdir(parents=True)
            (directory / 'registration.json').write_text(json.dumps({'registry': registry()}))
            (directory / (preview.PE_ID+'_context.json')).write_text(json.dumps(self.context))
            payload = {'id': preview.PE_ID, 'data_end': '2026-11-11', 'runtime': {'stale': False}}
            snap = {'run_id': run_id, 'strategies': [payload]}
            with patch.object(strategy_service, 'OUT', Path(tmp)), patch.object(strategy_service, 'snapshot', return_value=snap), \
                    patch.object(preview, 'reference_quotes', return_value=self.pe_quotes) as quotes:
                result = strategy_service.account_preview(preview.PE_ID, run_id, 100000., [])
                self.assertEqual(result['mode'], 'fresh_entry')
                self.assertEqual(result['run_id'], run_id)
                with self.assertRaisesRegex(ValueError, '快照'):
                    strategy_service.account_preview(preview.PE_ID, 'old', 100000., [])
                payload['runtime']['stale'] = True
                quotes.reset_mock()
                with self.assertRaisesRegex(ValueError, '过期'):
                    strategy_service.account_preview(preview.PE_ID, run_id, 100000., [])
                quotes.assert_not_called()


if __name__ == '__main__':
    unittest.main()
