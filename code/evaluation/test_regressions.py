import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence import analyze, allocate


class RegressionTests(unittest.TestCase):
    def request(self, **overrides):
        q = dict(case_id='case_x', campaign_id='campaign_x', as_of='2026-01-10',
                 budget_usd=100, objective='cost_per_outcome', success_event='paid_order',
                 secondary_metric='return_rate', secondary_operator='<=',
                 secondary_limit_pct=10, outcome_value_usd='', incentive_cost_usd='',
                 question='Spend flexibly')
        q.update(overrides)
        return q

    def row(self, q, delivery_id='delivery_a', count=5, numerator=1, denominator=10,
            settles=None, cap=35, score=1):
        return dict(scope=dict(scope_id='scope_a', eligible=1, max_spend_usd=cap),
                    ad=dict(ad_id='ad_a', campaign_id=q['campaign_id'], ad_source='campaign'),
                    d=dict(delivery_id=delivery_id, spend_usd=50),
                    outcome=dict(event=q['success_event'], count=count, settles_on=settles),
                    secondary=dict(metric=q['secondary_metric'], numerator=numerator,
                                   denominator=denominator, window_days=7,
                                   reported_on='2026-01-09', settles_on=settles),
                    limit={}, calc=dict(score=score, cap=cap, ok=True, fixed=False))

    def test_pending_outcome_cannot_fund(self):
        q = self.request()
        row = self.row(q, count=None, numerator=None, settles='2026-01-12')
        result = analyze(q, row)
        self.assertEqual(result['metric']['primary']['status'], 'pending')
        self.assertFalse(result['ok'])

    def test_secondary_limit_includes_exact_boundary(self):
        q = self.request()
        result = analyze(q, self.row(q, numerator=1, denominator=10))
        self.assertEqual(result['metric']['secondary']['value'], 10)
        self.assertTrue(result['metric']['secondary']['meets_limit'])
        self.assertTrue(result['ok'])

    def test_one_ad_scope_is_allocated_once_and_capped(self):
        q = self.request()
        rows = [self.row(q, 'delivery_a', cap=35), self.row(q, 'delivery_b', cap=35)]
        allocations, remaining = allocate(q, rows)
        self.assertEqual(len(allocations), 1)
        self.assertEqual(allocations[0]['allocation_usd'], 35)
        self.assertEqual(remaining, 65)

    def test_fixed_booking_does_not_allow_partial_spend(self):
        q = self.request(question='Book at most one complete block at its signed amount. No partial blocks.')
        row = self.row(q, cap=35)
        self.assertTrue(analyze(q, row)['fixed'])
        self.assertEqual(analyze(q, row)['cap'], 0)

    def test_unresolved_spanish_audit_uses_worst_case_only_for_spanish(self):
        q = self.request(question=('Spanish audit covers a fixed 100-checkout cohort: 98 adjudicated, '
                                   'two unresolved. The handoff records 1 misroutes among the 98 adjudicated checkouts.'),
                         secondary_limit_pct=2)
        spanish = self.row(q, numerator=1, denominator=98)
        spanish['scope']['language'] = 'es-US'
        result = analyze(q, spanish)
        self.assertEqual(result['metric']['secondary']['status'], 'partial_window')
        self.assertEqual(result['metric']['worst_pct'], 3)
        self.assertFalse(result['metric']['secondary']['meets_limit'])
        english = self.row(q, numerator=1, denominator=98, delivery_id='delivery_b')
        english['scope']['language'] = 'en-US'
        self.assertNotIn('worst_pct', analyze(q, english)['metric'])


if __name__ == '__main__':
    unittest.main()
