import unittest

from test_adaptive_executable_risk import risk_fixture
from src.adaptive_clock import Quote
from src.adaptive_executable_risk import QUOTE,STRESS
from src.adaptive_execution_labels import TimestampGroup,ExecutionAttempt


def group(t,bid=100,ask=101):
    return TimestampGroup(t,bid,bid,ask,ask)


def resolved_fixture(scenario=STRESS,origin_ms=1000000):
    i=risk_fixture(scenario,origin_ms)
    a=ExecutionAttempt(i); o=i.context.origin_ms
    a.observe(group(o+100)) if scenario==STRESS else None
    a.observe(TimestampGroup.from_quotes((Quote(o+250,20,99.,100.),
                                         Quote(o+250,21,100.,102.))))
    for t in range(o+5000,i.expiry_ms+1,5000):
        a.observe(group(t))
    # Exact expiry cannot fill. First admissible terminal group is delayed.
    a.observe(TimestampGroup(i.expiry_ms+250,105.,106.,106.,107.))
    assert a.advance(i.maturity_ms-1) is None
    return i,a.advance(i.maturity_ms)


class ExecutionLabelTests(unittest.TestCase):
    def test_timestamp_atomic_quote_and_stress(self):
        for scenario,long,short in ((QUOTE,3.,-8.),(STRESS,1.5,-9.5)):
            i,o=resolved_fixture(scenario)
            self.assertEqual(o.status,"RESOLVED")
            self.assertEqual(o.entry_ms,i.context.origin_ms+250)
            self.assertEqual(o.exit_ms,i.expiry_ms+250)
            self.assertEqual((o.long_net,o.short_net),(long,short))

    def test_no_fill_and_recovery_not_label(self):
        i=risk_fixture(STRESS)
        a=ExecutionAttempt(i); o=i.context.origin_ms
        with self.assertRaises(ValueError):
            a.observe(group(o))
        a.observe(group(o+5001))
        y=a.advance(i.maturity_ms)
        self.assertEqual(y.status,"NO_FILL")
        self.assertIsNone(y.long_net)
        a=ExecutionAttempt(i)
        a.observe(group(o+5000))  # equality at cap is allowed
        a.observe(group(i.expiry_ms+250,105,106))  # unsupported gap
        y=a.advance(i.maturity_ms)
        self.assertEqual(y.status,"UNRESOLVED")
        self.assertEqual(y.entry_ms,o+5000)
        self.assertIsNone(y.exit_ms)
        self.assertIsNone(y.long_net)
        self.assertAlmostEqual(y.long_recovery,2.5)
        with self.assertRaises(ValueError):
            a.observe(group(i.maturity_ms))