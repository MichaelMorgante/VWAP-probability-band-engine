import unittest
from src.adaptive_clock import Quote
from src.adaptive_tape import QuoteTape
from src.adaptive_outcomes import first_event,OutcomeBook
from test_adaptive_executable_risk import risk_fixture

class OutcomeTests(unittest.TestCase):
    def test_inclusive_tie_and_early_event_before_gap(self):
        t=QuoteTape(); origin=100000; q=Quote(origin,0,100,101)
        t.append((q,))
        t.append((Quote(origin+1000,1,112,113),))
        t.advance(origin+60000)
        a=first_event(t,origin,q,100,1,10,60,5,"bid")
        self.assertEqual(a.status,"POSITIVE")
        self.assertFalse(a.complete)
        z=Quote(origin+60000,3,100,101)
        t=QuoteTape(); t.append((q,))
        for k in range(1,60):
            t.append((Quote(origin+k*1000,k,100,101),))
        t.append((Quote(origin+60000,60,90,91),Quote(origin+60000,61,110,111)))
        a=first_event(t,origin,q,100,1,10,60,5,"bid")
        self.assertEqual(a.status,"AMBIGUOUS")
        self.assertTrue(a.complete)
        self.assertFalse(a.identified)

    def test_execution_waits_for_maturity(self):
        f=risk_fixture(); o=f.context.origin_ms
        tape=QuoteTape(); tape.append((f.context.quote,))
        book=OutcomeBook(tape)
        book.add(("execution",*f.key),f.maturity_ms,"execution",(f,),f)
        for k in range(1,306):
            t=o+k*1000
            tape.append((Quote(t,k+1,100,101),))
        r,=book.due(f.maturity_ms)
        self.assertTrue(r.matched)
        self.assertEqual(r.label.status,"RESOLVED")
        self.assertIs(r.forecasts[0],f)
        self.assertIsNone(book.next_due)

if __name__=="__main__": unittest.main()