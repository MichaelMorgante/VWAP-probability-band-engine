from datetime import date, timedelta
import unittest
from scripts.entry_population import assign, origins, PILOT


class Population(unittest.TestCase):
    def test_calendar(self):
        days = [str(date(2025,6,1)+timedelta(days=i)) for i in range(22)]
        roles = assign(days)
        self.assertTrue(all(roles[d]==("engineering",False) for d in PILOT))
        self.assertEqual(sum(x[1] for x in roles.values()),3)
        self.assertTrue(all(r=="discovery" for r,p in roles.values() if p))
        self.assertEqual([sum(r==k for r,p in roles.values()) for k in
                          ("discovery","selection","evaluation")],[10,5,5])
        with self.assertRaises(ValueError):
            assign(days[::-1])

    def test_clock(self):
        for d in (date(2025,2,3),date(2025,7,1)):
            t = origins(d)
            self.assertEqual(len(t),265)
            self.assertEqual(t[-1]-t[0],264*60000)