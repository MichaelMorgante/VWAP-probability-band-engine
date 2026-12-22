import unittest
from datetime import date
from src.adaptive_clock import Quote,SessionClock
from src.adaptive_occupancy import OccupancyRelease
from scripts.entry_ghost_grid import publish


class Grid(unittest.TestCase):
    def test_prefix(self):
        c=SessionClock(date(2025,4,2))
        t=c.context_ms
        q=[Quote(t+5000*i,i,100+i%3,102+i%3) for i in range(150)]
        end=q[-1].timestamp_ms
        q.extend([Quote(end,150,105,107),Quote(end+1,151,150,152)])
        r=publish(c,q,(),end,end)
        self.assertEqual(r,publish(c,q[:-1],(),end,end))
        self.assertEqual((len(r),r[-1]["mid"],r[-1]["updates"]),(13,106,2))
        self.assertEqual(r[-1]["route"],"raw_gaussian_fallback")
        self.assertEqual(r[-1]["high"],106)

    def test_gap_and_release(self):
        c=SessionClock(date(2025,4,2))
        q=[Quote(c.context_ms+5000*i,i,100+i%3,102+i%3) for i in range(150)]
        end=q[-1].timestamp_ms
        r=OccupancyRelease(c.session,date(2025,4,1),5,1000,"test",(-3,-2,-1,1,2,3))
        a=publish(c,q,(r,),end,end)[-1]
        self.assertAlmostEqual(a["hi1"],a["centre"]+a["width"])
        self.assertEqual(a["release"],"2025-04-02")
        b=publish(c,q[:-2]+q[-1:],(r,),end,end)[-1]
        self.assertTrue(b["valid"])
        self.assertFalse(b["ready"])