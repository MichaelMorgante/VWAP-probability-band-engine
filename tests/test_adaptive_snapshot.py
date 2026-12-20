import json
import tempfile
import unittest
from pathlib import Path
from datetime import date
from math import sin
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_journal import FeedBatch,JournalSession
from src.adaptive_snapshot import snapshot,write_snapshot
from test_adaptive_coordinator import fixture

class SnapshotTests(unittest.TestCase):
    def test_independent_readiness_shift_and_atomic_file(self):
        d=date(2025,7,9); t=SessionClock(d).context_ms
        with tempfile.TemporaryDirectory() as tmp:
            with JournalSession(Path(tmp)/"j.sqlite",fixture(d),symbol="US100.cash",
                                source_id="fixture",model_id="fixture") as s:
                p=[100+sin(i/7) for i in range(5521)]
                for i in range(0,5520,60):
                    lo=i if i==0 else i+1
                    k=i+60
                    q=tuple(Quote(t+j*1000,j,p[j],p[j]+.1) for j in range(lo,k+1))
                    bar=BidBar(t+i*1000,p[i],max(p[i:i+60]),min(p[i:i+60]),p[i+59],60)
                    s.append(FeedBatch(t+k*1000,q,(bar,)))
                v=snapshot(s)
                self.assertTrue(v["structural_ready"])
                self.assertTrue(v["ghost_ready"])
                self.assertEqual(v["ghost"]["target"],"descriptive_occupancy")
                self.assertEqual(v["ghost"]["status"],"raw_gaussian_fallback")
                self.assertEqual(len(v["structural"]["shift_points"]),6)
                path=Path(tmp)/"state.json"
                write_snapshot(path,v)
                self.assertEqual(json.loads(path.read_text())["sequence"],s.last_id)
                s.append(FeedBatch(s.watermark+6000,(),()))
                stale=snapshot(s)
                self.assertTrue(stale["structural_ready"])
                self.assertFalse(stale["ghost_ready"])
                self.assertIsNone(stale["ghost"])
                write_snapshot(path,stale)
                self.assertIsNone(json.loads(path.read_text())["ghost"])
                previous=s.engine.latest_local["m60_H60_5s"]
                self.assertTrue(previous.ready)
                s.append(FeedBatch(t+5527000,(Quote(t+5527000,5527,101.,101.1),),()))
                self.assertGreater(s.engine.grids[5].segment,previous.segment)
                self.assertIs(s.engine.latest_local["m60_H60_5s"],previous)
                resumed=snapshot(s)
                self.assertTrue(resumed["quote_ready"])
                self.assertFalse(resumed["ghost_ready"])
                self.assertIsNone(resumed["ghost"])
                s.append(FeedBatch(t+5530000,(Quote(t+5530000,5530,102.,102.1),),()))
                new=s.engine.latest_local["m60_H60_5s"]
                self.assertEqual(new.segment,s.engine.grids[5].segment)
                self.assertFalse(new.ready)
                self.assertFalse(snapshot(s)["ghost_ready"])

if __name__=="__main__": unittest.main()