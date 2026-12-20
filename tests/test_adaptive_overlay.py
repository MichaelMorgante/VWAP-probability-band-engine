import unittest,tempfile
from pathlib import Path
from datetime import date
from math import sin
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_journal import JournalSession,FeedBatch
from src.adaptive_snapshot import snapshot
from src.adaptive_overlay import overlay_payload,write_overlay,invalidate_overlay
from test_adaptive_coordinator import fixture

class OverlayTests(unittest.TestCase):
    def test_frame_and_restart(self):
        d=date(2025,7,9); t=SessionClock(d).context_ms
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"journal"
            def open_j():
                return JournalSession(path,fixture(d),symbol="US100.cash",source_id="fixture",model_id="fixture")
            with open_j() as j:
                p=[100+sin(i/7) for i in range(5821)]
                for i in range(0,5820,60):
                    lo=i if i==0 else i+1
                    k=i+60
                    q=tuple(Quote(t+x*1000,x,p[x],p[x]+.1) for x in range(lo,k+1))
                    b=BidBar(t+i*1000,p[i],max(p[i:i+60]),min(p[i:i+60]),p[i+59],60)
                    j.append(FeedBatch(t+k*1000,q,(b,)))
                v=snapshot(j)
                f=overlay_payload(j,v,offset_minutes=0,london_open=99).split("|")
                self.assertEqual(len(f),46)
                self.assertEqual(f[:4],["P7OV1","A","US100.cash",str(d)])
                self.assertEqual(f[12:14],["1","1"])
                self.assertEqual(f[44],"GAUSS")
                self.assertNotIn("N/A",f[36])
                self.assertIn("N/A",f[38])
                out=Path(tmp)/"frame"
                write_overlay(out,j,v,offset_minutes=0,london_open=99)
                self.assertEqual(out.read_text().split("|"),f)
                invalidate_overlay(out)
                self.assertEqual(out.read_text(),"P7OV1|INVALID|END")
            with open_j() as j:
                f2=overlay_payload(j,snapshot(j),offset_minutes=0,london_open=99).split("|")
                self.assertEqual(f[:6]+f[7:],f2[:6]+f2[7:])

if __name__=="__main__": unittest.main()