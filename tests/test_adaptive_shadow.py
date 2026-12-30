import tempfile
import unittest
from pathlib import Path
from datetime import date
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_journal import JournalSession,FeedBatch
from src.adaptive_shadow import ShadowPolicy,ShadowAdmission
from test_adaptive_coordinator import fixture

class Reader:
    def __init__(self,t):
        self.t=t
        self.q=tuple(Quote(t+i*1000,i,100+i*.01,101+i*.01) for i in range(121))
        self.b=tuple(BidBar(t+i*1000,self.q[i].bid,self.q[i+59].bid,self.q[i].bid,
                            self.q[i+59].bid,60) for i in (0,60))
    def candidate(self,p,t,seq):
        return FeedBatch(t,tuple(q for q in self.q if p<q.timestamp_ms<=t),
                         tuple(b for b in self.b if p<b.completion_ms<=t))

def invented_shadow(day):
    from scripts.adaptive_demo import _fixtures
    from src.adaptive_release_policy import ProspectiveReleases
    from src.adaptive_seasonality import SeasonalProfile
    _,path,fine = _fixtures()
    profile = SeasonalProfile(day,date(2025,7,8),100,"synthetic",
                              (1.,)*26,(1.,)*26,(1.,)*20)
    c = fixture(day,profile)
    c.status = "prospective_shadow_unvalidated"
    c.candidate_id = "a"*64
    for name in ("occupancy","economic_shapes","held_shapes","har","fine",
                 "common_path","reach","midpoint","completed_laws","raw_competing",
                 "scheduled_midpoint","scheduled_bid","held_ghost","held_structural"):
        values = {"common_path":(path,),"fine":(fine,)}.get(name,())
        setattr(c,name,ProspectiveReleases(day,c.candidate_id,values))
    return c


def generated_prefix(j):
    from math import sin
    start = j.engine.clock.context_ms
    prices = [round(1000+8*sin(i/71)+4*sin(i/19)+.002*i,2) for i in range(9001)]
    for i in range(0,9000,60):
        bids = prices[i:i+60]
        bar = BidBar(start+i*1000,bids[0],max(bids),min(bids),bids[-1],60)
        quotes = tuple(Quote(start+k*1000,k,prices[k],prices[k]+.1)
                       for k in range(i+1 if i else 0,i+61))
        j.append(FeedBatch(bar.completion_ms,quotes,(bar,)))


def frozen_pair(j,offset=120,latency=3000):
    from datetime import datetime, timezone
    from unittest.mock import patch
    from src.adaptive_overlay import shadow_publication
    with patch("src.adaptive_snapshot.datetime",wraps=datetime) as now:
        now.now.return_value=datetime.fromtimestamp((j.watermark+latency)/1000,timezone.utc)
        return shadow_publication(j,policy=ShadowPolicy(),offset_minutes=offset)


class ShadowTests(unittest.TestCase):
    def test_shadow_steps_and_context(self):
        from src.adaptive_snapshot import activity_fields
        d=date(2027,1,4)
        c=invented_shadow(d)
        with tempfile.TemporaryDirectory() as tmp:
            def opened():
                return JournalSession(Path(tmp)/"j",c,symbol="US100.cash",
                                      source_id="invented",model_id="test")
            with opened() as j:
                generated_prefix(j)
                v,frame=frozen_pair(j)
                version,digest,opening,fresh,panel,core=frame.split("#")
                self.assertEqual(fresh,"5000")
                f=core.split("|")
                self.assertEqual((version,digest),("P9S1",j.last_digest))
                self.assertEqual(int(opening),j.engine.clock.at(9,30))
                self.assertEqual(panel.split(","),list(activity_fields(v)))
                self.assertEqual(panel.split(",")[3],"10:00")
                self.assertEqual(f[:2],["P7OV3","S"])
                self.assertEqual(f[7:10],["120","3000","3000"])
                self.assertEqual(f[11],c.candidate_id)
                self.assertEqual(f[45:-1:8],[str(int(opening)+i*60000) for i in range(30)])
                self.assertEqual(int(f[14]),j.watermark)
                self.assertEqual(f[12:14],["1","1"])
                self.assertEqual(frozen_pair(j,-300)[1].split("#")[-1].split("|")[14:],f[14:])
                for bad in (2999,8001):
                    with self.assertRaises(ValueError):
                        frozen_pair(j,latency=bad)
                with self.assertRaises(ValueError):
                    frozen_pair(j,offset=61)
            with opened() as j:
                self.assertEqual(frozen_pair(j)[1],frame)
                j.append(FeedBatch(j.watermark+5001,(),()))
                with self.assertRaises(ValueError):
                    frozen_pair(j)

    def test_paired_publication_and_wall_expiry(self):
        from scripts.adaptive_publication import read_shadow_pair
        from src.adaptive_snapshot import write_snapshot
        from src.adaptive_m15_view import (select_terminal, release_index,
                                          project_terminal, absolute_edges)
        import numpy as np
        d=date(2027,7,7)
        c=invented_shadow(d)
        with tempfile.TemporaryDirectory() as tmp, JournalSession(
                Path(tmp)/"j",c,symbol="US100.cash",source_id="invented",model_id="test") as j:
            state,frame=Path(tmp)/"state.json",Path(tmp)/"display.frame"
            generated_prefix(j)
            old,first=frozen_pair(j,180)
            frame.write_bytes(first.encode("ascii"))
            def read(t,offset=180):
                return read_shadow_pair(state,frame,session=d,model_id="test",
                    candidate_id=c.candidate_id,policy=ShadowPolicy(),offset_minutes=offset,now_ms=t)
            t=j.watermark
            write_snapshot(state,old)
            v,rows,asof=read(t+3000)
            self.assertEqual(v["journal_digest"],j.last_digest)
            self.assertEqual(rows,j.m15_issuances)
            releases=release_index(c)
            def active(h,ch="common_path"):
                return select_terminal(v,rows,h,channel=ch,as_of_ms=asof)
            initial=active(900,"standalone")
            edges=absolute_edges(initial)
            grid=project_terminal(initial,edges,releases,d)
            self.assertTrue(np.isfinite(grid).any())
            self.assertEqual([len(active(h)) for h in (60,300,900)],[1,5,15])
            # Last quote at 10:00:57, visible at precisely 10:01:00.
            quotes=tuple(Quote(t+i*1000,9000+i,1000.,1000.1) for i in range(1,58))
            j.append(FeedBatch(t+57000,quotes,()))
            new,later=frozen_pair(j,180)
            write_snapshot(state,new)
            with self.assertRaises(ValueError):
                read(t+60000)
            frame.write_bytes(later.encode("ascii"))
            v,rows,asof=read(t+60000)
            self.assertEqual([len(active(h)) for h in (60,300,900)],[0,4,14])
            self.assertEqual(active(900,"standalone"),initial[1:])
            np.testing.assert_array_equal(project_terminal(initial,edges,releases,d),grid)
            self.assertEqual(len(select_terminal(v,rows,60,channel="common_path",
                             active=False,as_of_ms=asof)),31)
            for bad in (None,t+59999,t+65001):
                with self.assertRaises(ValueError):
                    select_terminal(v,rows,900,as_of_ms=bad)
            with self.assertRaises(ValueError):
                read(t+60000,120)
            with self.assertRaises(ValueError):
                read(t+65001)
            frame.write_bytes((later[:-1]+"!").encode("ascii"))
            with self.assertRaises(ValueError):
                read(t+60000)
            frame.write_bytes(later.encode("ascii"))
            write_snapshot(state,dict(new,short_bid_issuances=[]))
            with self.assertRaises(ValueError):
                read(t+60000)
            write_snapshot(state,dict(mode="provisional_shadow",feed_status="stopped_or_failed"))
            with self.assertRaises(ValueError):
                read(t+60000)

    def test_delay_restart_revision(self):
        d=date(2027,1,4); t=SessionClock(d).context_ms
        c=fixture(d); c.status="prospective_shadow_unvalidated"; c.candidate_id="a"*64
        r=Reader(t)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"j"
            def open_j():
                return JournalSession(path,c,symbol="fixture",source_id="fake",model_id="test")
            with open_j() as j:
                a=ShadowAdmission(j,r,ShadowPolicy())
                a.advance(t+63000,t+62000)
                a.advance(t+63000,t+62000)
                self.assertEqual(j.watermark,t+60000)
                with self.assertRaises(RuntimeError):
                    a.advance(t+70000,t+62000)
            with open_j() as j:
                a=ShadowAdmission(j,r,ShadowPolicy())
                a.advance(t+123000,t+122000)
                self.assertEqual(j.watermark,t+120000)
                old=r.q[60]
                r.q=r.q[:60]+(Quote(old.timestamp_ms,old.sequence,old.bid,old.ask+.1),)+r.q[61:]
                with self.assertRaises(RuntimeError):
                    a.advance(t+124000,t+123000)
            with open_j() as j:
                with self.assertRaises(RuntimeError):
                    ShadowAdmission(j,r,ShadowPolicy())

if __name__=="__main__": unittest.main()