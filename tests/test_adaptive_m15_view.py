import json
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from math import sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.adaptive_clock import SessionClock, Quote, BidBar
from src.adaptive_journal import FeedBatch, JournalSession
from src.adaptive_m15_view import (
    compact_m15, release_index, restore_law, select_m15, absolute_edges,
    project_m15, read_m15_snapshot,
)
from src.adaptive_seasonality import SeasonalProfile
from src.adaptive_snapshot import snapshot, write_snapshot
from src.adaptive_terminal import issue_terminal
from src.adaptive_terminal_state import BidOriginFeatures, FineRelease
from test_adaptive_coordinator import fixture
from test_adaptive_path_release import fixture as path_fixture


class M15ViewTests(unittest.TestCase):
    def test_exact_prices_routes_tails_and_expiry(self):
        r=path_fixture()
        f=FineRelease(r.effective,r.latest_training_session,5000,40,"fine","hash",6,
            "Fine direct",0,(0,0,0),(0,0,0),(-10,-10,-10),(10,10,10),1)
        d=r.effective
        t=SessionClock(d).at(10,0)
        origin=BidOriginFeatures(d,t,5,100,2,10,10,100,110,True,True,None)
        index=release_index(SimpleNamespace(common_path=(r,),fine=(f,)))
        first=issue_terminal(origin,(r,),(f,))
        second=issue_terminal(replace(origin,origin_ms=t+60000,native_bid=110,
                                      fine_ready=False),(r,),(f,))
        absent=issue_terminal(replace(origin,origin_ms=t+120000,path_ready=False,
                                      fine_ready=False),(r,),(f,))
        pairs=((first.standalone_m15,"standalone"),(first.path_m15,"common_path"),
               (second.standalone_m15,"standalone"),(second.path_m15,"common_path"),
               (absent.standalone_m15,"standalone"))
        records=tuple(compact_m15(x,c) for x,c in pairs)
        edges=np.array([90.,100.,105.,110.,115.])
        masses=project_m15(records,edges,index,d)
        for i,(original,_) in enumerate(pairs):
            if original.ready:
                np.testing.assert_array_equal(masses[i],original.law.partition_masses(edges))
                self.assertEqual(restore_law(records[i],index,d).location,original.law.location)
                self.assertAlmostEqual(masses[i].sum(),1.)
            else:
                self.assertTrue(np.isnan(masses[i]).all())
        self.assertEqual(masses[1,0],first.path_m15.law.cdf(90.))
        self.assertEqual(masses[1,-1],first.path_m15.law.sf(115.))
        self.assertEqual(select_m15(records,t+899999),records[::2])
        self.assertEqual(select_m15(records,t+900000),(records[2],records[4]))
        self.assertEqual(select_m15(records,t+960000),(records[4],))
        self.assertEqual(select_m15(records,t+960000,active=False),records[::2])
        self.assertEqual(select_m15(records,t),(records[0],))
        self.assertTrue(np.all(np.diff(absolute_edges(records))==5))
        with self.assertRaises(ValueError):
            restore_law(replace(records[0],release_id="missing"),index,d)

    def test_committed_restart_and_expiry(self):
        d=date(2025,7,9); clock=SessionClock(d); t=clock.context_ms
        p=SeasonalProfile(d,date(2025,7,8),100,"fixture",(1.,)*26,(1.,)*26,(1.,)*20)
        c=fixture(d,p)
        c.common_path=(path_fixture(),)
        def batch(i):
            end=i+60
            lo=i if i==0 else i+1
            price=lambda k:100.+.001*k+.1*sin(k/11)
            q=tuple(Quote(t+k*1000,k,price(k),price(k)+.1) for k in range(lo,end+1))
            x=[price(k) for k in range(i,end)]
            b=BidBar(t+i*1000,x[0],max(x),min(x),x[-1],60)
            return FeedBatch(t+end*1000,q,(b,))
        with tempfile.TemporaryDirectory() as tmp:
            jpath=Path(tmp)/"j.sqlite"
            state=Path(tmp)/"state.json"
            def opened():
                return JournalSession(jpath,c,symbol="US100.cash",source_id="fixture",model_id="fixture")
            with opened() as j:
                for i in range(0,8100,60):
                    j.append(batch(i))
                old=j.m15_issuances
                self.assertEqual(len(old),32) # 09:30 through 09:45, two routes
                self.assertEqual(len(select_m15(old,j.watermark)),15)
                write_snapshot(state,snapshot(j))
                v,rows,asof=read_m15_snapshot(state,model_id="fixture",candidate_id=None,now_ms=0)
                self.assertEqual(rows,old)
                self.assertEqual(asof,j.watermark)
                self.assertEqual(v["journal_digest"],j.last_digest)
                releases=release_index(c)
                edges=absolute_edges(rows)
                before=project_m15(rows,edges,releases,d)
                self.assertTrue(np.isfinite(before).any())
            with opened() as j:
                self.assertEqual(j.m15_issuances,old)
                np.testing.assert_array_equal(project_m15(j.m15_issuances,edges,releases,d),before)
                j.append(batch(8100))
                self.assertEqual(j.m15_issuances[:len(old)],old)
                active=select_m15(j.m15_issuances,j.watermark)
                self.assertEqual(len(active),15)
                self.assertEqual(active[0].origin_ms,clock.at(9,32))
                self.assertEqual(active[-1].origin_ms,clock.at(9,46))
                write_snapshot(state,snapshot(j))
                _,rows,_=read_m15_snapshot(state,model_id="fixture",candidate_id=None,now_ms=0)
                self.assertEqual(rows,j.m15_issuances)
                with self.assertRaises(ValueError):
                    read_m15_snapshot(state,model_id="wrong",candidate_id=None,now_ms=0)
                v=json.loads(state.read_text())
                v["m15_issuances"].append(v["m15_issuances"][-1])
                write_snapshot(state,v)
                with self.assertRaises(ValueError):
                    read_m15_snapshot(state,model_id="fixture",candidate_id=None,now_ms=0)


    def test_provisional_clock_and_fail_closed(self):
        d=date(2027,1,4); t=SessionClock(d).at(10,0)
        r=path_fixture()
        origin=BidOriginFeatures(r.effective,SessionClock(r.effective).at(10,0),5,
            100,2,10,10,100,110,True,False,None)
        issue=issue_terminal(origin,(r,),())
        rows=[replace(compact_m15(f,c),origin_ms=t,expiry_ms=t+900000)
              for f,c in ((issue.standalone_m15,"standalone"),(issue.path_m15,"common_path"))]
        from dataclasses import asdict
        packet=dict(schema_version=1,m15_schema_version=1,journal_model_id="fixture",
            symbol="US100.cash",session=d.isoformat(),watermark_ms=t,mode="provisional_shadow",
            candidate_id="fixture-candidate",feed_status="observational_agreement_only",
            generated_utc_ms=t+3000,publication_delay_ms=3000,session_complete=False,
            m15_issuances=[asdict(x) for x in rows])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"state.json"
            write_snapshot(p,packet)
            _,out,asof=read_m15_snapshot(p,model_id="fixture",
                candidate_id="fixture-candidate",now_ms=t+4000)
            self.assertEqual(out,tuple(rows))
            self.assertEqual(asof,t+4000)
            for candidate,now in (("different",t+4000),("fixture-candidate",t+9000)):
                with self.assertRaises(ValueError):
                    read_m15_snapshot(p,model_id="fixture",candidate_id=candidate,now_ms=now)
            packet["feed_status"]="stopped_or_failed"
            write_snapshot(p,packet)
            with self.assertRaises(ValueError):
                read_m15_snapshot(p,model_id="fixture",candidate_id="fixture-candidate",now_ms=t+4000)