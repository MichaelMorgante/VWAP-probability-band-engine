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
            self.assertEqual(v["shadow_origins"],j.shadow_origins)
            from src.adaptive_overlay import publication_digest
            from scripts.adaptive_display import ArchiveRefresh
            guard = ArchiveRefresh()
            guard.check_prefix(v)
            labels = dict(v["shadow_origins"])
            for bad in ({}, {**labels,str(t):"During replay"}, {**labels,"0":"Unknown"}):
                wrong = dict(v,shadow_origins=bad)
                wrong["publication_sha256"] = publication_digest(wrong,first)
                write_snapshot(state,wrong)
                with self.assertRaisesRegex(ValueError,"issue sources"):
                    read(t+3000)
            write_snapshot(state,old)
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
            changed = dict(labels)
            changed[str(t)] = "During run"
            with self.assertRaisesRegex(ValueError,"earlier M15"):
                guard.check_prefix(dict(v,shadow_origins=changed))
            guard.check_prefix(v)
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

    def test_notebook_consumes_generated_pair(self):
        import asyncio, io, json, os
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from scripts.adaptive_publication import read_shadow_pair
        from src.adaptive_m15_view import release_index
        from src.adaptive_snapshot import write_snapshot
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        doc=json.loads((root/"notebooks/live/live_trading.ipynb").read_text(encoding="utf-8"))
        d=date(2027,7,7)
        c=invented_shadow(d)
        with tempfile.TemporaryDirectory() as tmp, JournalSession(
                Path(tmp)/"j",c,symbol="US100.cash",source_id="invented",model_id="test") as j:
            generated_prefix(j)
            t=j.watermark
            old,prior=frozen_pair(j,180)
            quotes=tuple(Quote(t+i*1000,9000+i,1000.,1000.1) for i in range(1,57))
            j.append(FeedBatch(t+56000,quotes,()))
            v,text=frozen_pair(j,180)
            state,frame=Path(tmp)/"state.json",Path(tmp)/"display.frame"
            from scripts import run_adaptive_shadow as bridge
            source=bridge.desk_source(state,frame,"test",c,ShadowPolicy(),180)
            ui={}
            async def exercise():
                for cell in doc["cells"]:
                    if cell["cell_type"]=="code":
                        exec(compile("".join(cell["source"]),"desk","exec"),ui)
                now=t+59000
                async def until(ok):
                    for _ in range(200):
                        if task.done():
                            await task
                            self.fail("Unexpected monitor exit")
                        if ok():
                            return
                        await asyncio.sleep(.05)
                    self.fail("Display did not update")
                from threading import Event
                publish, exited, caught_up = Event(), Event(), Event()
                def produce(*, stop_event):
                    try:
                        if not publish.wait(12):
                            raise TimeoutError("No publication requested")
                        write_snapshot(state,v)
                        frame.write_bytes(text.encode("ascii"))
                        if not stop_event.wait(60):
                            raise TimeoutError("No stop received")
                    finally:
                        exited.set()
                ui["desk_activation"]=lambda: True
                ui["select_mode"]()
                self.assertEqual(ui["connection_mode"].value,"automatic")
                self.assertIsNone(ui["advanced_settings"].selected_index)
                self.assertEqual(runner.call_count,0)
                from pathlib import PureWindowsPath
                a,b = (PureWindowsPath("C:/"+p+"/terminal64.exe") for p in ("Example","Other"))
                runner.side_effect=bridge.TerminalChoice([a])
                ui["desk_start"].click()
                await asyncio.wait_for(ui["desk_task"],3)
                self.assertEqual(runner.call_args.args[:2],(None,None))
                self.assertTrue(runner.call_args.kwargs["automatic"])
                self.assertEqual(ui["found_paths"].value,str(a))
                ui["use_path"].click()
                self.assertEqual(ui["desk_preferences"]()["connection"],"automatic")
                self.assertEqual(ui["saved_terminal"],str(a))
                runner.side_effect=bridge.TerminalChoice([a,b])
                ui["desk_start"].click()
                await asyncio.wait_for(ui["desk_task"],3)
                self.assertEqual(runner.call_args.args[:2],(a,None))
                self.assertIsNone(ui["found_paths"].value)
                ui["found_paths"].value=str(a)
                ui["use_path"].click()
                self.assertEqual(ui["desk_preferences"]()["connection"],"manual")
                self.assertIsNone(ui["broker_offset"].value)
                previous_task=ui["desk_task"]
                runner.reset_mock()
                ui["terminal_input"].value="C:/Example/terminal64.exe"
                ui["broker_offset"].value=180
                ui["forget_terminal"].value=True
                ui["save_defaults"].click()
                self.assertIn("Not saved",ui["settings_note"].value)
                ui["desk_start"].click()
                self.assertIs(ui["desk_task"],previous_task)
                self.assertEqual(runner.call_count,0)
                ui["forget_terminal"].value=False
                def launch(worker):
                    def fake(path,offset,events,*,stop_event,automatic):
                        if automatic or path.name!="terminal64.exe" or offset!=180:
                            raise AssertionError("Wrong selection")
                        events.put(source)
                        if worker is produce:
                            events.put("Catching up | 09:12 of 09:30 NY")
                            if not caught_up.wait(12):
                                raise TimeoutError("No catch-up status")
                        events.put("Monitoring")
                        worker(stop_event=stop_event)
                    runner.side_effect=fake
                    ui["desk_start"].click()
                    return ui["desk_task"]
                stamp.side_effect=lambda:now
                task=launch(produce)
                self.assertIs(launch(produce),task)
                await until(lambda:"09:12 of 09:30 NY" in ui["desk_status"].value)
                self.assertIsNone(ui["packet"])
                self.assertNotIn("Publication absent",ui["caption"].value)
                caught_up.set()
                await until(lambda:"Publication absent" in ui["caption"].value)
                publish.set()
                await until(lambda:ui["m15_current"] is not None)
                self.assertEqual(len(ui["m15_current"][0]),15)
                original_pair = ui["packet"]
                rows, edges, masses = ui["m15_current"]
                limits = ui["m15_lo"], ui["m15_hi"]
                self.assertEqual(tuple(w.value for w in limits),(edges[0],edges[-1]))
                self.assertTrue(all(w.disabled for w in limits))
                old_table = ui["display_probability_table"]
                tables = []
                ui["display_probability_table"] = tables.append
                try:
                    ui["m15_auto_bounds"].value=False
                    self.assertFalse(any(w.disabled for w in limits))
                    self.assertEqual(tuple(ui["m15_current"][1]),tuple(edges))
                    self.assertEqual(tables,[])
                    ui["details"].selected_index=0
                    self.assertEqual(len(tables),2)
                    self.assertEqual(len(tables[0]),len(edges)+1)
                    self.assertEqual(len(tables[1]),len(rows))
                    ui["m15_pick"].value=1
                    self.assertIn(ui["ny"](rows[1].origin_ms)[:8],ui["issue_card"].value)
                    ui["details"].selected_index=None
                    tables.clear()
                    limits[0].value=float(edges[1])
                    self.assertEqual(ui["m15_current"][1][0],edges[1])
                    self.assertEqual(ui["m15_pick"].value,1)
                    ui["m15_auto_bounds"].value=True
                    self.assertEqual(tuple(ui["m15_current"][1]),tuple(edges))
                    self.assertEqual(tables,[])
                    self.assertIs(ui["packet"],original_pair)
                    ui["m15_latest"].click()
                finally:
                    ui["display_probability_table"] = old_table
                self.assertIn("current batch unconfirmed",ui["desk_status"].value)
                self.assertIn("CONNECTED",ui["desk_status"].value)
                self.assertIn("cutoff age 3000 ms",ui["display_clock"].value)
                self.assertIn("published quote age 3000 ms at display",ui["display_clock"].value)
                self.assertNotIn("synthetic",ui["desk_status"].value.lower())
                self.assertIn("MT5 PROVISIONAL",ui["display_clock"].value)
                self.assertIn("MT5 provisional",ui["activity_detail"].value)
                self.assertEqual(runner.call_count,1)
                from scripts.adaptive_publication import shadow_chart_status
                ack=frame.with_name("VWAP_P9S1.ack")
                parts=text.split("#")
                core=parts[5].split("|")
                fields=["P9ACK1",core[3],core[11],parts[1],*core[4:7],str(now//1000)]
                for index in range(len(fields)):
                    wrong=fields.copy()
                    wrong[index]="0"
                    ack.write_bytes("#".join(wrong).encode("ascii"))
                    self.assertIn("unconfirmed",shadow_chart_status(frame,v,now))
                good="#".join(fields).encode("ascii")
                ack.write_bytes(good)
                await until(lambda:"indicator acknowledged batch" in ui["display_clock"].value)
                self.assertIn("unconfirmed",shadow_chart_status(frame,v,now+3001))
                self.assertIn("unconfirmed",shadow_chart_status(frame,v,now-1))
                ack.write_bytes(good[:-3])
                await until(lambda:"current batch unconfirmed" in ui["display_clock"].value)
                self.assertTrue(ui["chart"].value)
                ack.write_bytes(good)
                ui["horizon"].value=60
                self.assertEqual(len(ui["m15_current"][0]),1)
                self.assertIn("00:01 left",ui["issue_card"].value)
                self.assertIn("Unknown",ui["issue_card"].value)
                self.assertIn("Unknown 31",ui["display_clock"].value)
                original = ui["present"]
                def cross_minute(*args):
                    nonlocal now
                    info = original(*args)
                    now=t+60000
                    ui["present"]=original
                    return info
                ui["present"]=cross_minute
                await until(lambda:now==t+60000 and ui["packet"] is not None
                            and ui["display_ms"]==now and ui["m15_current"] is None)
                self.assertFalse(ui["chart"].value or ui["issue_card"].value)
                self.assertTrue(ui["activity_detail"].value)
                ui["horizon"].value=300
                self.assertEqual(len(ui["m15_current"][0]),4)
                ui["horizon"].value=900
                self.assertEqual(len(ui["m15_current"][0]),14)
                frame.write_bytes(prior.encode("ascii"))
                self.assertIn("unconfirmed",shadow_chart_status(frame,v,now))
                await until(lambda:ui["packet"] is None)
                self.assertFalse(ui["chart"].value or ui["activity_detail"].value)
                frame.write_bytes(text.encode("ascii"))
                await until(lambda:ui["packet"] is not None)
                now=t+65001
                await until(lambda:ui["packet"] is None)
                self.assertFalse(ui["display_clock"].value or ui["chart"].value or ui["issue_card"].value)
                bottom = ui["shutdown_panel"].children
                self.assertIn(ui["desk_status"],bottom)
                self.assertIn(ui["desk_stop"],bottom)
                ui["desk_stop"].click()
                await asyncio.wait_for(task,3)
                self.assertIn("STOPPED",ui["desk_status"].value)
                self.assertIsNone(ui["packet"])
                self.assertTrue(exited.is_set())
                self.assertFalse(ui["desk_start"].disabled)
                # Two individually valid pairs claim different provenance
                # for the same committed batch. Stop the generated worker.
                from src.adaptive_overlay import publication_digest
                now=t+59000
                exited.clear()
                task=launch(produce)
                await until(lambda:ui["packet"] is not None)
                changed=dict(v["shadow_origins"])
                self.assertEqual(changed[str(t)],"Unknown")
                changed[str(t)]="During run"
                conflict=dict(v,shadow_origins=changed)
                conflict["publication_sha256"]=publication_digest(conflict,text)
                write_snapshot(state,conflict)
                await asyncio.wait_for(task,5)
                self.assertTrue(exited.is_set())
                self.assertIn("Publication history conflict",ui["desk_status"].value)
                self.assertIn("ERROR",ui["desk_status"].value)
                self.assertIsNone(ui["packet"])
                self.assertFalse(ui["chart"].value or ui["display_clock"].value)
                now=t+59001
                def broken(*,stop_event):
                    raise RuntimeError("Generated startup failure")
                task=launch(broken)
                await asyncio.wait_for(task,4)
                self.assertIn("ERROR",ui["desk_status"].value)
                self.assertFalse(ui["desk_start"].disabled or ui["chart"].value)
                self.assertIsNone(ui["packet"])
            with patch.dict(os.environ,{"VWAP_RUNTIME_DIR":tmp,"MPLBACKEND":"Agg"}), redirect_stdout(io.StringIO()):
                os.environ.pop("VWAP_INPUT_DIR",None)
                os.environ.pop("VWAP_SHADOW_ACTIVATION",None)
                with patch.object(bridge,"desk_worker") as runner, patch.object(bridge,"now_ms") as stamp:
                    asyncio.run(exercise())

    def test_origin_history_survives_restarts(self):
        from dataclasses import replace
        day = date(2027,1,4)
        c = invented_shadow(day)
        t = SessionClock(day).at(10,0)
        class Tape:
            def candidate(self,p,cut,seq):
                return FeedBatch(cut,tuple(q for q in quotes if p<q.timestamp_ms<=cut),
                                 tuple(b for b in bars if p<b.completion_ms<=cut))
        with tempfile.TemporaryDirectory() as tmp:
            def opened(name="j"):
                return JournalSession(Path(tmp)/name,c,symbol="US100.cash",
                                      source_id="invented",model_id="test")
            with opened("reference") as ref:
                generated_prefix(ref)
                batches=list(ref.iter_batches())
                quotes=[q for b in batches for q in b.quotes]
                bars=[bar for b in batches for bar in b.bars]
                self.assertEqual(set(ref.shadow_origins.values()),{"Unknown"})
                self.assertNotIn("shadow_from_ms",batches[0].encode())
                with self.assertRaises(ValueError):
                    replace(batches[0],synthetic_before_ms=t,shadow_from_ms=t)
                for i in range(4):
                    a=t+i*60000
                    bid=[quotes[-1].bid]+[1000.]*59
                    bars.append(BidBar(a,bid[0],max(bid),min(bid),bid[-1],60))
                    quotes.extend(Quote(a+k*1000,len(quotes),1000.,1000.1) for k in range(1,61))
                    ref.append(Tape().candidate(a,a+60000,0))
                expected=ref.m15_issuances,ref.short_bid_issuances
            with opened() as j:
                for b in batches[:-1]:
                    j.append(b)
                admit=ShadowAdmission(j,Tape(),ShadowPolicy())
                def advance(cut):
                    admit.advance(cut+3000,cut+2000)
                advance(t)
                self.assertEqual(j.shadow_origins[str(t)],"Reconstructed")
                advance(t+60000)
                self.assertEqual(j.shadow_origins[str(t+60000)],"During run")
                first=j.shadow_origins
                first.clear()
                self.assertTrue(j.shadow_origins)
                first=j.shadow_origins
            with opened() as j:
                self.assertEqual(j.shadow_origins,first)
                admit=ShadowAdmission(j,Tape(),ShadowPolicy())
                advance(t+120000)
                advance(t+180000)
                self.assertEqual(j.shadow_origins[str(t+120000)],"Reconstructed")
                self.assertEqual(j.shadow_origins[str(t+180000)],"During run")
                # Poll after a stall. No current issue may be inferred from stale history.
                admit.advance(t+255000,t+254000)
                self.assertEqual(j.shadow_origins[str(t+240000)],"Reconstructed")
                self.assertEqual((j.m15_issuances,j.short_bid_issuances),expected)
                saved=j.shadow_origins
                self.assertEqual(frozen_pair(j)[0]["shadow_origins"],saved)
                digest=j.last_digest
            with opened() as j:
                ShadowAdmission(j,Tape(),ShadowPolicy())
                self.assertEqual((j.shadow_origins,j.last_digest),(saved,digest))
                self.assertEqual(frozen_pair(j)[0]["shadow_origins"],saved)
                self.assertEqual((j.m15_issuances,j.short_bid_issuances),expected)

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