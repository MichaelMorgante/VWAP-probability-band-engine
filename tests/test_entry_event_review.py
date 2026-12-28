from tempfile import TemporaryDirectory
from pathlib import Path
import json
import unittest
import pandas as pd
import numpy as np
from scripts.strategy_support import digest
from scripts.entry_event_review import read_day,review,interaction
from scripts.entry_contact_accounts import score_family


class Review(unittest.TestCase):
    def test_paired(self):
        x=pd.DataFrame(dict(session="s",origin=[0,5000],inNow=1,toward=-1,
            align=[1,0],reside=[0,1],joint=0,flat=0))
        p=pd.DataFrame([dict(session="s",origin=t,age=5,status="resolved",
            entry=t+250,exit=t+60250,long_net=v,short_net=-v-2.,scenario=c)
            for t,v in [(0,5.),(5000,2.)] for c in ["quote","stress"]])
        arms=["inNow","toward","align","reside","joint"]
        b,d=score_family(x,p,arms,[("toward","inNow")])
        self.assertTrue(d.drag.eq(0).all() and d.delta.eq(-12).all())
        r=review(x,p,arms)
        self.assertTrue(r.loc[r.policy.eq("toward"),"held_s"].eq(60).all())
        self.assertTrue(interaction(b,x).delta.eq(-2).all())
        b.loc[b.policy.eq("reside"),"points"]=np.nan
        self.assertTrue(interaction(b,x).delta.isna().all())

    def test_read_only(self):
        cfg=dict(day="d",grid="g",times=[1],hold=60000,age=5)
        body=dict(config=cfg,rows=[dict(origin=1,scenario=c,age=5,status="resolved")
                                   for c in ["quote","stress"]])
        counts={(c,"resolved"):1 for c in ["quote","stress"]}
        with TemporaryDirectory() as t:
            f=Path(t)/(digest(cfg)+".json")
            f.write_text(json.dumps(dict(body=body,checksum=digest(body))))
            self.assertEqual(len(read_day(f,"d","g",counts)),2)
            with self.assertRaises(ValueError):
                read_day(f,"d","wrong",counts)
            f.write_text(f.read_text().replace("resolved","no_fill"))
            with self.assertRaises(ValueError):
                read_day(f,"d","g",counts)