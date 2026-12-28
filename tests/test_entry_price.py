from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.entry_price import states, read_pair
from test_strategy_replay import fixture


class Price(unittest.TestCase):
    def test_prefix(self):
        c,q,_,r = fixture()
        ts = [r.start,r.start+60000]
        a = states(c.session,q,ts)
        changed = (replace(x,bid=x.bid+50,ask=x.ask+50)
                   if x.timestamp_ms>ts[0] else x for x in q)
        b = states(c.session,changed,ts)
        self.assertTrue(a[0]["ready"])
        self.assertEqual(a[0],b[0])
        self.assertNotEqual(a[1]["ret300"],b[1]["ret300"])
        gap = (x for x in q if not ts[0]-30000<x.timestamp_ms<ts[0]-10000)
        self.assertFalse(states(c.session,gap,ts)[0]["ready"])

    def test_missing(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                read_pair(Path(tmp),"a"*64,"fixture",[],None,{},None)
            self.assertEqual(list(Path(tmp).iterdir()),[])