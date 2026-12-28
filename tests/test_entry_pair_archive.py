from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pandas as pd
from scripts.entry_pair_archive import checkpoint, check, summary
from scripts.entry_pairs import ledger
from test_strategy_replay import fixture


class Archive(unittest.TestCase):
    def test_cache(self):
        _,q,_,r = fixture()
        grid = [r.start,r.start+60000]
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"day.json"
            x = checkpoint(p,{},lambda:list(ledger(q,grid)))
            check(x,grid)
            pd.testing.assert_frame_equal(x,checkpoint(p,{},lambda:self.fail()))
            self.assertEqual(summary(x.assign(session="fixture",record="x")).resolved.sum(),8)
            with self.assertRaises(ValueError):
                check(x.iloc[1:],grid)
            with self.assertRaises(ValueError):
                checkpoint(p,{"new":1},lambda:self.fail())
            p.write_text(p.read_text().replace('"resolved"','"stale"'))
            with self.assertRaises(ValueError):
                checkpoint(p,{},lambda:self.fail())