import unittest
from scripts.entry_support import observe, shapes
from test_strategy_replay import fixture


class Support(unittest.TestCase):
    def test_clock(self):
        c,q,b,_ = fixture()
        for age in (2,5):
            data = observe(c,q,b,age,8)
            self.assertEqual(data["counts"][0]["scheduled"],8)
            self.assertEqual(sum(x["issued"] for x in data["shapes"]),32)

    def test_shape(self):
        def law(a,b,c):
            return dict(forecast="m5",route="fixture",release="A",status="ready",
                        q05=a,q50=b,q95=c)
        rows = [law(1,2,4),law(10,12,16)]
        self.assertEqual(shapes(rows)[0]["diagnostic"],"flat")
        self.assertEqual(shapes(rows+[law(1,2,3)])[0]["diagnostic"],"inspect")
        self.assertEqual(shapes([law(2,2,2)])[0]["usable"],0)

    def test_resume(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import pandas as pd
        from scripts import entry_support as es, run_adaptive_archive as ar
        dates = pd.DataFrame(dict(session=["2025-05-01","2025-05-02","2025-05-05"],
                                  probe=[True]*3))
        fake = dict(counts=[dict(hour=i,scheduled=n) for i,n in enumerate((30,60,60,60,55),9)],shapes=[],joint=[1]*265)
        def source(d):
            return SimpleNamespace(session=d),[],[],[],[],str(d)
        with TemporaryDirectory() as tmp, patch.object(Path,"home",return_value=Path(tmp)), \
                patch.object(es,"calendar",return_value=dates), \
                patch.object(es,"native_quotes",return_value=()), \
                patch.object(ar,"archive_inputs",side_effect=source), \
                patch.object(ar,"model_id",return_value="stub"), \
                patch.object(ar,"digest",return_value="stub",create=True), \
                patch.object(es,"observe",return_value=fake) as runner:
            a = es.audit()
            self.assertEqual(runner.call_count,6)
            self.assertEqual(a[0].matched.sum(),6*265)
            runner.side_effect = AssertionError
            b = es.audit()
            for x,y in zip(a,b):
                pd.testing.assert_frame_equal(x,y)
            p = next(Path(tmp).rglob("*.json"))
            p.write_text(p.read_text().replace('"seconds": ', '"seconds": 1, "changed": '),
                         encoding="utf8")
            with self.assertRaises(ValueError):
                es.audit()