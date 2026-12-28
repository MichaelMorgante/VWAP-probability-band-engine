import unittest
import pandas as pd
from scripts.entry_population import origins
from scripts.entry_observability import evaluate


class Forward(unittest.TestCase):
    def test_future(self):
        rows = []
        for day in pd.date_range("2025-02-03",periods=23,freq="B"):
            for i,t in enumerate(origins(day.date())[:6]):
                rows.append(dict(session=str(day.date()),origin=t,age=5,scenario="stress",
                    spread=1.,lag_ms=i,status="unresolved" if i==4 else "resolved"))
        x = pd.DataFrame(rows)
        a = evaluate(x)
        x.loc[x.session==x.session.max(),["spread","status"]] = [100.,"unresolved"]
        b = evaluate(x)
        pd.testing.assert_frame_equal(a.iloc[:-1],b.iloc[:-1])
        self.assertEqual(len(a),3)
        self.assertEqual(a.unknown.sum(),3)
        self.assertNotEqual(a.iloc[-1].child_loss,b.iloc[-1].child_loss)