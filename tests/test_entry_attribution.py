import unittest
import pandas as pd
from scripts.entry_attribution import attribute
from scripts.entry_price_policy import forward


class Attribution(unittest.TestCase):
    def test_full_schema(self):
        x = pd.DataFrame([dict(session=f"s{i:02}",origin=t,block=0,age=5,scenario=c,
            clock=0.31,lag_ms=10,ready=True,eff60=1.,log_rv=1.,status="resolved",
            direction=5.,drag=2.,long_net=3.,short_net=-7.,exit=t+300001)
            for i in range(23) for c in ("quote","stress") for t in (0,300000,360000)])
        x.loc[(x.session=="s22") & (x.origin==360000),"status"]="unresolved"
        z,a=attribute(x,forward(x)[0])
        v=z.query("scenario=='stress' and policy=='volatility'")
        self.assertEqual(v.done.tolist(),[2,2,1])
        self.assertEqual(v.known_cash.tolist(),[6.,6.,3.])
        self.assertTrue(pd.isna(v.net.iloc[-1]))
        self.assertTrue(a.n.eq(2).all())