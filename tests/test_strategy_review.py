import unittest
import matplotlib.pyplot as plt
import pandas as pd
from scripts.strategy_review import chart, inspect_at


class Review(unittest.TestCase):
    def test_visibility(self):
        meta = dict(rules=dict(start=60000,close=120000,cap=5000))
        key = dict(policy="LONG",scenario="quote")
        row = dict(**key,origin=60000,side=1,entry=60100,price=101.,
                   trigger=90000,exit=90100,liquidation=102.,known=90100,status="resolved")
        g = dict(t=60000,centre=100.,price=101.,l1=99.,l2=98.,l3=97.,
                 u1=101.,u2=102.,u3=103.)
        data = dict(decisions=pd.DataFrame([row]),
            equity=pd.DataFrame([dict(**key,t=60000,points=0.),dict(**key,t=90100,points=1.)]),
            geometry=pd.DataFrame([dict(g,model="RMS15"),dict(g,model="m60_H60_5s"),
                dict(g,model="m60_H60_5s",t=65000,l1=None)]),
            forecasts=pd.DataFrame({"t":[60000,120000]}),
            candles=pd.DataFrame([dict(t=60000,open=100.,close=101.,low=99.,high=102.)]))
        args = meta,data,"LONG","quote"
        e,geo,bars,laws,eq = inspect_at(*args,60000)
        self.assertEqual(e.event.tolist(),["intent"])
        self.assertEqual((len(geo),len(bars),len(laws),len(eq)),(2,1,1,1))
        self.assertEqual(inspect_at(*args,60100)[0].event.tolist(),["intent","fill"])
        fig, events, _ = chart(*args,125000)
        self.assertEqual(events.event.tolist(),["intent","fill","trigger","exit","resolved"])
        fig.canvas.draw()
        plt.close(fig)