import unittest,json,numpy as np
from scipy.special import softmax
from src.adaptive_held_release import *
from src.adaptive_event_model import frozen_table

class HeldReleaseTests(unittest.TestCase):
    def test_actual_frozen_formula(self):
        for track,path,sha,count in (("ghost",GHOST_HELD_ARCHIVE,GHOST_HELD_SHA,72),
                                       ("structural",SOLID_HELD_ARCHIVE,SOLID_HELD_SHA,36)):
            r=load_held_releases(path,track)
            self.assertEqual(len(r),count)
            f=frozen_table(path,sha)
            for release in r:
                a=f.loc[f.side.eq(release.side)&f.scenario.eq(release.scenario)
                       &f.release.eq(release.effective.isoformat())]
                if track=="ghost":
                    a=a.loc[a.delay_ms.eq(release.delay_ms)]
                for name,fit in release.fits:
                    raw=json.loads(a.loc[a.model.eq(name),"parameters"].iloc[0])
                    x=np.asarray(fit.centre)+.17*np.asarray(fit.scale)
                    expected=(np.exp(raw["logp"]) if name=="Pooled" else
                              softmax(.17*np.ones(len(x))@np.asarray(raw["beta"])+raw["intercept"]))
                    np.testing.assert_allclose(fit.probabilities(x),expected,atol=1e-12,rtol=0)