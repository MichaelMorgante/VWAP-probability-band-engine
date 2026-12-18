import unittest
import numpy as np
from scipy.special import softmax
from src.adaptive_event_model import conditional_direction
from src.adaptive_scheduled_release import *

class ScheduledReleaseTests(unittest.TestCase):
    def test_both_archives(self):
        for native,path,digest in (("midpoint",GHOST_ARCHIVE,GHOST_SHA),("bid",SOLID_ARCHIVE,SOLID_SHA)):
            rs=load_scheduled_releases(path,native)
            self.assertEqual(len(rs),9)
            f=frozen_table(path,digest)
            for r in rs:
                for name,fit in r.models:
                    x=np.asarray(fit.centre)+.25*np.asarray(fit.scale)
                    p=fit.probabilities(x)
                    a=f.loc[f.refit_date.eq(r.effective.isoformat())&f.model.eq(name)]
                    b=a.pivot(index="feature",columns="category",values="value").loc[["intercept",*fit.features]].to_numpy()
                    expected=softmax(np.log(r.pooled)+np.r_[0.,np.r_[1.,np.full(len(x),.25)]@b])
                    np.testing.assert_allclose(p,expected,atol=1e-12,rtol=0)
                    self.assertAlmostEqual(sum(conditional_direction(p)),1.)
        self.assertIsNone(conditional_direction((1.,0.,0.)))