import unittest
from datetime import date
from types import SimpleNamespace

import numpy as np
from src.adaptive_clock import SessionClock,Quote,GridSample
from src.adaptive_geometry import LocalPublication
from src.adaptive_midpoint_terminal import (
    PARAMETERS,MidpointRelease,MidpointAtoms,load_midpoint_releases,issue_midpoint_terminal)


class MidpointTerminalTests(unittest.TestCase):
    def setup_origin(self,d,age=5,missing=None):
        clock=SessionClock(d)
        t=clock.context_ms+7200000
        q=Quote(t,1,100.,102.)
        s=GridSample(d,t,1,q,True,age_limit_s=age)
        local=LocalPublication(d,t,"m60_H60_5s",1,101.,100.,2.,t,1,age)
        rv={"Past-level persistence":4.,"EWMA 1s H60":9.,"HAR-RV 5s":16.}
        if missing:
            rv.pop(missing)
        v=SimpleNamespace(clock=clock,age_limit_s=age,
            five=SimpleNamespace(samples=[s],price=lambda x:x.midpoint),
            issue=lambda t,h:tuple(SimpleNamespace(model=k,status="ready",expected_rv=x)
                                    for k,x in rv.items()))
        return v,local,t

    def test_archive_chronology_and_300_control(self):
        r=load_midpoint_releases(PARAMETERS)
        self.assertEqual(len(r),25)
        v,g,t=self.setup_origin(date(2025,4,3))
        a=issue_midpoint_terminal(v,g,t,30,r)
        self.assertEqual(a[4].status,"ready")
        self.assertEqual(a[5].status,"atoms_unavailable")
        self.assertAlmostEqual(a[4].law.scale,3*1.0338339696337915)
        self.assertEqual(a[4].law.location,101.)
        self.assertTrue(all(not f.ready for f in issue_midpoint_terminal(v,g,t,60,r)))
        v,g,t=self.setup_origin(date(2025,7,9),missing="HAR-RV 5s")
        self.assertTrue(all(not f.ready for f in issue_midpoint_terminal(v,g,t,60,r)))
        v,g,t=self.setup_origin(date(2025,7,9),age=2)
        a=issue_midpoint_terminal(v,g,t,300,r)
        self.assertTrue(all(f.ready for f in a))
        self.assertTrue(all("Student" not in f.model and "empirical" not in f.model for f in a))
        self.assertEqual(a[2].law.scale,4.)
        v,g,t=self.setup_origin(date(2026,1,5))
        self.assertTrue(all(not f.ready for f in issue_midpoint_terminal(v,g,t,30,r)))

    def test_empirical_atom_semantics(self):
        v,g,t=self.setup_origin(date(2025,7,9))
        x=np.array([-1.,-1.,1.,1.])
        r=MidpointRelease(date(2025,7,1),30,date(2025,2,3),date(2025,6,30),80,4,
                          (("Persistence",1.),("Residual RMS",1.),("EWMA RV",1.)),8.,0.,(-1.,-1.,-1.,1.,1.,1.))
        atoms=MidpointAtoms(r,x)
        law=issue_midpoint_terminal(v,g,t,30,[r],[atoms])[-1].law
        self.assertEqual(law.cdf(98.),.5)
        self.assertEqual(law.cdf_left(98.),0.)
        with self.assertRaises(ValueError):
            MidpointAtoms(r,x+.1)
        with self.assertRaises(ValueError):
            atoms.sample.setflags(write=True)