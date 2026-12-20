import tempfile
import unittest
from datetime import date
from hashlib import sha256
from pathlib import Path
import numpy as np
from src.adaptive_boundary_reach import ReachRelease
from src.adaptive_midpoint_terminal import MidpointRelease
from src.adaptive_empirical_releases import (
    load_empirical_calibrations,reach_key,midpoint_key)


class EmpiricalReleaseTests(unittest.TestCase):
    def test_compact_daily_release_prefix_and_tamper(self):
        d=date(2025,6,30)
        rdate=date(2025,7,1)
        short=np.array([[-1.,0.,-1.],[0.,1.,1.]],dtype="<f8")
        long=np.array([[-2.,1.,0.],[-1.,2.,2.]],dtype="<f8")
        rows={}
        rel=[]
        for h,a in ((300,short),(900,long)):
            rel.append(ReachRelease("Structural",rdate,d,h,1,2,
                sha256(np.sort(a,axis=0).tobytes()).hexdigest(),"fixture",
                (.5,.5),(.5,.5),((.5,)*5,)*2))
            rows[reach_key("Structural",h,d)]=a
        m=MidpointRelease(rdate,30,d,d,1,4,(("EWMA RV",2.),),8.,0.,(-1.,-1.,-1.,1.,1.,1.))
        key=midpoint_key(30,d)
        rows[key]=np.array([-2.,-2.,2.,2.],dtype="<f8")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"atoms.npz"
            np.savez_compressed(p,**rows)
            out=load_empirical_calibrations(p,rel,[m])
            self.assertEqual(len(out.reach),2)
            self.assertEqual(out.midpoint[0].distribution.cdf(1.),1.)
            rows[key]=rows[key]+.1
            np.savez_compressed(p,**rows)
            with self.assertRaises(ValueError):
                load_empirical_calibrations(p,rel,[m])
            rows[key]=np.array([-2.,-2.,2.,2.],dtype="<f8")
            rows[reach_key("Structural",900,d)]=long+0.1
            np.savez_compressed(p,**rows)
            with self.assertRaises(ValueError):
                load_empirical_calibrations(p,rel,[m])