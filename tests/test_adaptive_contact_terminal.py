import unittest
from datetime import date
from pathlib import Path
from src.adaptive_contact_terminal import *
from src.adaptive_clock import SessionClock
from src.adaptive_completed_contacts import CompletedContact,ContactScaleRelease
from src.adaptive_contact_law import ATOMS,RELEASES,load_contact_laws
from src.adaptive_terminal_state import BidOriginFeatures,FINE_ARCHIVE,load_fine_releases
from src.adaptive_seasonality import SeasonalProfile

class ContactTerminal(unittest.TestCase):
    def test_subset(self):
        self.assertEqual(joint_masses(.75,.25),(.25,.5,.25))
        with self.assertRaises(ValueError):
            joint_masses(.1,.2)

    def test_distinct_released_laws(self):
        d=date(2025,7,9); latest=date(2025,7,8)
        p=SeasonalProfile(d,latest,100,"fixture",(1.,)*26,(5.,)*26,(1.,)*20)
        t=SessionClock(d).at(10,0)
        c=CompletedContact(d,"Structural VWAP","Upper green",t-60000,t,1,1,101.,100.,100.,104.,
                1.,True,ContactScaleRelease(d,latest,100,1000,1.,"fixture"),p)
        o=BidOriginFeatures(d,t,5,101.,2.,8.,8.,50.,60.,False,True,p)
        e=load_contact_laws(Path(ATOMS),Path(RELEASES))
        f=load_fine_releases(Path(FINE_ARCHIVE))
        v=issue_contact_terminal(c,o,e,f)
        self.assertEqual(v.joint_status,"ready")
        self.assertEqual(v.fine_status,"ready")
        self.assertAlmostEqual(sum(v.joint_probabilities),1.)
        self.assertAlmostEqual(sum(v.joint_probabilities[1:]),v.recross.probabilities[1])
        self.assertEqual(v.joint_variance.model,"C-SC")
        self.assertEqual(v.fine_variance.model,"Fine direct")
        self.assertEqual(v.fine_law.location,101.)