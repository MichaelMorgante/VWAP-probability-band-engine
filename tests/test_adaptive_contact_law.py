import unittest
from datetime import date
from pathlib import Path
import numpy as np
from src.adaptive_contact_law import *

class ContactLaws(unittest.TestCase):
    def test_archive(self):
        laws=load_contact_laws(Path(ATOMS),Path(RELEASES))
        self.assertEqual(len(laws),56)
        for r in laws:
            small,large=r.projection(60),r.projection(900)
            self.assertAlmostEqual(sum(small),1)
            self.assertAlmostEqual(sum(large),1)
            self.assertTrue(all(a<=b+1e-12 for a,b in zip(small[1:],large[1:])))
            self.assertEqual(len(r.atoms),16 if r.family=="recross" else 46)
        r=next(r for r in laws if r.effective==date(2025,6,2) and r.system=="Structural VWAP"
                and r.family=="recross" and r.operator=="ordered")
        self.assertEqual(r.training_paths,1023)