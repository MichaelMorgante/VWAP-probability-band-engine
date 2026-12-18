import unittest
from datetime import date
from types import SimpleNamespace
from src.adaptive_calibration import CalibrationCatalogue
from src.adaptive_empirical_releases import EmpiricalCalibrations


class CalibrationPolicyTests(unittest.TestCase):
    def test_shared_effective_releases_and_domain(self):
        d=date(2025,7,9)
        old=SimpleNamespace(effective=date(2025,7,1),latest_training_session=date(2025,6,30))
        future=SimpleNamespace(effective=date(2025,8,1),latest_training_session=date(2025,7,31))
        objects=(old,future)
        a,b=SimpleNamespace(release=old),SimpleNamespace(release=future)
        profile=object()
        scale=object()
        c=CalibrationCatalogue(
            {d:profile},{d:scale},objects,objects,objects,objects,objects,objects,
            objects,objects,EmpiricalCalibrations((a,b),(a,b),"fixture"),
            objects,objects,objects,objects,objects,objects)
        s=c.for_session(d)
        self.assertIs(s.profile,profile)
        self.assertIs(s.contact_scale,scale)
        self.assertIs(s.common_path[0],old)
        self.assertIs(s.reach_marginals[0],a)
        self.assertEqual(s.midpoint_atoms,(a,))
        self.assertEqual(s.raw_competing,(old,))
        for d0 in (date(2025,7,10),date(2026,1,5)):
            out=c.for_session(d0)
            self.assertIsNone(out.profile)
            self.assertIsNone(out.contact_scale)
            self.assertEqual(out.occupancy,())
            self.assertEqual(out.reach_marginals,())
            self.assertEqual(out.fine,())
            self.assertEqual(out.held_ghost,())
        with self.assertRaises(TypeError):
            c.profiles[d]=None