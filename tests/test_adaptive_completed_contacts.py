import unittest
from src.adaptive_completed_contacts import EpisodeArm

class CompletedContacts(unittest.TestCase):
    def test_directional_rearm(self):
        a=EpisodeArm()
        self.assertFalse(a.update(1,True,True,False))
        self.assertFalse(a.update(1,True,False,True))
        self.assertFalse(a.update(1,True,False,False))
        self.assertTrue(a.update(1,True,True,False))
        self.assertFalse(a.update(1,True,True,False))
        a.update(1,True,False,True)
        self.assertFalse(a.update(-1,True,True,False))
        a.update(-1,True,False,True)
        a.update(0,False,False,False)
        self.assertFalse(a.update(-1,True,True,False))