import unittest
from datetime import date
from src.adaptive_clock import SessionClock, Quote
from src.adaptive_contacts import BoundaryGeometry, RawContactState

class RawContacts(unittest.TestCase):
    def test_prior_visible_tie_and_cooldown(self):
        clock=SessionClock(date(2025,7,9))
        t=clock.at(9,30)
        x=RawContactState(clock,"Structural")
        def pub(at,level):
            x.publish(BoundaryGeometry(clock.session,at,"Structural",level,1.,
                       (level-3,level-2,level-1,level,level+1,level+2),None))
        seq=0
        def q(dt,*p):
            nonlocal seq
            group=[]
            for v in p:
                seq+=1
                group.append(Quote(t+dt,seq,v,v+.5))
            return x.observe_group(group)
        q(0,99.5); pub(t,100)
        a=q(1000,100)
        self.assertEqual([(c.level_index,c.approach) for c in a],[(3,1)])
        self.assertFalse(q(2000,99.5)) # departure equality
        self.assertFalse(q(3000,100.5,99.5)) # tied
        self.assertFalse(q(4000,100.5)) # previous ambiguous
        self.assertFalse(q(5000,99.5)) # cooldown
        for dt in range(6000,31000,1000):
            q(dt,99.5)
        self.assertTrue(q(31000,100.5))
        self.assertFalse(q(40000,99.5)) # gap
        self.assertTrue(q(41000,100.5)) # new run
        q(60000,99.5)
        pub(t+60000,99)
        self.assertEqual(x.geometry.publication_ms,t+60000)

    def test_local_gap_invalidates_old_geometry(self):
        clock=SessionClock(date(2025,7,9)); t=clock.at(9,30)
        x=RawContactState(clock,"Local Gaussian")
        x.observe_group([Quote(t,0,99,100)])
        x.publish(BoundaryGeometry(clock.session,t,x.system,100,1,
                        (97,98,99,101,102,103),1,None,5))
        x.publish(BoundaryGeometry(clock.session,t+5000,x.system,100,1,
                        (97,98,99,101,102,103),1,None,5))
        self.assertFalse(x.observe_group([Quote(t+6000,1,101,102)]))
        self.assertFalse(x.ready_at(t+6000))