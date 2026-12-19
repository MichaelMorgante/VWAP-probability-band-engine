import unittest
from dataclasses import replace
from src.adaptive_clock import Quote,GridSample
from src.adaptive_contacts import RawBoundaryContact
from src.adaptive_tape import QuoteTape
from src.adaptive_held_session import HeldSession
from src.adaptive_held_release import load_held_releases,GHOST_HELD_ARCHIVE
import test_adaptive_held_risk as fixtures

class HeldSessionTests(unittest.TestCase):
    def test_intrasecond_landmarks_and_immutable_resolution(self):
        h,q,o=fixtures.HeldRiskTests().make()
        tape=QuoteTape()
        for v in q[-601:]: tape.append((v,))
        t=o.origin_ms+123
        last=q[-1]; x=Quote(t,last.sequence+1,last.bid,last.ask)
        tape.append((x,))
        sess=HeldSession(h.clock,tape,load_held_releases(GHOST_HELD_ARCHIVE,"ghost"),())
        c=RawBoundaryContact(o.session,t,x.sequence,o.geometry,6,1,x.midpoint,
                             last.midpoint,x.ask-x.bid,5,1,.5,True)
        origin,=sess.start((c,),h,h,t)
        self.assertEqual(sess.next_due,t+5000)
        issued=[]
        for j in range(1,61):
            k=o.origin_ms+j*1000
            v=Quote(k,x.sequence+j,last.bid,last.ask)
            tape.append((v,)); sess.observe_group((v,))
            h.update(GridSample(o.session,k,1,v,True))
            if j in (5,15,60):
                at=k+123; tape.advance(at)
                geo=replace(o.geometry,publication_ms=k)
                f,y=sess.due(at,h,h,{"ghost":geo})
                issued.extend(f)
                if j<60:
                    self.assertEqual(len(f),12)
                    self.assertTrue(all(a.risk.as_of_ms==at and a.status=="ready" for a in f))
                else:
                    self.assertEqual(len(y),4)
                    self.assertTrue(all(a.risk.status=="NEITHER" and len(a.forecasts)==6 for a in y))
        self.assertIsNone(sess.next_due)
        self.assertFalse(sess.cases)
        self.assertTrue(all(f.risk.status=="AT_RISK" for f in issued))
        self.assertEqual(origin.expiry_ms,t+60000)

if __name__=="__main__": unittest.main()