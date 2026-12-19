import unittest
from datetime import date
from src.adaptive_clock import Quote
from src.adaptive_contacts import BoundaryGeometry
from src.adaptive_boundary_reach import ReachOrigin
from src.adaptive_tape import QuoteTape
from src.adaptive_reach_observation import ReachPublications,observed_reach

class ReachTests(unittest.TestCase):
    def test_moving_publication_fixed_and_tied_attribution(self):
        d=date(2025,7,9); t=100000
        g=BoundaryGeometry(d,t,"Structural",100,1,(97,98,99,101,102,103),None)
        o=ReachOrigin(d,t,g.system,"bid",5,g,100,1,(2,3))
        tape=QuoteTape(); pubs=ReachPublications()
        tape.append((Quote(t,0,100,101),))
        for i in range(1,61):
            p=101 if i==60 else 100
            tape.append((Quote(t+i*1000,i,p,p+1),))
        # Boundary moves to 100 on a publication without a raw crossing.
        pubs.append(BoundaryGeometry(d,t+30000,"Structural",99,1,(96,97,98,100,101,102),None))
        y=observed_reach(tape,pubs,o,60)
        self.assertEqual(y.status,"RESOLVED")
        self.assertEqual(y.fixed,(False,True))
        self.assertEqual(y.moving,(False,True))
        self.assertEqual(y.attribution,("none","publication"))
        self.assertEqual(y.moving_ms[1],t+30000)
        self.assertEqual(y.fixed_ms[1],t+60000)
        self.assertEqual(y.terminal_zone,3) # equality is in lower CDF bin
        tape.advance(t+70000)
        self.assertEqual(observed_reach(tape,pubs,o,70).status,"CENSORED")

if __name__=="__main__": unittest.main()