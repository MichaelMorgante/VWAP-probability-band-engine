import unittest
from src.adaptive_clock import Quote
from src.adaptive_tape import QuoteTape,KEEP_MS

class TapeTests(unittest.TestCase):
    def test_ties_and_retained_predecessor(self):
        t=QuoteTape()
        q=(Quote(0,0,99,100),Quote(1000,1,100,101),
           Quote(1000,2,101,102),Quote(2000,3,102,103))
        t.append(q[:1]); t.append(q[1:3]); t.append(q[3:])
        self.assertEqual(t.last(1000),q[2])
        self.assertEqual(t.last(1000,strict=True),q[0])
        self.assertEqual(t.window(1000,2000,include_end=False),q[1:3])
        self.assertEqual(t.window(1000,2000,include_start=False,predecessor=True),q[2:])
        with self.assertRaises(ValueError): t.window(0,2001)
        t.advance(KEEP_MS+1001)
        self.assertEqual(t.last(1001),q[2])
        with self.assertRaises(ValueError): t.append((Quote(2001,4,104,105),))

if __name__=="__main__": unittest.main()