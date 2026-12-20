"""Bounded shared source tape; raw ordering is never inferred from prices."""
from bisect import bisect_left,bisect_right
from itertools import groupby
from .adaptive_clock import Quote

# 900s maximum path, plus the contact candle and a strict predecessor.
KEEP_MS=960_000

class QuoteTape:
    def __init__(self):
        self.quotes=[]
        self.times=[]
        self.head=0
        self.watermark=None

    def append(self,group):
        q=tuple(group)
        if (not q or any(not isinstance(x,Quote) or x.timestamp_ms!=q[0].timestamp_ms for x in q)
                or any(b.sequence<=a.sequence for a,b in zip(q,q[1:]))
                or (self.quotes and q[0].sequence<=self.quotes[-1].sequence)
                or (self.watermark is not None and q[0].timestamp_ms<=self.watermark)):
            raise ValueError("Complete source-ordered group required")
        self.quotes.extend(q)
        self.times.extend(x.timestamp_ms for x in q)
        self.advance(q[0].timestamp_ms)

    def advance(self,t):
        if self.watermark is not None and t<self.watermark:
            raise ValueError("Tape cannot move backwards")
        self.watermark=t
        # Retain the last STRICT predecessor plus all observations from the
        # inclusive lower bound; preserve full groups inside retained support.
        self.head=max(self.head,bisect_left(self.times,t-KEEP_MS,lo=self.head)-1)
        if self.head>=4096 and self.head*2>=len(self.times):
            del self.times[:self.head]
            del self.quotes[:self.head]
            self.head=0

    def window(self,start,end,*,include_start=True,include_end=True,predecessor=False):
        if (self.watermark is None or not self.watermark-KEEP_MS<=start<=end<=self.watermark):
            raise ValueError("Requested tape window not causally retained")
        left=(bisect_left if include_start else bisect_right)(self.times,start,lo=self.head)
        right=(bisect_right if include_end else bisect_left)(self.times,end,lo=self.head)
        if predecessor:
            left=max(self.head,left-1)
        return tuple(self.quotes[left:right])

    def last(self,t,*,strict=False):
        if self.watermark is None or not self.watermark-KEEP_MS<=t<=self.watermark:
            raise ValueError("Requested quote not causally retained")
        j=(bisect_left if strict else bisect_right)(self.times,t,lo=self.head)-1
        return self.quotes[j] if j>=self.head else None


def quote_groups(quotes):
    for _,g in groupby(quotes,key=lambda q:q.timestamp_ms):
        yield tuple(g)