"""Complete-feed watermark scheduling; no estimator mathematics or data loading."""
from dataclasses import dataclass
from itertools import groupby
from numbers import Integral
from .adaptive_clock import BidBar, Quote


@dataclass(frozen=True)
class NativeEvent:
    timestamp_ms: int
    quotes: tuple
    bar: BidBar | None
    inclusive_steps: tuple
    strict_five: bool


class SessionEventClock:
    """Admission contract: every quote group and due completed bar through watermark.

    An adapter may advance only when it has a complete feed prefix, not merely
    wall-clock time. Rejected input does not change the cursor.
    """
    def __init__(self,clock):
        self.clock=clock
        self.watermark=clock.context_ms-1
        self.last_sequence=None
        self.native_end=clock.at(13,59)
        self.end=clock.at(14,0)

    def admit(self,through_ms,*,quotes=(),bars=()):
        if (not isinstance(through_ms,Integral) or
                not self.watermark<through_ms<=self.end):
            raise ValueError("Watermark must strictly advance within the session")
        quotes,bars=tuple(quotes),tuple(bars)
        if any(not isinstance(q,Quote) or not self.watermark<q.timestamp_ms<=through_ms
               or q.timestamp_ms>=self.end for q in quotes):
            raise ValueError("Late/out-of-window quote")
        if (any(b.timestamp_ms<a.timestamp_ms or b.sequence<=a.sequence for a,b in zip(quotes,quotes[1:]))
                or (quotes and self.last_sequence is not None and quotes[0].sequence<=self.last_sequence)):
            raise ValueError("Complete source-ordered observations required")
        start=self.clock.context_ms
        first_bar=max(start+60000,start+((self.watermark-start)//60000+1)*60000)
        expected=tuple(range(first_bar,through_ms+1,60000))
        if (any(not isinstance(b,BidBar) for b in bars)
                or tuple(b.completion_ms for b in bars)!=expected):
            raise ValueError("Missing, repeated or premature completed bar")
        groups={t:tuple(g) for t,g in groupby(quotes,key=lambda q:q.timestamp_ms)}
        completed={b.completion_ms:b for b in bars}
        # Every due native 1s cutoff; 3s/5s selected from the same clock.
        first=max(start, start+((self.watermark-start)//1000+1)*1000)
        grid=range(first,min(through_ms,self.native_end)+1,1000)
        times=sorted(set(groups)|set(completed)|set(grid))
        out=[]
        for t in times:
            elapsed=t-start
            steps=tuple(s for s in (1,3,5) if t<=self.native_end and elapsed%(s*1000)==0)
            out.append(NativeEvent(t,groups.get(t,()),completed.get(t),steps,5 in steps))
        self.watermark=int(through_ms)
        if quotes:
            self.last_sequence=quotes[-1].sequence
        return tuple(out)