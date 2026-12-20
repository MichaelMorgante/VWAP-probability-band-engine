"""Native historical replay adapter for the same operational coordinator."""
from numbers import Integral
from .adaptive_coordinator import AdaptiveCoordinator
from .adaptive_clock import Quote,BidBar

class _OrderedSource:
    def __init__(self,source,stamp):
        self.iterator=iter(source)
        self.stamp=stamp
        self.next=next(self.iterator,None)
    def through(self,t):
        out=[]
        while self.next is not None and self.stamp(self.next)<=t:
            out.append(self.next)
            self.next=next(self.iterator,None)
        return tuple(out)

class AdaptiveReplay:
    """Single forward-only native replay; complete archive prefix is a caller contract.

    The adapter consumes only observations through each feed watermark. The
    one buffered future row is used solely to close a batch, not to issue a
    forecast. No alternate estimators, no automatic order placement.
    """
    def __init__(self,calibration,quotes,bars,*,age_limit_s=5):
        if calibration.session.year!=2025 or getattr(calibration,"candidate_id",None) is not None:
            raise ValueError("Strict historical replay is restricted to admitted 2025 sessions")
        self.engine=AdaptiveCoordinator(calibration,age_limit_s=age_limit_s)
        self.quotes=_OrderedSource(quotes,lambda q:q.timestamp_ms)
        self.bars=_OrderedSource(bars,lambda b:b.completion_ms)

    def run(self,through_ms=None,*,batch_ms=60000):
        clock=self.engine.clock
        end=self.engine.events.end
        t=end if through_ms is None else through_ms
        if not self.engine.events.watermark<t<=end or not isinstance(batch_ms,int) or batch_ms<=0:
            raise ValueError("Invalid replay watermark or batch size")
        while self.engine.events.watermark<t:
            watermark=min(t,self.engine.events.watermark+batch_ms)
            q=self.quotes.through(watermark)
            b=self.bars.through(watermark)
            yield from self.engine.advance(watermark,quotes=q,bars=b)
        if t==end:
            if self.engine.held.cases or self.engine.outcomes.pending:
                raise RuntimeError("Session ended with unresolved registry lifecycle")
            if self.quotes.next is not None or self.bars.next is not None:
                raise ValueError("Input must contain only the admitted native session")

def native_quotes(ms,bid,ask):
    """Original source row order, including equal timestamps."""
    if not len(ms)==len(bid)==len(ask):
        raise ValueError("Native arrays have inconsistent lengths")
    for i,(t,b,a) in enumerate(zip(ms,bid,ask)):
        if not isinstance(t,Integral):
            raise ValueError("Native millisecond timestamps must be integers")
        yield Quote(int(t),i,float(b),float(a))

def native_bars(frame):
    """Exact validated UTC DatetimeIndex M1 opens, no resampling or filling."""
    if frame.index.tz is None or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Native chronological timezone-aware minute opens required")
    for r in frame.itertuples():
        if r.Index.value%1000000:
            raise ValueError("Exact millisecond bar open required")
        yield BidBar(r.Index.value//1000000,float(r.open),float(r.high),float(r.low),
                     float(r.close),float(r.tick_volume))