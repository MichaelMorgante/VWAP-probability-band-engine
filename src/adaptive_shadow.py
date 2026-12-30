"""Provisional source agreement, explicitly not a complete-feed certification."""
from collections import deque
from dataclasses import dataclass, replace
from .adaptive_journal import FeedBatch


@dataclass(frozen=True)
class ShadowPolicy:
    delay_ms: int=3000
    overlap_ms: int=120000
    freshness_ms: int=5000

    def __post_init__(self):
        if not (1000<=self.delay_ms<=60000 and 60000<=self.overlap_ms<=600000
                and 1000<=self.freshness_ms<=5000):
            raise ValueError("Invalid provisional transport settings")

    def target(self,now_ms,newest_ms,end_ms):
        if not 0<=now_ms-newest_ms<=self.freshness_ms:
            raise RuntimeError("Broker quote stale or ahead of UTC clock")
        return min(now_ms-self.delay_ms,newest_ms-1,end_ms)


class ShadowAdmission:
    """Only for a provisional journal; archive admission remains strict."""
    def __init__(self,journal,reader,policy):
        if not getattr(journal.engine.calibration,"candidate_id",None):
            raise ValueError("Provisional candidate required")
        self.journal,self.reader,self.policy=journal,reader,policy
        self.recent=deque()
        self.first_poll_ms = self.last_poll_ms = None
        # Full prefix comparison is mandatory once before resumed issuance.
        previous=journal.engine.clock.context_ms-1
        sequence=0
        def records():
            nonlocal previous,sequence
            for b in journal.iter_batches():
                yield previous,sequence,b
                self.recent.append((previous,sequence,b))
                previous=b.through_ms
                sequence+=len(b.quotes)
                self._trim(previous)
        self._compare(records())
        self.sequence=sequence

    def _trim(self,t):
        while self.recent and self.recent[0][2].through_ms<t-self.policy.overlap_ms:
            self.recent.popleft()

    def _compare(self,records):
        # Coalesce adjacent journal batches into <=60s source requests.
        # This preserves exact ordered rows while avoiding one API round trip
        # per old publication during the overlap check.
        start=seq=end=None
        quotes=[]; bars=[]
        def check():
            if start is not None:
                expected=FeedBatch(end,tuple(quotes),tuple(bars))
                if self.reader.candidate(start,end,seq)!=expected:
                    raise RuntimeError("Previously consumed provisional observations revised")
        for p,i,b in records:
            if start is None or b.through_ms-start>60001:
                check()
                start,seq=p,i
                quotes=[]; bars=[]
            end=b.through_ms
            quotes.extend(b.quotes); bars.extend(b.bars)
        check()

    def _recheck(self):
        self._compare(self.recent)

    def _check_bars(self,b):
        # Compare exact bid OHLC on [open, completion); do not compare tick
        # volume to COPY_TICKS_ALL length (these are not necessarily identical).
        j=self.journal
        for bar in b.bars:
            q=[]
            if j.watermark>=bar.open_ms:
                q.extend(j.engine.tape.window(bar.open_ms,min(j.watermark,bar.completion_ms-1)))
            q.extend(x for x in b.quotes if bar.open_ms<=x.timestamp_ms<bar.completion_ms)
            bid=[x.bid for x in q]
            if not bid or (bid[0],max(bid),min(bid),bid[-1])!=(bar.open,bar.high,bar.low,bar.close):
                raise RuntimeError("Completed M1 bid OHLC inconsistent with provisional tick history")

    def advance(self,now_ms,newest_ms):
        j=self.journal
        target=self.policy.target(now_ms,newest_ms,j.engine.events.end)
        if type(now_ms) is not int or (self.last_poll_ms is not None and now_ms < self.last_poll_ms):
            raise RuntimeError("Provisional poll clock regressed")
        if self.first_poll_ms is None:
            self.first_poll_ms = now_ms
        self.last_poll_ms = now_ms
        if target<j.watermark:
            raise RuntimeError("Provisional source frontier regressed")
        if target==j.watermark:
            return ()
        # Bounded catch-up; no partial timestamp groups and no wall-clock-only progress.
        previous=j.watermark
        through=min(target,previous+60000)
        self._recheck()
        b=self.reader.candidate(previous,through,self.sequence)
        last=b.quotes[-1] if b.quotes else (
            j.engine.tape.last(previous) if j.engine.tape.watermark is not None else None)
        if through!=j.engine.events.end and (last is None or through-last.timestamp_ms>self.policy.freshness_ms):
            raise RuntimeError("No fresh native quote at provisional batch frontier")
        self._check_bars(b)
        if b.synthetic_before_ms is not None or b.shadow_from_ms is not None:
            raise ValueError("Observation reader cannot assign forecast provenance")
        # Only classify origins. Keep the raw source and all engine clocks unchanged.
        # A restart opens a new observation window. A stalled poll can also backfill.
        boundary = max(self.first_poll_ms, now_ms-self.policy.delay_ms-self.policy.freshness_ms)
        updates=j.append(replace(b, shadow_from_ms=boundary))
        self.recent.append((previous,self.sequence,b))
        self.sequence+=len(b.quotes)
        self._trim(through)
        return updates