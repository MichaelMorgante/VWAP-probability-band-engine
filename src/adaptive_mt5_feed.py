"""Read-only MT5 candidate input. Agreement is not a source watermark."""
from datetime import date
from .adaptive_clock import SessionClock, Quote, BidBar
from .adaptive_journal import FeedBatch


class MT5HistoryReader:
    """Existing broker-offset convention, exact millisecond filtering.

    No calls to symbol_info_tick, no wall-clock inferred completeness, no
    trading calls. Only admitted archive sessions or explicitly enabled prospective shadow sessions.
    """
    def __init__(self, mt5, calibration, symbol, *, offset_minutes, provisional=False):
        archive=(type(calibration.session) is date and calibration.session.year==2025
                 and calibration.status=="profile_available" and not provisional)
        shadow=(type(calibration.session) is date and calibration.session.year>=2027
                and calibration.status=="prospective_shadow_unvalidated" and provisional
                and bool(getattr(calibration,"candidate_id",None)))
        if not (archive or shadow) or calibration.profile is None:
            raise ValueError("No authorised archive calibration/session")
        if type(offset_minutes) is not int or abs(offset_minutes)>14*60 or offset_minutes%15:
            raise ValueError("Verified broker timestamp offset required")
        self.mt5 = mt5
        self.clock = SessionClock(calibration.session)
        self.symbol = symbol
        self.offset_ms = 60000*offset_minutes

    def _read(self, previous_ms, through_ms, first_sequence):
        lo, hi = previous_ms+1, min(through_ms,self.clock.at(14,0)-1)
        raw = self.mt5.copy_ticks_range(self.symbol,(lo+self.offset_ms)//1000,
            (hi+self.offset_ms+999)//1000,self.mt5.COPY_TICKS_ALL) if lo<=hi else ()
        if raw is None:
            raise RuntimeError("MT5 tick request failed")
        q = []
        for row in raw:
            t = int(row["time_msc"])-self.offset_ms
            if lo <= t <= hi:
                q.append(Quote(t,first_sequence+len(q),float(row["bid"]),float(row["ask"])))
        if any(a.timestamp_ms>b.timestamp_ms for a,b in zip(q,q[1:])):
            raise ValueError("MT5 tick source order differs")
        start=self.clock.context_ms
        first=max(start+60000,start+((previous_ms-start)//60000+1)*60000)
        expected=tuple(range(first,through_ms+1,60000))
        bars=[]
        if expected:
            r=self.mt5.copy_rates_range(self.symbol,self.mt5.TIMEFRAME_M1,
                (expected[0]-60000+self.offset_ms)//1000,
                (expected[-1]-60000+self.offset_ms)//1000)
            if r is None:
                raise RuntimeError("MT5 bar request failed")
            for row in r:
                bars.append(BidBar(int(row["time"])*1000-self.offset_ms,
                    float(row["open"]),float(row["high"]),float(row["low"]),
                    float(row["close"]),float(row["tick_volume"])))
            if tuple(b.completion_ms for b in bars)!=expected:
                raise ValueError("Missing or unexpected completed M1 bar")
        return FeedBatch(through_ms,tuple(q),tuple(bars))

    def candidate(self, previous_ms, through_ms, first_sequence):
        """Two independent reads, exact equality, no deduplication of ties.

        Returns a candidate, NOT authorisation to advance the coordinator.
        Caller must independently establish a complete closed source prefix.
        """
        if not (type(previous_ms) is type(through_ms) is type(first_sequence) is int
                and first_sequence>=0 and self.clock.context_ms-1<=previous_ms<through_ms<=self.clock.at(14,0)
                and through_ms-previous_ms<=60001):
            raise ValueError("Bounded admitted session request required")
        a=self._read(previous_ms,through_ms,first_sequence)
        b=self._read(previous_ms,through_ms,first_sequence)
        if a!=b:
            raise RuntimeError("MT5 history changed between reads")
        return a

    def reconcile(self, batches):
        """Check every committed bounded batch against the exact same source.

        Required before restarting from a broker journal. Changes fail closed;
        never repair an issued forecast by inserting late rows.
        """
        previous=self.clock.context_ms-1
        sequence=0
        for old in batches:
            if self.candidate(previous,old.through_ms,sequence)!=old:
                raise RuntimeError("Committed MT5 history differs")
            previous=old.through_ms
            sequence+=len(old.quotes)