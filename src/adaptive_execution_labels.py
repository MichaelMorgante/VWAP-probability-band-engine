"""Observed executable fixed-expiry labels; no broker orders or future issuance inputs."""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

from .adaptive_executable_risk import RiskIssue


@dataclass(frozen=True)
class TimestampGroup:
    timestamp_ms: int
    bid_min: float
    bid_max: float
    ask_min: float
    ask_max: float

    def __post_init__(self):
        if (not isinstance(self.timestamp_ms,Integral) or not all(isfinite(v) and v>0 for v in
                    (self.bid_min,self.bid_max,self.ask_min,self.ask_max))
                or not self.bid_min<=self.bid_max<=self.ask_max
                or not self.bid_min<=self.ask_min<=self.ask_max):
            raise ValueError("Invalid timestamp-atomic quote extrema")

    @classmethod
    def from_quotes(cls,quotes):
        q=tuple(quotes)
        if (not q or any(x.timestamp_ms!=q[0].timestamp_ms for x in q)
                or any(b.sequence<=a.sequence for a,b in zip(q,q[1:]))):
            raise ValueError("One complete ordered timestamp group required")
        return cls(q[0].timestamp_ms,min(x.bid for x in q),max(x.bid for x in q),
                   min(x.ask for x in q),max(x.ask for x in q))


@dataclass(frozen=True)
class ExecutionOutcome:
    key: tuple
    maturity_ms: int
    status: str
    entry_ms: int | None
    exit_ms: int | None
    long_net: float | None
    short_net: float | None
    long_recovery: float | None=None
    short_recovery: float | None=None

    target="observed_native_executable_fixed_expiry_payoff"

    def payoff(self,side):
        if side not in ("long","short"):
            raise ValueError("Unsupported payoff side")
        return self.long_net if side=="long" else self.short_net


class ExecutionAttempt:
    """One hypothetical unit entry with fixed expiry; bounded online label state.

    observe() receives closed groups strictly after decision. advance() receives
    a complete feed watermark. A transport interruption is NOT a complete watermark.
    """
    def __init__(self,issue):
        if not isinstance(issue,RiskIssue) or not issue.ready:
            raise ValueError("Only an issued risk forecast can have an outcome")
        self.issue=issue
        self.cap=1000*issue.context.age_limit_s
        self.origin=issue.context.origin_ms
        self.expiry=issue.expiry_ms
        self.maturity=issue.maturity_ms
        self.lag=issue.scenario.first_delay_ms
        self.last_group_ms=issue.context.quote.timestamp_ms
        self.watermark_ms=self.origin
        self.broken=not 0<=self.origin-self.last_group_ms<=self.cap
        self.entry=None
        self.exit=None
        self.entry_failed=self.broken
        self.result=None

    def observe(self,group):
        if not isinstance(group,TimestampGroup):
            raise TypeError("Closed timestamp group required")
        t=group.timestamp_ms
        if self.result is not None or not self.watermark_ms<t<=self.maturity or t<=self.last_group_ms:
            raise ValueError("Late, repeated or out-of-window execution group")
        if t-self.last_group_ms>self.cap:
            self.broken=True
        self.last_group_ms=t
        if self.entry is None and not self.entry_failed and t>=self.origin+self.lag:
            if t>self.origin+self.cap or self.broken:
                self.entry_failed=True
            else:
                self.entry=group
        if self.entry is not None and self.exit is None and t>=self.expiry+self.lag:
            self.exit=(group,not self.broken)

    def _payoffs(self,exit_group):
        scenario=self.issue.scenario
        s,f=scenario.slippage_per_leg,scenario.fee
        le=self.entry.ask_max+s; se=self.entry.bid_min-s
        lx=exit_group.bid_min-s; sx=exit_group.ask_max+s
        return lx-le-f,se-sx-f

    def advance(self,watermark_ms):
        if (not isinstance(watermark_ms,Integral) or watermark_ms<self.watermark_ms
                or watermark_ms<self.last_group_ms):
            raise ValueError("Watermark precedes processed state")
        if self.result is not None:
            return self.result
        self.watermark_ms=watermark_ms
        if watermark_ms<self.maturity:
            return None
        key=self.issue.key
        if self.entry is None:
            out=ExecutionOutcome(key,self.maturity,"NO_FILL",None,None,None,None)
        elif self.exit is None:
            out=ExecutionOutcome(key,self.maturity,"UNRESOLVED",self.entry.timestamp_ms,None,None,None)
        else:
            group,continuous=self.exit
            a,b=self._payoffs(group)
            if continuous:
                out=ExecutionOutcome(key,self.maturity,"RESOLVED",self.entry.timestamp_ms,
                                     group.timestamp_ms,a,b)
            else:
                # Recovery is a diagnostic, NEVER substituted for a supported label.
                out=ExecutionOutcome(key,self.maturity,"UNRESOLVED",self.entry.timestamp_ms,
                                     None,None,None,a,b)
        self.result=out
        return out