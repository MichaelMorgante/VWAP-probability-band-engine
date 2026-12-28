"""Unit quote execution on complete millisecond watermarks."""
from dataclasses import dataclass
from enum import IntEnum
from math import isfinite

from .adaptive_execution_labels import TimestampGroup
from .adaptive_executable_risk import ExecutionScenario, QUOTE


class Action(IntEnum):
    SHORT = -1
    FLAT = 0
    LONG = 1


@dataclass(frozen=True)
class Rules:
    start: int
    close: int
    hold: int = 300000
    cap: int = 5000
    cost: ExecutionScenario = QUOTE
    stop: float | None = None
    target: float | None = None
    breakeven: float | None = None
    trail: float | None = None

    def __post_init__(self):
        c = self.cost
        if (any(type(x) is not int for x in
                (self.start, self.close, self.hold, self.cap, c.latency_ms))
                or self.start >= self.close or self.cap not in (2000, 5000)
                or self.hold <= self.cap or not 0 <= c.latency_ms <= self.cap
                or any(not isfinite(x) or x < 0 for x in (c.slippage_per_leg, c.fee))
                or any(x is not None and (not isfinite(x) or x <= 0)
                       for x in (self.stop, self.target, self.breakeven, self.trail))):
            raise ValueError("Invalid execution specification")


class Book:
    """A single position. Unknown inventory blocks all subsequent attempts."""
    def __init__(self, rules):
        self.r = rules
        self.rows = []
        self.equity = []
        self.active = None
        self.last = None
        self.now = -1
        self.cash = 0.
        self.halted = False
        self.decided = False

    def state(self):
        if self.halted:
            return "unknown"
        return "flat" if self.active is None else self.active["status"]

    def decide(self, action):
        t, r = self.now, self.r
        if (self.decided or not isinstance(action, Action)
                or not r.start <= t < r.close):
            raise ValueError("One typed action per in-window origin")
        self.decided = True
        expiry = min(t + r.hold, r.close)
        x = dict(origin=t, side=int(action), expiry=expiry, status=self.state(),
                 entry=None, exit=None, net=None, known=None)
        self.rows.append(x)
        if self.halted:
            status = "blocked_unknown"
        elif self.active is not None:
            status = "overlap"
        elif self.last is None or t - self.last > r.cap:
            status = "stale"
        elif expiry - t <= r.cap:
            status = "too_late"
        elif action == Action.FLAT:
            status = "abstain"
            x["net"] = 0.
        else:
            self.active = x
            x.update(status="pending", arrival=t+r.cost.first_delay_ms,
                     cancel=t+r.cap, floor=None if r.stop is None else -r.stop)
            return
        x.update(status=status, known=t)

    def _finish(self, status, reason, known, net=None):
        x = self.active
        x.update(status=status, reason=reason, known=known, net=net)
        self.halted = status == "unresolved"
        if net is not None:
            self.cash += net
        self.active = None
        self.equity.append((known, None if self.halted else self.cash, 0 if not self.halted else None))

    def _order(self, trigger, why):
        self.active.update(status="liquidating", trigger=trigger, cause=why,
                           exit_arrival=trigger+self.r.cost.first_delay_ms,
                           exit_limit=trigger+self.r.cap)

    def advance(self, t, quotes=()):
        """Consume every complete group, including those without model output."""
        if type(t) is not int or t <= self.now:
            raise ValueError("Watermark must advance")
        g = TimestampGroup.from_quotes(quotes) if quotes else None
        if g and g.timestamp_ms != t:
            raise ValueError("Group time differs")
        last, x, r = self.last, self.active, self.r
        self.now, self.decided = t, False
        if g:
            self.last = t
        if x is None:
            return
        c, d = r.cost, x["side"]
        s = c.slippage_per_leg
        if x["entry"] is None:
            if t > x["cancel"] or t-last > r.cap:
                return self._finish("no_fill", "timeout_or_gap", t, 0.)
            if not g or t < x["arrival"]:
                if t == x["cancel"]:
                    self._finish("no_fill", "timeout", t, 0.)
                return
            px = g.ask_max+s if d == 1 else g.bid_min-s
            x.update(status="open", entry=t, price=px, low=None, high=None)
            # Entry group has no identifiable post-fill path.
            self.equity.append((t, self.cash+d*((g.bid_min if d == 1 else g.ask_max)-px)-s-c.fee, d))
            return
        if t-last > r.cap:
            return self._finish("unresolved", "coverage_gap", t)
        if x["status"] == "open" and t >= x["expiry"]:
            self._order(x["expiry"], "time")
        pending = x["status"] == "liquidating"
        if pending and t > x["exit_limit"]:
            return self._finish("unresolved", "exit_timeout", t)
        if not g:
            if pending and t == x["exit_limit"]:
                self._finish("unresolved", "exit_timeout", t)
            return
        a, b = ((g.bid_min, g.bid_max) if d == 1 else (g.ask_max, g.ask_min))
        lo, hi = d*(a-x["price"]), d*(b-x["price"])
        x["low"] = lo if x["low"] is None else min(lo, x["low"])
        x["high"] = hi if x["high"] is None else max(hi, x["high"])
        mark = lo-s-c.fee
        if pending and t >= x["exit_arrival"]:
            x.update(exit=t, liquidation=a-d*s, held_ms=t-x["entry"],
                     friction=2*s+c.fee)
            return self._finish("resolved", x["cause"], t, mark)
        if not pending:
            stop = x["floor"] is not None and lo <= x["floor"]
            target = r.target is not None and hi >= r.target
            if stop and target:
                return self._finish("unresolved", "dual_touch", t)
            if stop or target:
                self._order(t, "stop" if stop else "target")
            else:
                floors = [x["floor"]]
                if r.breakeven is not None and hi >= r.breakeven:
                    floors.append(s+c.fee)
                if r.trail is not None:
                    floors.append(x["high"]-r.trail)
                x["floor"] = max((v for v in floors if v is not None), default=None)
        self.equity.append((t, self.cash+mark, d))