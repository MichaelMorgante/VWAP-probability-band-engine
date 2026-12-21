"""Reproducible bounded experiments. Only pure view-based policies here."""
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
import json

from src.strategy_entries import signal
from src.strategy_execution import Action
from src.adaptive_executable_risk import QUOTE, STRESS


def motion(v, state, last):
    return signal(v, "MOVE", last)


def crossing(v, state, last):
    return signal(v, "CROSS", last)


POLICIES = {"FLAT": lambda v, s, t: Action.FLAT,
            "LONG": lambda v, s, t: Action.LONG,
            "SHORT": lambda v, s, t: Action.SHORT,
            "MOVE": motion, "CROSS": crossing}
COSTS = {c.name: c for c in (QUOTE, STRESS)}


@dataclass(frozen=True)
class Plan:
    session: str = "2025-06-03"
    start: int = 570
    minutes: int = 12
    age: int = 5
    hold: int = 5
    strategy: str = "CROSS"
    comparator: str = "MOVE"
    stop: int = 0
    target: int = 0
    breakeven: int = 0
    trail: int = 0

    def __post_init__(self):
        if (self.session not in ("2025-06-03", "2025-06-04")
                or any(type(x) is not int for x in (self.start, self.minutes,
                       self.age, self.hold, self.stop, self.target, self.breakeven, self.trail))
                or not 570 <= self.start < self.start+self.minutes <= 824
                or not 1 <= self.hold <= self.minutes <= 15
                or self.age not in (2, 5)
                or min(self.stop, self.target, self.breakeven, self.trail) < 0
                or self.strategy not in POLICIES or self.comparator not in POLICIES
                or self.strategy == self.comparator):
            raise ValueError("Check pilot session, distinct policies, window and risk settings")

    def names(self):
        return tuple(dict.fromkeys(("FLAT", self.comparator, self.strategy)))

    def bind(self, last):
        def wrap(fn):
            def decide(view, state):
                return Action.FLAT if view.t > last else fn(view, state, last)
            return decide
        return {k: wrap(POLICIES[k]) for k in self.names()}

    def configuration(self):
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)

    def run(self, folder=None):
        from scripts.strategy_probe import probe, save
        day = date.fromisoformat(self.session)
        meta, tables = probe(day, start=divmod(self.start, 60),
            close=divmod(self.start+self.minutes, 60), age=self.age,
            hold_s=self.hold*60, names=self.names(), costs=(QUOTE, STRESS),
            stop=self.stop or None, target=self.target or None,
            breakeven=self.breakeven or None, trail=self.trail or None,
            folder=None if folder is None else Path(folder)/self.session, lab=self)
        log = tables["decisions"]
        last = meta["lab"]["last"]
        if (len(log) != self.minutes*len(self.names())*2
                or log.duplicated(["scenario","policy","origin"]).any()
                or log.loc[log.origin > last,"side"].ne(0).any()
                or log.loc[log.policy == "FLAT","side"].ne(0).any()):
            raise ValueError("Decision grid or horizon violation")
        return meta, tables, save(meta, tables)