"""Durable complete-feed input journal; never stores revised forecasts."""
from dataclasses import asdict, dataclass
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .adaptive_clock import Quote, BidBar
from .adaptive_coordinator import AdaptiveCoordinator
from .adaptive_m15_view import record_issue, record_short


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class FeedBatch:
    through_ms: int
    quotes: tuple
    bars: tuple
    synthetic_before_ms: int | None = None
    shadow_from_ms: int | None = None

    def __post_init__(self):
        if self.shadow_from_ms is not None and (
                type(self.shadow_from_ms) is not int or self.shadow_from_ms <= 0
                or self.synthetic_before_ms is not None):
            raise ValueError("Invalid provisional origin boundary")

    def encode(self):
        tag = {} if self.synthetic_before_ms is None else {"synthetic_before_ms": self.synthetic_before_ms}
        if self.shadow_from_ms is not None:
            tag["shadow_from_ms"] = self.shadow_from_ms
        return _json({**tag, "through_ms": self.through_ms,
                      "quotes": [asdict(q) for q in self.quotes],
                      "bars": [asdict(b) for b in self.bars]})

    @classmethod
    def decode(cls, encoded):
        v = json.loads(encoded)
        return cls(v["through_ms"], tuple(Quote(**q) for q in v["quotes"]),
                   tuple(BidBar(**b) for b in v["bars"]),
                   v.get("synthetic_before_ms"), v.get("shadow_from_ms"))


class JournalSession:
    """Single canonical owner; atomic commit precedes external publication.

    The feed must independently guarantee each complete prefix. On any write
    or engine failure discard the instance and rebuild from committed inputs.
    """
    def __init__(self, path, calibration, *, symbol, source_id, model_id, age_limit_s=5):
        self.engine = AdaptiveCoordinator(calibration, age_limit_s=age_limit_s)
        self.identity = _json(dict(schema=1, session=calibration.session.isoformat(),
            symbol=symbol, source=source_id, model=model_id, age_limit_s=age_limit_s,
            candidate_id=getattr(calibration,"candidate_id",None)))
        self.failed = False
        self.solid_publications=deque(maxlen=6)
        self._structural_history=[]
        self.activity = {}
        self.activity_context = None
        self.latest_bid_terminal=None
        self.synthetic_origins = {}
        self._provisional = bool(getattr(calibration, "candidate_id", None))
        self._shadow_origins = {}
        self._m15_issuances=[]
        self._short_bid_issuances=[]
        self.ny_open=None
        self.last_id = 0
        self.last_digest = sha256(self.identity.encode()).hexdigest()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=5)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS batches (id INTEGER PRIMARY KEY, payload TEXT NOT NULL, digest TEXT NOT NULL)")
            self.db.execute("INSERT OR IGNORE INTO identity VALUES (1,?)", (self.identity,))
            if self.db.execute("SELECT value FROM identity WHERE id=1").fetchone() != (self.identity,):
                raise ValueError("Journal session/source/model identity differs")
            self.db.commit()
            # Consistent committed prefix, even if another writer is mistakenly open.
            self.db.execute("BEGIN")
            for i, encoded, digest in self.db.execute("SELECT id,payload,digest FROM batches ORDER BY id"):
                if i != self.last_id + 1 or digest != self._digest(encoded):
                    raise ValueError("Corrupt native journal chain")
                b = FeedBatch.decode(encoded)
                self._check_source(b)
                updates=self.engine.advance(b.through_ms, quotes=b.quotes, bars=b.bars)
                self._remember(b,updates)
                self.last_id, self.last_digest = i, digest
            self.db.commit()
        except Exception:
            self.db.close()
            raise

    def _check_source(self, batch):
        if ((self._provisional and batch.synthetic_before_ms is not None)
                or (not self._provisional and batch.shadow_from_ms is not None)):
            raise ValueError("Origin metadata conflicts with journal mode")

    @property
    def shadow_origins(self):
        if self.failed or not self._provisional:
            raise RuntimeError("Expected a valid provisional journal")
        return dict(self._shadow_origins)

    def _remember(self,batch,updates):
        for b in batch.bars:
            if b.open_ms==self.engine.clock.at(9,30):
                self.ny_open=b.open
        for u in updates:
            for p in u.structural:
                if p.model == "RMS15":
                    self.solid_publications.append(p)
                    if p.post_anchor and p.publication_ms < self.engine.events.end:
                        self._structural_history.append(p)
            bundle = u.forecasts
            if bundle is not None:
                for event in bundle.scheduled:
                    ctx = event.origin.price_context
                    if ctx.native_price == "midpoint":
                        self.activity_context = ctx
                        break
                for f in (*bundle.midpoint_variation, *bundle.minute_variation):
                    key = (f.horizon_s, f.model, f.target)
                    if key == (60, "EWMA 1s H60", "future_1s_realized_variation"):
                        self.activity["m1"] = (f, None)
                    elif key == (300, "HAR-RV 5s", "future_1s_realized_variation"):
                        self.activity["m5"] = (f, bundle.recent_mid_300)
                    elif key == (300, "Seasonal", "future_1s_realized_variation"):
                        self.activity["seasonal"] = (f, None)
                    elif key == (900, "Local H15", "future_bid_close_M1_realized_variation"):
                        self.activity["m15"] = (f, bundle.recent_bid_900)
            if u.forecasts is not None and u.forecasts.bid_terminal is not None:
                issue=u.forecasts.bid_terminal
                if batch.synthetic_before_ms is not None:
                    self.synthetic_origins[str(bundle.origin_ms)] = (
                        "Reconstructed" if bundle.origin_ms < batch.synthetic_before_ms else "During replay")
                if self._provisional:
                    origin = bundle.origin_ms
                    boundary = batch.shadow_from_ms
                    self._shadow_origins[str(origin)] = (
                        "Unknown" if boundary is None else
                        "Reconstructed" if origin < boundary else "During run")
                self.latest_bid_terminal=issue.standalone_m15
                self._m15_issuances.extend(record_issue(issue))
                self._short_bid_issuances.extend(record_short(issue))

    def _digest(self, encoded):
        return sha256((self.last_digest + "\n" + encoded).encode()).hexdigest()

    @property
    def structural_history(self):
        """Committed post-anchor M1 publications for this session only."""
        if self.failed:
            raise RuntimeError("Reopen the committed journal before inspecting history")
        return tuple(self._structural_history)

    @property
    def short_bid_issuances(self):
        if self.failed:
            raise RuntimeError("Reopen the committed journal first")
        return tuple(self._short_bid_issuances)

    @property
    def m15_issuances(self):
        return tuple(self._m15_issuances)

    @property
    def watermark(self):
        return self.engine.events.watermark

    def append(self, batch):
        if self.failed:
            raise RuntimeError("Discard failed journal session and recover committed inputs")
        try:
            self._check_source(batch)
            encoded = batch.encode()
            digest = self._digest(encoded)
            self.db.execute("BEGIN IMMEDIATE")
            tail = self.db.execute("SELECT id,digest FROM batches ORDER BY id DESC LIMIT 1").fetchone()
            expected = (self.last_id,self.last_digest) if self.last_id else None
            if tail != expected:
                raise RuntimeError("Journal changed by another writer")
            updates = self.engine.advance(batch.through_ms, quotes=batch.quotes, bars=batch.bars)
            if batch.through_ms == self.engine.events.end and (
                    self.engine.held.cases or self.engine.outcomes.pending):
                raise RuntimeError("Unresolved registry at session end")
            self.db.execute("INSERT INTO batches VALUES (?,?,?)",
                            (self.last_id+1,encoded,digest))
            self.db.commit()
            self.last_id += 1
            self.last_digest = digest
            self._remember(batch,updates)
            return updates
        except BaseException:
            self.failed = True
            self.db.rollback()
            raise

    def iter_batches(self):
        """Committed batches, for read-only source reconciliation."""
        for encoded, in self.db.execute("SELECT payload FROM batches ORDER BY id"):
            yield FeedBatch.decode(encoded)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
