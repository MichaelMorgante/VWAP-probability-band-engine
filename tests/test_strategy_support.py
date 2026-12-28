from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import strategy_support as ss
from test_strategy_replay import fixture


class Resume(unittest.TestCase):
    def test_resume(self):
        c,q,b,_ = fixture()
        days = c.session, date(2025,6,4)
        data = (c,[x.timestamp_ms for x in q],[x.bid for x in q],
                [x.ask for x in q],b,"fixture")
        with TemporaryDirectory() as tmp, patch.object(ss,"archive_inputs",return_value=data),                 patch.object(ss,"model_id",return_value="fixture"):
            # Reuse identical synthetic clock coordinates for a cache-only test.
            with patch.object(ss,"SessionClock",return_value=ss.SessionClock(c.session)):
                a = ss.validate(days,tmp)
                with patch.object(ss,"reconcile",side_effect=AssertionError):
                    z = ss.validate(days,tmp)
                    for k in a:
                        self.assertTrue(a[k].equals(z[k]))
                    path = next(Path(tmp).glob("*.json"))
                    obj = json.loads(path.read_text())
                    obj["body"]["checks"].pop()
                    path.write_text(json.dumps(obj))
                    with self.assertRaises(ValueError):
                        ss.validate(days,tmp)