import unittest
from datetime import date
from pathlib import Path

from src.adaptive_geometry import LocalPublication
from src.adaptive_occupancy import ARCHIVE, GAUSSIAN, load_occupancy_releases, occupancy_at


class OccupancyTests(unittest.TestCase):
    def test_earlier_only_release_and_fallback(self):
        releases = load_occupancy_releases(Path(ARCHIVE))
        self.assertEqual(len(releases), 9)
        def local(d, width=2):
            return LocalPublication(date.fromisoformat(d),0,"m60_H60_5s",1,100,100,width)
        a = occupancy_at(local("2025-04-02"), releases)
        self.assertEqual(a.status, "raw_gaussian_fallback")
        self.assertEqual(a.levels, tuple(100+2*x for x in GAUSSIAN))
        b = occupancy_at(local("2025-04-03"), releases)
        self.assertEqual(b.status, "empirical_descriptive")
        self.assertEqual(b.release.effective, date(2025,4,3))
        self.assertEqual(b, occupancy_at(local("2025-04-03"), releases[:1]))
        self.assertNotEqual(b.levels[0]+b.levels[-1], 200)
        self.assertIsNone(occupancy_at(local("2025-04-03",None), releases).levels)


if __name__ == "__main__":
    unittest.main()