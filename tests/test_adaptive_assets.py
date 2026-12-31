from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import adaptive_assets as assets


class AssetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.names = assets.release_paths()
        self.loader = self.enterContext(patch.object(assets, "load_calibrations"))
        self.rebuild = self.enterContext(patch.object(assets, "manifest_for"))
        self.manifest = self.root/assets.MANIFEST
        self.frozen = self.package(self.root)
        self.rebuild.return_value = self.frozen

    def package(self, root):
        (root/"src").mkdir(parents=True)
        (root/"src"/"sample.py").write_bytes(b"# fixture\n")
        hashes = {}
        for name in self.names:
            p = root/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fixture "+name.encode())
            hashes[name] = sha256(p.read_bytes()).hexdigest()
        f = dict(schema=1, policy=assets.POLICY, assets=hashes)
        f["candidate_id"] = sha256(assets.canonical(f).encode()).hexdigest()
        (root/assets.MANIFEST).write_text(json.dumps(f), encoding="utf-8")
        return f

    def test_unchanged_identity_and_native_checks(self):
        old = sorted([*self.names, "src/sample.py"])
        expected = sha256("\n".join(
            f"{p}:{sha256((self.root/p).read_bytes()).hexdigest()}" for p in old
        ).encode()).hexdigest()
        mid, candidate, catalogue = assets.inspection_assets(self.root)
        self.assertEqual(mid, expected)
        self.assertEqual(candidate, self.frozen["candidate_id"])
        self.assertIs(catalogue, self.loader.return_value)
        self.rebuild.assert_called_once_with(self.root, catalogue)
        other = self.root/"moved copy"
        self.package(other)
        self.assertEqual(assets.model_id(other), expected)
        (other/"src"/"sample.py").write_bytes(b"# changed\n")
        self.assertNotEqual(assets.model_id(other), expected)
        self.rebuild.return_value = {}
        with self.assertRaisesRegex(ValueError, "Frozen release"):
            assets.inspection_assets(self.root)

    def test_incomplete_packages_fail_before_decode(self):
        target = self.root/next(n for n in self.names if n.endswith(".npz"))
        target.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            assets.inspection_assets(self.root)
        for value, why in ((b"", "Empty"), (b"changed", "differs"),
                           (b"version https://git-lfs.github.com/spec/v1\n", "Git LFS")):
            target.write_bytes(value)
            with self.assertRaisesRegex(ValueError, why):
                assets.inspection_assets(self.root)
        self.loader.assert_not_called()

    def test_invalid_manifests(self):
        for bad in (None, {"schema": 2}, {"assets": {"../other": "x"}},
                    {"candidate_id": "mismatch"}):
            f = None if bad is None else self.frozen | bad
            self.manifest.write_text(json.dumps(f), encoding="utf-8")
            with self.assertRaises(ValueError):
                assets.inspection_assets(self.root)
        self.loader.assert_not_called()


class ZipInventoryTests(unittest.TestCase):
    def test_zip_inventory_never_opens_members(self):
        from zipfile import ZipFile

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"download.zip"
            root = "VWAP project/"
            atoms = "artifacts/model_releases/native_empirical_atoms_2025.npz"
            other = "artifacts/model_releases/common_path_atoms_2025.parquet"
            with ZipFile(path, "w") as z:
                z.writestr(root+"notebooks/live/live_trading.ipynb", "{}")
                z.writestr(root+atoms, "version https://git-lfs.github.com/spec/v1\n")
                z.writestr(root+other, b"x"*2048)
            with patch.object(ZipFile, "open", side_effect=AssertionError):
                report = assets.zip_inventory(path)
            self.assertEqual(report[atoms], "pointer-sized")
            self.assertEqual(report[other], "listed")
            self.assertEqual(report[assets.MANIFEST], "missing")
            self.assertEqual(report["notebooks/live/live_trading.ipynb"], "listed")

    def test_extracted_copy_and_zip_agree_without_reading_payloads(self):
        from zipfile import ZipFile
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"New PC"
            path = Path(tmp)/"test.zip"
            first, second = assets.LFS_FILES
            with ZipFile(path, "w") as package:
                for name in assets.inventory_names():
                    if name == assets.MANIFEST:
                        continue
                    payload = b"version https://git-lfs.github.com/spec/v1" if name == first else b"x"*2048
                    item = root/name
                    item.parent.mkdir(parents=True, exist_ok=True)
                    item.write_bytes(payload)
                    package.writestr("Project/"+name, payload)
            with patch.object(Path, "open", side_effect=AssertionError), patch.object(
                    ZipFile, "open", side_effect=AssertionError):
                report = assets.folder_inventory(root)
                self.assertEqual(report, assets.zip_inventory(path))
            self.assertEqual((report[first], report[second]), ("pointer-sized", "listed"))
            self.assertIn("incomplete (2 flagged)", assets.inventory_summary(report)[1])
            (root/first).write_bytes(b"x"*2048)
            (root/assets.MANIFEST).write_bytes(b"invalid")
            report = assets.folder_inventory(root)
            self.assertIn("integrity unverified", assets.inventory_summary(report)[1])
            (root/second).unlink()
            (root/second).mkdir()
            self.assertEqual(assets.folder_inventory(root)[second], "unusable")
