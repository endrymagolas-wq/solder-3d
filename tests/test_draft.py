import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solder
from astra_cad import Rejected, compile_plan, transform, validate
from OCP.gp import gp_Pnt


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((ROOT / "example/proposal.json").read_text())
        self.key = self.plan["task"]

    def test_wrong_job(self):
        with self.assertRaises(Rejected):
            validate(self.plan, "wrong", 5, 64)

    def test_unseen_view(self):
        self.plan["parts"][0]["views"] = [6]
        with self.assertRaises(Rejected):
            validate(self.plan, self.key, 5, 64)

    def test_intersecting_bores(self):
        self.plan["parts"][0]["holes"].append([1, 1, 3])
        with self.assertRaises(Rejected):
            validate(self.plan, self.key, 5, 64)

    def test_rotation_then_translation(self):
        pose = dict(rotation=[90, 0, 90], center=[10, 20, 30])
        point = gp_Pnt(0, 0, 1).Transformed(transform(pose, 0))
        self.assertLess(point.Distance(gp_Pnt(11, 20, 30)), 1e-8)

    def test_missing_view(self):
        self.plan.update(decision="need_views", parts=[], missing=["Show the base"])
        with tempfile.TemporaryDirectory() as tmp:
            report = compile_plan(self.plan, self.key, 5, None, Path(tmp))
            self.assertIsNone(report["glb"])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_relative_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = compile_plan(self.plan, self.key, 5, None, Path(tmp))
            self.assertAlmostEqual(max(report["extent"]), 100)
            self.assertIsNone(report["step"])
            self.assertFalse(report["verified"])

    def test_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "packet"
            args = SimpleNamespace(folder=out, photos=[ROOT / "example/views/01.jpg"], mm=64)
            solder.prepare(args)
            task = json.loads((out / "task.json").read_text())
            self.assertIn(task["id"], (out / "prompt.txt").read_text(encoding="utf8"))
            self.assertEqual(task["views"], 1)
            self.assertTrue((out / "01.jpg").is_file())
            with self.assertRaises(FileExistsError):
                solder.prepare(args)


if __name__ == "__main__":
    unittest.main()
