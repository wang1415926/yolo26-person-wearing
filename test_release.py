# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
"""Offline checks. Run with python -m unittest -v from the project root."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageChops

from export import export

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "examples"


class ReleaseTests(unittest.TestCase):
    def test_checkpoint_manifest(self):
        from export import sha
        info = json.loads((ROOT / "models.json").read_text())
        digests = (ROOT / "SHA256SUMS").read_text().splitlines()
        for key in ("person", "wearing"):
            spec = info[key]
            path = ROOT / "weights" / spec["file"]
            self.assertIn(spec["sha256"] + "  weights/" + spec["file"], digests)
            if path.exists():
                self.assertEqual(path.stat().st_size, spec["bytes"])
                self.assertEqual(sha(path), spec["sha256"])

    def test_tables(self):
        result = subprocess.check_output([sys.executable, str(ROOT / "benchmarks/score.py")], text=True)
        self.assertEqual(result, (ROOT / "benchmarks/anime.csv").read_text())

    def test_input_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "differs"):
                export(SAMPLES / "plaza.png", SAMPLES / "person/predictions.json", Path(tmp))

    def test_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            for profile, image, ids in (("baseline", "crossing", [0, 1, 2]),
                                        ("person", "crossing", [0, 1]),
                                        ("wearing", "plaza", [0, 1, 2])):
                dest = Path(tmp) / profile
                record = SAMPLES / profile / "predictions.json"
                data = json.loads(record.read_text())
                export(SAMPLES / (image + ".png"), record, dest, profile == "person")
                if profile == "person":
                    self.assertEqual(json.loads((dest / "person-indices.json").read_text()), ids)
                    self.assertFalse((dest / "person-002.png").exists())
                for name in data["classes"]:
                    union = Image.new("L", tuple(data["size"]))
                    for i in ids:
                        item = data["detections"][i]
                        if item["class"] != name:
                            continue
                        with Image.open(record.parent / item["mask"]) as mask:
                            with Image.open(dest / f"{name}-{i:03d}.png") as layer:
                                self.assertEqual(layer.getchannel("A").tobytes(), mask.tobytes())
                            union = ImageChops.lighter(union, mask)
                    with Image.open(dest / f"{name}-union.png") as actual:
                        self.assertEqual(actual.tobytes(), union.tobytes())


if __name__ == "__main__":
    unittest.main()
