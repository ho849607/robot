"""Smoke test for unconfirmed, box-only review crops."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


class LocalReviewTest(unittest.TestCase):
    def test_annotated_label_does_not_set_condition_or_hide_pixels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "택배박스사진"
            labels = root / "labels_box_top_side"
            images.mkdir()
            labels.mkdir()
            Image.new("RGB", (100, 100), "white").save(images / "IMG_0001.jpg")
            (labels / "IMG_0001.txt").write_text(
                "0 0.5 0.5 1 1\n1 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
            out = root / "review"
            script = Path(__file__).with_name("prepare_local_box_review.py")
            subprocess.run([sys.executable, str(script), "--drive-dir", str(root),
                            "--out", str(out)], check=True, capture_output=True, text=True)
            with (out / "local_review.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["class"], rows[0]["confirmed"]), ("", "no"))
            with Image.open(out / rows[0]["image"]) as crop:
                self.assertEqual(crop.size, (100, 100))
                self.assertEqual(crop.getpixel((50, 50)), crop.getpixel((10, 10)))


if __name__ == "__main__":
    unittest.main()
