import threading
import unittest
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from public_damage_v4 import PublicDamageInspector


class FakeBox:
    def __init__(self, xyxy, cls, conf):
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.cls = torch.tensor([cls], dtype=torch.float32)
        self.conf = torch.tensor([conf], dtype=torch.float32)


class PublicDamageTests(unittest.TestCase):
    def inspect(self, boxes, mode="ai_clip", evidence=None, crop=None):
        inspector = PublicDamageInspector.__new__(PublicDamageInspector)
        inspector.device = "cpu"
        inspector.lock = threading.Lock()
        inspector._reference_evidence = lambda frame, box: evidence
        inspector._crop_evidence = lambda frame, box, label: crop

        class FakeDetector:
            def predict(self, *args, **kwargs):
                return [type("Result", (), {"names": {0:"Damaged", 1:"Normal"}, "boxes": boxes})()]

        inspector.detector = FakeDetector()
        return inspector.inspect(np.zeros((500, 500, 3), dtype=np.uint8), condition_mode=mode)[0]

    def test_damage_and_normal_ignore_label_location(self):
        objects = self.inspect([FakeBox([50,50,450,450],0,.91),FakeBox([60,60,440,440],1,.50)])
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0]["condition"], "DEFECT")
        self.assertEqual(objects[0]["condition_class"], "box_defect")
        self.assertEqual(objects[0]["label_regions"], [])
        self.assertIsNone(objects[0]["defect_prob"])
        self.assertFalse(objects[0]["robot_ready"])
        self.assertEqual(self.inspect([FakeBox([50,50,450,450],1,.92)])[0]["condition"], "NORMAL")

    def test_low_confidence_and_conservative_mode_hold(self):
        self.assertEqual(self.inspect([FakeBox([50,50,450,450],1,.70)])[0]["condition"], "REVIEW")
        self.assertEqual(self.inspect([FakeBox([50,50,450,450],0,.92)],"unverified_only")[0]["condition"], "REVIEW")
        self.assertEqual(self.inspect([]), [])

    def test_borderline_normal_requires_independent_agreement_and_no_damage_conflict(self):
        normal = FakeBox([50, 50, 450, 450], 1, .77)
        yes = {"reference_similarity": .953, "independent_normal_score": .943, "reference_count": 21}
        no = {"reference_similarity": .951, "independent_normal_score": .80, "reference_count": 21}
        self.assertEqual(self.inspect([normal], evidence=yes)[0]["condition"], "NORMAL")
        self.assertEqual(self.inspect([normal], evidence=no)[0]["condition"], "REVIEW")
        self.assertEqual(self.inspect([normal], mode="unverified_only", evidence=yes)[0]["condition"], "REVIEW")
        overlapping_damage = FakeBox([55, 55, 440, 440], 0, .40)
        self.assertEqual(self.inspect([normal, overlapping_damage], evidence=yes)[0]["condition"], "REVIEW")
        self.assertEqual(self.inspect([FakeBox([50, 50, 450, 450], 0, .93)], evidence=yes)[0]["condition"], "DEFECT")

    def test_borderline_damaged_requires_independent_visible_damage_evidence(self):
        torn = FakeBox([50, 50, 450, 450], 0, .754)
        evidence = {"reference_similarity": .80, "independent_normal_score": .013}
        self.assertEqual(self.inspect([torn], evidence=evidence)[0]["condition"], "DEFECT")
        self.assertEqual(self.inspect([torn])[0]["condition"], "REVIEW")
        possible_false_alarm = {"reference_similarity": .957, "independent_normal_score": .76}
        self.assertEqual(self.inspect([torn], evidence=possible_false_alarm)[0]["condition"], "REVIEW")

    def test_unusual_normal_shape_needs_crop_and_visual_agreement(self):
        candidate = FakeBox([50, 50, 450, 450], 1, .595)
        crop = {"class": "normal", "confidence": .85, "conflicting_class": False}
        evidence = {"reference_similarity": .87, "independent_normal_score": .88}
        self.assertEqual(self.inspect([candidate], evidence=evidence, crop=crop)[0]["condition"], "NORMAL")
        self.assertEqual(self.inspect([candidate], evidence=evidence)[0]["condition"], "REVIEW")
        conflicting_crop = {"class": "normal", "confidence": .85, "conflicting_class": True}
        self.assertEqual(self.inspect([candidate], evidence=evidence, crop=conflicting_crop)[0]["condition"], "REVIEW")
        misleading_clip = {"reference_similarity": .87, "independent_normal_score": .12}
        self.assertEqual(self.inspect([candidate], evidence=misleading_clip, crop=crop)[0]["condition"], "REVIEW")


if __name__ == "__main__":
    unittest.main()
