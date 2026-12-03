"""Tests using synthetic paper on a cardboard-coloured box; no private labels."""
import sys
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_orientation import assess_box_pose
from local_damage_analyzer import evaluate_parcels_three_stage
from engine_v3 import ParcelDetectorEngine


class CleanBoxAnalyzer:
    available = True

    def __init__(self, policy):
        self.policy = policy

    def encode_crops_batch(self, crops, flags):
        return np.zeros((len(crops), 512), dtype=np.float32)

    def score_global_from_emb(self, emb):
        return [{"parcel_kind": "box", "global_normal_score": .97,
                 "global_defect_score": .03,
                 "class_probs": {"box_normal": .97, "box_dent": .02,
                                 "box_tear": .01, "bag_normal": 0, "bag_tear": 0}}
                for _ in emb]

    def score_local_box_from_emb(self, emb):
        return [{"normal_clean_cardboard": .98, "normal_print_or_label": .01,
                 "normal_tape_or_fold": .01, "corner_damage": 0,
                 "dent_damage": 0, "seam_damage": 0, "tear_damage": 0}
                for _ in emb]


class BoxOrientationTests(unittest.TestCase):
    def setUp(self):
        policy_path = Path(__file__).resolve().parents[1] / "config" / "judgment_policy.yaml"
        self.policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        self.cfg = self.policy["box_orientation"]
        self.box = np.full((280, 280, 3), (130, 170, 195), dtype=np.uint8)
        self.mask = np.zeros(self.box.shape[:2], dtype=np.uint8)

    def test_top_label_is_upright(self):
        cv2.rectangle(self.box, (65, 35), (225, 115), (235, 235, 235), -1)
        self.assertEqual(assess_box_pose(self.box, self.mask, self.cfg)[:2], ("UPRIGHT", "top_label"))

    def test_side_label_is_defect_even_when_visible(self):
        cv2.rectangle(self.box, (155, 112), (248, 250), (235, 235, 235), -1)
        self.assertEqual(assess_box_pose(self.box, self.mask, self.cfg)[:2], ("DEFECT", "side_label"))

    def test_missing_top_label_is_defect_but_privacy_mask_is_review(self):
        self.assertEqual(assess_box_pose(self.box, self.mask, self.cfg)[:2], ("DEFECT", "top_label_not_visible"))
        self.mask[40:150, 65:225] = 1
        self.assertEqual(assess_box_pose(self.box, self.mask, self.cfg)[:2], ("REVIEW", "unknown"))

    def test_global_normal_does_not_override_side_label(self):
        cv2.rectangle(self.box, (155, 112), (248, 250), (235, 235, 235), -1)
        result = evaluate_parcels_three_stage(
            self.box, [{"bbox": [0, 0, 280, 280], "class": "parcel"}],
            CleanBoxAnalyzer(self.policy),
        )[0]
        self.assertEqual((result["condition"], result["condition_class"]), ("DEFECT", "box_orientation"))

    def test_camera_inference_uses_the_same_pose_rule(self):
        cv2.rectangle(self.box, (155, 112), (248, 250), (235, 235, 235), -1)

        class Detection:
            xyxy = np.array([[0, 0, 280, 280]], dtype=np.float32)
            cls = 0
            conf = .99

        class Result:
            boxes = [Detection()]
            names = {0: "parcel"}

        class Detector:
            def predict(self, *args, **kwargs):
                return [Result()]

        engine = ParcelDetectorEngine.__new__(ParcelDetectorEngine)
        engine.model = Detector()
        engine.device = "cpu"
        engine._infer_lock = threading.Lock()
        engine._ensure_condition_analyzer = lambda: CleanBoxAnalyzer(self.policy)
        objects, _ = engine.infer_frame(self.box, condition_mode="ai_clip")
        self.assertEqual((objects[0]["condition"], objects[0]["condition_class"]),
                         ("DEFECT", "box_orientation"))


if __name__ == "__main__":
    unittest.main()
