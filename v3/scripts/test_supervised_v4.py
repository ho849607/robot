"""Unit tests for ParcelVision V4 independent dual-judgment and history integration."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supervised_v4 import SupervisedInspector, combine, label_verdict, overlap_fraction
from engine_v3 import ParcelDetectorEngine, RealtimeStreamController


class _FakeBox:
    def __init__(self, xyxy, cls_id, conf):
        import torch
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.cls = torch.tensor([cls_id], dtype=torch.float32)
        self.conf = torch.tensor([conf], dtype=torch.float32)


class _FakeDetPred:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeProbs:
    def __init__(self, vec):
        import torch
        self.data = torch.tensor(vec, dtype=torch.float32)


class _FakeClsPred:
    def __init__(self, names, vec):
        self.names = names
        self.probs = _FakeProbs(vec)


class SupervisedV4Tests(unittest.TestCase):
    def test_independent_dual_verdict_truth_table(self):
        self.assertEqual(combine("COMPLIANT", "NORMAL"), "NORMAL")
        self.assertEqual(combine("COMPLIANT", "DEFECT"), "DEFECT")
        self.assertEqual(combine("NONCOMPLIANT", "NORMAL"), "DEFECT")
        self.assertEqual(combine("NONCOMPLIANT", "DEFECT"), "DEFECT")
        self.assertEqual(combine("COMPLIANT", "REVIEW"), "REVIEW")
        self.assertEqual(combine("REVIEW", "NORMAL"), "REVIEW")
        self.assertEqual(combine("REVIEW", "REVIEW"), "REVIEW")
        self.assertEqual(combine("REVIEW", "DEFECT"), "DEFECT")
        self.assertEqual(combine("NONCOMPLIANT", "REVIEW"), "DEFECT")

    def test_label_verdict_rules(self):
        self.assertEqual(label_verdict(["label_top"]), ("COMPLIANT", "top_label"))
        self.assertEqual(label_verdict(["label_side"]), ("NONCOMPLIANT", "side_label"))
        self.assertEqual(label_verdict([]), ("REVIEW", "unknown"))
        self.assertEqual(label_verdict(["label_top", "label_side"]), ("REVIEW", "unknown"))

    def test_simultaneous_side_label_and_box_damage_recorded(self):
        insp = SupervisedInspector.__new__(SupervisedInspector)
        import threading
        insp.lock = threading.Lock()
        insp.device = "cpu"
        insp.experimental_analyzer = None

        class FakeDet:
            names = {0: "box", 1: "label_top", 2: "label_side"}
            def predict(self, *args, **kwargs):
                return [_FakeDetPred([
                    _FakeBox([50, 50, 450, 450], 0, 0.94),
                    _FakeBox([120, 200, 320, 400], 2, 0.89),
                ])]

        class FakeBody:
            names = {0: "box_normal", 1: "box_dent", 2: "box_tear", 3: "box_wet"}
            def predict(self, crops, **kwargs):
                return [_FakeClsPred(self.names, [0.03, 0.88, 0.04, 0.05]) for _ in crops]

        insp.detector = FakeDet()
        insp.body = FakeBody()

        frame = np.full((500, 500, 3), 160, dtype=np.uint8)
        objs, _ = insp.inspect(frame, conf=0.30, condition_mode="ai_clip")
        self.assertEqual(len(objs), 1)
        o = objs[0]
        self.assertEqual(o["condition"], "DEFECT")
        self.assertEqual(o["label_status"], "NONCOMPLIANT")
        self.assertEqual(o["appearance_condition"], "DEFECT")
        self.assertEqual(o["appearance_class"], "box_dent")
        self.assertIn("box_dent", o["defect_reasons"])
        self.assertIn("box_orientation", o["defect_reasons"])
        self.assertEqual(o["damage_regions"], [])
        self.assertFalse(o["robot_ready"])

    def test_withheld_normal_when_tear_class_missing(self):
        insp = SupervisedInspector.__new__(SupervisedInspector)
        import threading
        insp.lock = threading.Lock()
        insp.device = "cpu"
        insp.experimental_analyzer = None

        class FakeDet:
            names = {0: "box", 1: "label_top", 2: "label_side"}
            def predict(self, *args, **kwargs):
                return [_FakeDetPred([
                    _FakeBox([50, 50, 450, 450], 0, 0.95),
                    _FakeBox([120, 80, 320, 200], 1, 0.92),
                ])]

        class PartialBody:
            # Missing box_tear -> cannot claim full verified NORMAL
            names = {0: "box_normal", 1: "box_dent", 2: "box_wet"}
            def predict(self, crops, **kwargs):
                return [_FakeClsPred(self.names, [0.95, 0.03, 0.02]) for _ in crops]

        insp.detector = FakeDet()
        insp.body = PartialBody()

        frame = np.full((500, 500, 3), 160, dtype=np.uint8)
        objs, _ = insp.inspect(frame, conf=0.30, condition_mode="ai_clip")
        self.assertEqual(objs[0]["label_status"], "COMPLIANT")
        self.assertEqual(objs[0]["appearance_condition"], "REVIEW")
        self.assertEqual(objs[0]["condition"], "REVIEW")


    def test_clip_advice_never_finalizes_appearance(self):
        import threading
        insp = SupervisedInspector.__new__(SupervisedInspector)
        insp.lock = threading.Lock()
        insp.device = "cpu"
        insp.body = None

        class FakeDet:
            def __init__(self, label):
                self.label = label
            def predict(self, *args, **kwargs):
                return [_FakeDetPred([
                    _FakeBox([50, 50, 450, 450], 0, 0.95),
                    _FakeBox([120, 80, 320, 200], self.label, 0.92),
                ])]

        class FakeClip:
            available = True
            def encode_crops_batch(self, crops, flags):
                return crops
            def score_v4_box_from_emb(self, emb):
                return [{"box_normal": .03, "box_dent": .89,
                         "box_tear": .04, "box_wet": .04} for _ in emb]

        insp.experimental_analyzer = FakeClip()
        frame = np.full((500, 500, 3), 160, dtype=np.uint8)
        insp.detector = FakeDet(1)
        o = insp.inspect(frame, condition_mode="v4_hybrid")[0][0]
        self.assertEqual(o["appearance_condition"], "DEFECT")
        self.assertEqual(o["appearance_final_condition"], "REVIEW")
        self.assertTrue(o["appearance_advisory"])
        self.assertEqual(o["condition"], "REVIEW")
        self.assertEqual(o["defect_reasons"], [])
        self.assertFalse(o["condition_verified"])

        insp.detector = FakeDet(2)
        o = insp.inspect(frame, condition_mode="v4_hybrid")[0][0]
        self.assertEqual(o["condition"], "DEFECT")
        self.assertEqual(o["defect_reasons"], ["box_orientation"])

    def test_untrained_appearance_scores_are_not_zero_percent(self):
        import threading
        insp = SupervisedInspector.__new__(SupervisedInspector)
        insp.lock = threading.Lock()
        insp.device = "cpu"
        insp.body = None
        insp.experimental_analyzer = None
        class FakeDet:
            def predict(self, *args, **kwargs):
                return [_FakeDetPred([
                    _FakeBox([50, 50, 450, 450], 0, .95),
                    _FakeBox([120, 80, 320, 200], 1, .92),
                ])]
        insp.detector = FakeDet()
        o = insp.inspect(np.zeros((500,500,3), dtype=np.uint8), condition_mode="ai_clip")[0][0]
        self.assertIsNone(o["normal_prob"])
        self.assertIsNone(o["defect_prob"])
        self.assertEqual(o["condition"], "REVIEW")
        self.assertFalse(o["condition_verified"])

    def test_box_only_ignores_all_shipping_label_positions(self):
        import threading
        insp = SupervisedInspector.__new__(SupervisedInspector)
        insp.lock = threading.Lock()
        insp.device = "cpu"
        insp.appearance_only = True
        insp.experimental_analyzer = None

        class FakeDet:
            def __init__(self, label):
                self.label = label
            def predict(self, *args, **kwargs):
                if kwargs.get("classes") != [0]:
                    raise AssertionError("Only box class should be requested")
                boxes = [_FakeBox([50, 50, 450, 450], 0, .95)]
                if self.label is not None:
                    boxes.append(_FakeBox([120, 80, 320, 200], self.label, .92))
                return [_FakeDetPred(boxes)]

        class FakeBody:
            names = {0: "box_normal", 1: "box_dent", 2: "box_tear", 3: "box_wet"}
            def __init__(self, vec):
                self.vec = vec
            def predict(self, crops, **kwargs):
                return [_FakeClsPred(self.names, self.vec) for _ in crops]

        frame = np.zeros((500, 500, 3), dtype=np.uint8)
        for label in (None, 1, 2):
            insp.detector = FakeDet(label)
            for probs, status, cls in (
                ([.94,.02,.02,.02], "NORMAL", "box_normal"),
                ([.02,.94,.02,.02], "DEFECT", "box_dent"),
                ([.02,.02,.94,.02], "DEFECT", "box_tear"),
                ([.02,.02,.02,.94], "DEFECT", "box_wet"),
                ([.40,.30,.20,.10], "REVIEW", "REVIEW"),
            ):
                with self.subTest(label=label, status=status, cls=cls):
                    insp.body = FakeBody(probs)
                    obj = insp.inspect(frame)[0][0]
                    self.assertEqual(obj["condition"], status)
                    self.assertEqual(obj["condition_class"], cls)
                    self.assertNotIn("label_status", obj)
                    self.assertNotIn("label_confidence", obj)
                    self.assertEqual(obj["label_regions"], [])
                    self.assertNotIn("box_orientation", obj["defect_reasons"])
                    self.assertFalse(obj["robot_ready"])
                    self.assertFalse(obj["condition_verified"])
            insp.body = None
            obj = insp.inspect(frame)[0][0]
            self.assertEqual(obj["condition"], "REVIEW")
            self.assertIsNone(obj["normal_prob"])

    def test_box_only_binary_classifier(self):
        import threading
        insp = SupervisedInspector.__new__(SupervisedInspector)
        insp.lock = threading.Lock()
        insp.device = "cpu"
        insp.appearance_only = True
        insp.experimental_analyzer = None
        class FakeDet:
            def predict(self, *args, **kwargs):
                return [_FakeDetPred([_FakeBox([50,50,450,450],0,.95)])]
        class FakeBody:
            names = {0:"box_defect",1:"box_normal"}
            def __init__(self, vec):
                self.vec = vec
            def predict(self, crops, **kwargs):
                return [_FakeClsPred(self.names, self.vec) for _ in crops]
        insp.detector = FakeDet()
        frame = np.zeros((500,500,3), dtype=np.uint8)
        for vec,status,cls in (([.05,.95],"NORMAL","box_normal"),
                               ([.95,.05],"DEFECT","box_defect"),
                               ([.51,.49],"REVIEW","REVIEW")):
            insp.body = FakeBody(vec)
            obj = insp.inspect(frame)[0][0]
            self.assertEqual(obj["condition"], status)
            self.assertEqual(obj["condition_class"], cls)
            self.assertFalse(obj["condition_verified"])
            self.assertFalse(obj["robot_ready"])
            self.assertEqual(obj["damage_regions"], [])

    def test_box_only_clip_estimate_is_not_a_final_verdict(self):
        import threading
        insp = SupervisedInspector.__new__(SupervisedInspector)
        insp.lock = threading.Lock()
        insp.device = "cpu"
        insp.appearance_only = True
        insp.body = None
        class FakeDet:
            def predict(self, *args, **kwargs):
                return [_FakeDetPred([_FakeBox([50,50,450,450],0,.95),
                                     _FakeBox([120,80,320,200],2,.92)])]
        class FakeClip:
            available = True
            def encode_crops_batch(self, crops, flags):
                return crops
            def score_v4_box_from_emb(self, emb):
                return [{"box_normal":.03,"box_dent":.89,"box_tear":.04,"box_wet":.04} for _ in emb]
        insp.detector = FakeDet()
        insp.experimental_analyzer = FakeClip()
        obj = insp.inspect(np.zeros((500,500,3), dtype=np.uint8), condition_mode="v4_hybrid")[0][0]
        self.assertEqual(obj["condition"], "REVIEW")
        self.assertEqual(obj["appearance_condition"], "DEFECT")
        self.assertEqual(obj["appearance_class"], "box_dent")
        self.assertTrue(obj["appearance_advisory"])
        self.assertEqual(obj["defect_reasons"], [])
        self.assertEqual(obj["damage_regions"], [])


if __name__ == "__main__":
    unittest.main()
