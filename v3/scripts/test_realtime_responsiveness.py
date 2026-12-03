"""Camera responsiveness tests with fake capture/inference, no weights or webcam."""
import sys
import threading
import time
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_v3 import RealtimeStreamController


class FakeCapture:
    def __init__(self):
        self.count = 0
        self.released = False

    def read(self):
        time.sleep(0.015)
        self.count += 1
        return True, np.full((120, 160, 3), self.count % 250, dtype=np.uint8)

    def release(self):
        self.released = True


class SlowEngine:
    model_status = {"state": "LOADED"}

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.fail = False
        self.samples = []

    def infer_frame(self, frame, **kwargs):
        self.samples.append(int(frame[0, 0, 0]))
        self.entered.set()
        if not self.release.wait(5):
            raise RuntimeError("TEST_TIMEOUT")
        if self.fail:
            raise RuntimeError("TEST_FAILURE")
        return [], 500.0

    def render_frame(self, frame, *args, **kwargs):
        return frame.copy()


class RealtimeTests(unittest.TestCase):
    def setUp(self):
        self.engine = SlowEngine()
        self.ctrl = RealtimeStreamController(self.engine)
        self.cap = FakeCapture()
        self.ctrl._open_capture = lambda spec: (self.cap, np.zeros((120, 160, 3), dtype=np.uint8), False)
        self.addCleanup(self.cleanup_controller)

    def cleanup_controller(self):
        self.engine.release.set()
        self.ctrl.stop()

    def wait_for(self, check, timeout=4.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if check():
                return
            time.sleep(0.02)
        self.fail("condition not reached before deadline")

    def test_preview_continues_while_inference_is_blocked(self):
        self.ctrl.start()
        self.assertTrue(self.engine.entered.wait(3))
        self.wait_for(lambda: self.ctrl.get_payload()["metrics"].get("preview_frames", 0) >= 4)
        self.assertEqual(self.ctrl.get_payload()["metrics"]["frames_processed"], 0)
        self.assertEqual(self.ctrl.get_payload()["objects"], [])
        self.engine.release.set()
        self.wait_for(lambda: len(self.engine.samples) >= 2)
        self.assertGreater(self.engine.samples[1] - self.engine.samples[0], 1)
        self.wait_for(lambda: self.ctrl.get_payload()["analysis_state"] == "RESULT")

    def test_scene_change_suppresses_previous_inspection(self):
        previous = np.full((90, 160), 100, dtype=np.uint8)
        current = previous.copy()
        self.assertTrue(self.ctrl._scene_matches(current, previous, [(30, 20, 80, 70)]))
        current[25:45, 35:55] = 150
        self.assertFalse(self.ctrl._scene_matches(current, previous, [(30, 20, 80, 70)]))

    def test_live_review_keeps_exact_verdict_and_deduplicates(self):
        frame = np.full((120, 160, 3), 150, dtype=np.uint8)
        obj = {"object_id": 0, "bbox": [10, 10, 100, 100], "condition": "DEFECT",
               "condition_class": "box_dent", "defect_prob": 0.83,
               "decision_reasons": ["dent"], "defect_reasons": ["box_dent"]}
        for _ in range(2):
            records = self.ctrl._collect_live_review(frame, [obj])
            with self.ctrl._lock:
                self.ctrl._publish_live_review_locked(records)
        live = self.ctrl.get_live_review()
        self.assertEqual(len(live["records"]), 1)
        self.assertEqual(live["records"][0]["condition"], "DEFECT")
        self.assertEqual(live["records"][0]["defect_prob"], 0.83)
        self.assertEqual(live["records"][0]["decision_reasons"], ["dent"])
        self.assertTrue(live["records"][0]["image_b64"])
        self.assertIsNone(self.ctrl.get_live_review(live["revision"])["records"])
        changed = {**obj, "condition": "REVIEW", "condition_class": "box_normal", "defect_reasons": []}
        with self.ctrl._lock:
            self.ctrl._publish_live_review_locked(self.ctrl._collect_live_review(frame, [changed]))
            self.assertEqual(len(self.ctrl._live_review), 1)
            # Simulate passing the duplicate cooldown without sleeping.
            old = self.ctrl._live_review_signatures[0]
            self.ctrl._live_review_signatures[0] = (old[0], old[1], old[2] - 2.0)
            self.ctrl._publish_live_review_locked(self.ctrl._collect_live_review(frame, [changed]))
        self.assertEqual(len(self.ctrl.get_live_review()["records"]), 2)
        self.assertEqual(self.ctrl.get_live_review()["records"][0]["condition"], "REVIEW")

    def test_pause_discards_inflight_result(self):
        self.ctrl.start()
        self.assertTrue(self.engine.entered.wait(3))
        paused = self.ctrl.pause()
        self.assertEqual(paused["stream_state"], "PAUSED")
        self.engine.release.set()
        self.wait_for(lambda: not self.ctrl._analysis_gate.locked())
        p = self.ctrl.get_payload()
        self.assertEqual(p["analysis_state"], "PAUSED")
        self.assertEqual(p["metrics"]["frames_processed"], 0)
        self.assertEqual(p["objects"], [])

    def test_inference_exception_keeps_preview_running(self):
        self.engine.fail = True
        self.engine.release.set()
        self.ctrl.start()
        self.wait_for(lambda: self.ctrl.get_payload()["analysis_state"] == "ERROR")
        self.wait_for(lambda: self.ctrl.get_payload()["metrics"].get("preview_frames", 0) >= 4)
        p = self.ctrl.get_payload()
        self.assertEqual(p["stream_state"], "RUNNING")
        self.assertEqual(p["objects"], [])
        self.assertIn("TEST_FAILURE", p["metrics"]["analysis_error"])


if __name__ == "__main__":
    unittest.main()
