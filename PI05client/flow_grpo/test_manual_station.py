"""Offline checks for a manually reset group. The rig only records its lifecycle."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import rollout
from manual_station import ManualStation
from test_station import P


class ManualGroupTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.events = []
        self.connected = False
        self.rig = SimpleNamespace(connect=self.connect)
        self.station = ManualStation(self.rig)
        self.args = SimpleNamespace(output_dir=self.root, hardware=True, manual_reset=True,
                                    operator_score=True, evaluation=False, task="stack", layout="train-a",
                                    update_after_group=False, url="unused", timeout=1)

    def connect(self, resources):
        self.assertFalse(self.connected)
        self.events.append("connect")
        self.connected = True
        resources.callback(self.disconnect)

    def disconnect(self):
        self.assertTrue(self.connected)
        self.events.append("disconnect")
        self.connected = False

    def play(self, args, hw, rig, report, folder):
        self.assertTrue(self.connected)
        self.events.append("play")
        report["receipts"].append({"video_frame": 0})

    def evidence(self, folder):
        self.assertTrue(self.connected)
        self.events.append("evidence")
        return {"frames": [{"head": f"h{n}.png", "wrist": f"w{n}.png", "gripper_pos": 96.0,
                            "timestamp": float(n)} for n in range(3)]}

    def collect(self, responses, *, snapshot_error=None):
        replies = iter(responses)

        def answer(prompt):
            self.assertFalse(self.connected, f"Operator prompt while rig connected: {prompt}")
            try:
                text = next(replies)
            except StopIteration as exc:
                raise EOFError("operator disconnected") from exc
            self.events.append(text)
            return text

        with (patch.dict(os.environ, XDG_RUNTIME_DIR=str(self.root)), patch("builtins.input", side_effect=answer),
              patch.object(rollout, "play", self.play),
              patch.object(self.station, "capture_evidence", side_effect=snapshot_error or self.evidence),
              patch.object(rollout, "publish"), patch.object(rollout, "rpc", return_value={
                  "source": "hardware", "sampling_mode": "flow_sde", "policy_version": "offline-baseline"}),
              redirect_stdout(io.StringIO())):
            rollout.collect_and_update(self.args, None, self.rig, self.station)

    def reports(self):
        return sorted([json.loads(p.read_text(encoding="utf-8"))
                       for p in self.root.rglob("episode.json")], key=lambda r: r["episode_index"])

    def test_group_confirmations_before_connect_and_after_disconnect(self):
        labels = ["flat", "lower", "upper", "both"]
        self.collect([token for label in labels for token in ("READY", label)] + ["READY"])
        expected = []
        for label in labels:
            expected.extend(["READY", "connect", "play", "evidence", "disconnect", label])
        self.assertEqual(self.events, expected + ["READY"])
        reports = self.reports()
        self.assertEqual([r["reward"] for r in reports], [0, 2, 2, 3])
        for report in reports:
            self.assertEqual(report["status"], "complete")
            self.assertTrue(report["initial_layout"]["verified"])
            self.assertEqual(report["metrics"]["reward"], report["reward"])
            self.assertEqual(report["metrics"]["reward_scheme"], "operator_tower_tier_v1")
            self.assertEqual(report["metrics"]["terminal_frame_count"], len(report["terminal_observation"]["frames"]))
            self.assertEqual(report["initial_layout"]["source"], "operator")
            self.assertNotIn("offsets_mm", report["metrics"])
        self.assertTrue(reports[-1]["final_layout"]["verified"])

    def test_blank_reset_then_eof_never_opens_rig(self):
        with self.assertRaises(RuntimeError):
            self.collect([""])
        self.assertEqual(self.events, [""])
        report, = self.reports()
        self.assertNotEqual(report["status"], "complete")
        self.assertIsNone(report["reward"])
        self.assertEqual(report["receipts"], [])

    def test_snapshot_error_releases_rig_before_group_stops(self):
        with self.assertRaises(RuntimeError):
            self.collect(["READY"], snapshot_error=OSError("snapshot write failed"))
        self.assertEqual(self.events, ["READY", "connect", "play", "disconnect"])
        report, = self.reports()
        self.assertNotEqual(report["status"], "complete")
        self.assertIsNone(report["reward"])
        self.assertFalse(self.connected)

    def test_unobservable_tower_cannot_enter_training_group(self):
        with self.assertRaises(RuntimeError):
            self.collect(["READY", "invalid"])
        report, = self.reports()
        self.assertFalse(report["metrics"]["valid"])
        self.assertIsNone(report["metrics"]["reward"])
        self.assertIsNone(report["reward"])
        self.assertNotEqual(report["status"], "complete")

    def test_eof_on_fourth_reset_denies_fourth_completion(self):
        with self.assertRaises(RuntimeError):
            self.collect(["READY", "none"] * 4)
        reports = self.reports()
        self.assertEqual([r["reward"] for r in reports], [1, 1, 1, None])
        self.assertNotEqual(reports[-1]["status"], "complete")
        self.assertFalse(self.connected)

    def test_camera_score_without_robot_reset_routes_requires_calibration(self):
        profile = self.root / "station.json"
        for commissioned in (False, True):
            with self.subTest(commissioned=commissioned):
                profile.write_text(json.dumps(dict(P, commissioned=commissioned, tag_camera={},
                                                   reset_routes={"L": []})), encoding="utf-8")
                station = ManualStation(self.rig, profile)
                with patch("manual_station.TagCamera"):
                    self.assertEqual(station.ready("L")["ready"], commissioned)
                self.assertEqual(self.events, [])
        with patch.object(station.station, "window", return_value={"reward": 2}) as window:
            self.assertEqual(station.score("L")["reward"], 2)
            window.assert_called_once_with("L")

    def test_terminal_frames_allow_wall_clock_adjustment(self):
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        frames = [dict(timestamp=t, monotonic_ns=i, state=[0, 0, 0, 0, 0, 96], head=rgb, wrist=rgb)
                  for i, t in enumerate([400.0, 384.0, 384.4], start=1)]
        self.rig.capture = iter(frames).__next__
        with patch("manual_station.time.sleep"):
            result = self.station.capture_evidence(self.root)
        self.assertEqual([s["monotonic_ns"] for s in result["frames"]], [1, 2, 3])

    def test_actual_snapshot_writer_saves_both_views_and_gripper(self):
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[0,0] = [120, 36, 202]
        frames = [dict(timestamp=float(t), state=[0, 0, 0, 0, 0, 96], head=rgb, wrist=rgb)
                  for t in (1, 2, 3)]
        self.rig.capture = iter(frames).__next__
        with patch("manual_station.time.sleep"):
            evidence = self.station.capture_evidence(self.root)
        for t, sample in enumerate(evidence["frames"], 1):
            self.assertEqual(sample["timestamp"], t)
            self.assertEqual(sample["gripper_pos"], 96)
            for role in ("head", "wrist"):
                bgr = cv2.imread(str(self.root / sample[role]))
                self.assertEqual(bgr.shape, rgb.shape)
                self.assertEqual(bgr[0,0].tolist(), [202,36,120])
        self.assertEqual(len(list(self.root.glob("*.png"))), 6)
        self.rig.capture = lambda: dict(frames[0], head=rgb[:224, :224])
        with self.assertRaises(ValueError):
            self.station.capture_evidence(self.root)
        for broken in ([frames[0], frames[0]], [dict(frames[0], state=[0]*5 + [float("nan")])]):
            self.rig.capture = iter(broken).__next__
            with self.assertRaises(ValueError), patch("manual_station.time.sleep"):
                self.station.capture_evidence(self.root)

    def test_visual_quality_is_optional_and_never_crosses_tiers(self):
        for label, tier, grade in [("two", 0, 0.25), ("none", 1, 1), ("lower", 2, 2),
                                   ("upper", 2, 2), ("both", 3, 3)]:
            with self.subTest(label=label):
                results = []
                for entry in (label, label + " 0", label + " 0.5", label + " 1"):
                    with patch("builtins.input", return_value=entry), redirect_stdout(io.StringIO()):
                        results.append(self.station.operator_score("train-a", {"frames": []}))
                self.assertEqual([r["tier"] for r in results], [tier]*4)
                self.assertEqual([r["visual_quality"] for r in results], [None, 0, 0.5, 1])
                bonus = 0.24 if label == "two" else 0.49
                for item, expected in zip(results, [grade, grade, grade+bonus/2, grade+bonus]):
                    self.assertAlmostEqual(item["reward"], expected)
                    self.assertNotIn("offsets_mm", item)
                    self.assertEqual(item["source"], "operator")
        entries = ["both nan","lower -1","two 1.1","flat 0.5","held 1","invalid 0","held"]
        with patch("builtins.input", side_effect=entries), redirect_stdout(io.StringIO()):
            held = self.station.operator_score("train-a", {"frames": []})
        self.assertEqual((held["label"], held["reward"], held["visual_quality"]), ("held",0,None))


if __name__ == "__main__":
    unittest.main()
