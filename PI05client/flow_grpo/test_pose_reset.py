import unittest
from unittest.mock import Mock, patch

import numpy as np

from pose_reset import (_operate, _Follower, _Simulator, CALIBRATION_ID, JOINTS, MOTORS,
                        PERIOD, SPEED, PoseCancelled, perform_pose)


class PoseResetTests(unittest.TestCase):
    def setUp(self):
        self.start = [0, -45, 52, 60, -25, 82]
        self.goal = [4, -52, 71, 58, -9, 17]
        self.rig = _Simulator(self.start, None)
        self.rig.hold = Mock()
        self.rig.release = Mock()
        self.sent = []
        self.rig.on_position = self.sent.append

    def restore(self, **overrides):
        args = dict(target=self.goal, expected_calibration=self.rig.fingerprint,
                    cancelled=lambda: False, pause=lambda _: None)
        return _operate(self.rig, "restore", **(args | overrides))

    def test_record_never_enables_torque_or_writes(self):
        result = _operate(self.rig, "record", None, None, lambda: False, lambda _: None)
        self.assertEqual(result["position"], self.start)
        self.assertEqual(result["calibration_id"], CALIBRATION_ID)
        self.assertEqual(result["joint_names"][-1], "gripper.pos")
        self.rig.hold.assert_not_called()
        self.rig.release.assert_not_called()
        self.assertFalse(self.sent)

    def test_check_release_reads_only_the_torque_flags(self):
        from contextlib import nullcontext
        rig = Mock(fingerprint="fixture")
        rig.torque_off.return_value = True
        with patch("pose_reset._hardware", return_value=nullcontext(rig)):
            result = perform_pose("check_release", client_root=None, source="hardware")
        self.assertTrue(result["verified"] and result["released"])
        self.assertNotIn("position", result)
        rig.torque_off.assert_called_once()
        self.assertEqual(len(rig.method_calls), 1)
        rig.torque_off.return_value = False
        with patch("pose_reset._hardware", return_value=nullcontext(rig)), self.assertRaisesRegex(RuntimeError, "扭矩"):
            perform_pose("check_release", client_root=None, source="hardware")
        self.assertEqual(len(rig.method_calls), 2)

    def test_record_rejects_motion(self):
        with self.assertRaisesRegex(RuntimeError, "仍在移动"):
            _operate(self.rig, "record", None, None, lambda: False,
                     lambda _: self.rig.state.__setitem__(0, 20.))
        self.rig.hold.assert_not_called()

    def test_multiaxis_feedback_with_separate_rate_limits(self):
        result = self.restore()
        np.testing.assert_allclose(result["position"], self.goal)
        changes = np.diff([self.start, *self.sent], axis=0)
        self.assertTrue(np.all(np.abs(changes) <= SPEED * PERIOD + 1e-10))
        self.assertEqual(len(self.sent), result["steps"])
        self.assertGreater(result["steps"], 50)
        self.assertTrue(result["released"] and result["verified"])
        self.rig.release.assert_called_once()

    def test_bad_targets_or_changed_calibration_never_apply_torque(self):
        for target in ([float("nan")] * 6, [0] * 5, [0] * 5 + [-1], [0] * 5 + [101]):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.restore(target=target)
        with self.assertRaisesRegex(ValueError, "标定"):
            self.restore(expected_calibration="obsolete")
        self.rig.hold.assert_not_called()
        self.assertFalse(self.sent)

    def test_stopped_midway_releases_and_keeps_latest_state(self):
        with self.assertRaises(PoseCancelled):
            self.restore(cancelled=lambda: len(self.sent) >= 3)
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(self.rig.read().tolist(), self.sent[-1])
        self.assertNotEqual(self.sent[-1], self.goal)
        self.rig.release.assert_called_once()

    def test_bad_feedback_tracking_timeout_and_startup_fault_release(self):
        for fault in ("invalid", "stalled", "timeout", "startup"):
            with self.subTest(fault=fault):
                self.setUp()
                if fault == "invalid":
                    self.rig.read = Mock(side_effect=[self.start, self.start, [float("nan")] * 6])
                elif fault == "stalled":
                    self.rig.send = Mock()  # Encoder stays at the start.
                elif fault == "startup":
                    self.rig.hold.side_effect = OSError("partial torque enable")
                with patch("pose_reset.time.monotonic", side_effect=[0, 100] if fault=="timeout" else None,
                           return_value=0):
                    with self.assertRaises((ValueError, RuntimeError, OSError)):
                        self.restore()
                self.rig.release.assert_called_once()

    def test_release_sag_fails_readback(self):
        self.rig.release.side_effect = lambda: self.rig.state.__setitem__(2, self.goal[2] - 7)
        with self.assertRaisesRegex(RuntimeError, "释放扭矩后"):
            self.restore()

    def test_public_simulation_api_does_not_open_hardware(self):
        with patch("pose_reset._hardware", side_effect=AssertionError("real hardware")), patch("pose_reset.time.sleep"):
            args = dict(source="synthetic", client_root=None)
            recorded = perform_pose("record", **args, synthetic_state=self.goal)
            restored = perform_pose("restore", **args, synthetic_state=self.start, target=recorded["position"],
                                    expected_calibration=recorded["calibration_fingerprint"])
        self.assertEqual(restored["source"], "synthetic")
        np.testing.assert_allclose(restored["position"], self.goal)

    def test_real_adapter_uses_physical_ranges_and_validates_release(self):
        from types import SimpleNamespace
        hw = SimpleNamespace(JOINTS=JOINTS, configure_and_hold=Mock())
        bus = Mock()
        bus.resolution.return_value = 4096
        bus.motors = {name: SimpleNamespace(id=i, model="sts3215", norm_mode=SimpleNamespace(value="fixture"))
                      for i,name in enumerate(MOTORS)}
        bus.calibration = {name: SimpleNamespace(id=i, range_min=800, range_max=3200, drive_mode=0, homing_offset=0)
                           for i,name in enumerate(MOTORS)}
        rig = _Follower(hw, SimpleNamespace(bus=bus))
        self.assertAlmostEqual(rig.low[0], -2400 * 180 / 4095)
        self.assertEqual((rig.low[-1], rig.high[-1]), (0, 100))
        bus.read.return_value = 799
        with self.assertRaisesRegex(ValueError, "夹爪编码器"):
            rig.read()
        bus.sync_read.return_value = dict.fromkeys(MOTORS, 1)
        rig.hold()
        with self.assertRaisesRegex(RuntimeError, "六个舵机"):
            rig.release()
        self.assertTrue(rig.needs_release)
        bus.sync_read.return_value = dict.fromkeys(MOTORS, 0)
        rig.release()
        self.assertFalse(rig.needs_release)
        bus.calibration["gripper"].range_max += 1
        self.assertNotEqual(rig.fingerprint, _Follower(hw, SimpleNamespace(bus=bus)).fingerprint)


if __name__ == "__main__":
    unittest.main()
