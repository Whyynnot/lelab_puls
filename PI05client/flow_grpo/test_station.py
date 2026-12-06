"""Offline regression cases. All dimensions in these tests are synthetic."""

import copy
import time
from types import SimpleNamespace
import unittest

import numpy as np

try:
    from .station import Station, TagCamera, evaluate_frames
    from .station_adapter import RouteAdapter
except ImportError:
    from station import Station, TagCamera, evaluate_frames
    from station_adapter import RouteAdapter


P = dict(commissioned=True, calibration_id="test-fixture", block_ids=["a", "b", "c"],
         edge_mm=30, contact_tolerance_mm=1.5, support_offset_mm=8, tilt_deg=10,
         alignment_tolerance_mm=3,
         motion_mm=1, motion_deg=2, withdraw_mm=20, layout_tolerance_mm=2,
         open_min=85, min_frames=3, window_s=0.4, max_gap_s=0.25,
         layouts={"L": {"a": [0, 0, 15], "b": [60, 0, 15], "c": [0, 60, 15]}})


def frames(centers):
    def pose(center):
        result = np.eye(4)
        result[:3, 3] = center
        return result
    return [dict(calibration_id=P["calibration_id"], timestamp=t, gripper_pos=90, tcp_mm=[100, 100, 120],
                 blocks={key: pose(center) for key, center in zip(P["block_ids"], centers)})
            for t in [0.0, 0.2, 0.4]]


def score(fs):
    return evaluate_frames(fs, P, "L")


class StationTests(unittest.TestCase):
    def test_tower_reward_tiers_for_both_interfaces(self):
        two_layers = score(frames([[0, 0, 15], [0, 0, 45], [60, 0, 15]]))
        self.assertFalse(two_layers["success"])
        self.assertEqual((two_layers["tier"], two_layers["stable_layers"]), (0, 2))
        rewards = {}
        for middle_x, top_x, aligned in [(6, 12, (False, False)), (0, 6, (True, False)),
                                          (6, 6, (False, True)), (0, 0, (True, True))]:
            with self.subTest(aligned=aligned):
                # Put the top block first in the input to check physical interface ordering.
                tower = score(frames([[top_x, 0, 75], [0, 0, 15], [middle_x, 0, 45]]))
                self.assertTrue(tower["success"])
                self.assertEqual(tower["stable_layers"], 3)
                self.assertEqual(tower["tier"], 1 + sum(aligned))
                self.assertEqual(tower["aligned_interfaces"], sum(aligned))
                self.assertEqual([(i["lower"], i["upper"]) for i in tower["interfaces"]], [("b", "c"), ("c", "a")])
                self.assertEqual(tuple(i["aligned"] for i in tower["interfaces"]), aligned)
                rewards[aligned] = tower["reward"]
        self.assertLess(two_layers["reward"], rewards[False, False])
        for one_aligned in [(True, False), (False, True)]:
            self.assertLess(rewards[False, False], rewards[one_aligned])
            self.assertLess(rewards[one_aligned], rewards[True, True])
        almost = score(frames([[0, 0, 15], [1, 0, 45], [2, 0, 75]]))
        self.assertEqual(almost["tier"], 3)
        self.assertLess(almost["reward"], rewards[True, True])

    def test_square_edge_alignment_under_yaw(self):
        results = {}
        for degrees in (0, 45, 90):
            fs = frames([[0, 0, 15], [0, 0, 45], [0, 0, 75]])
            angle = np.radians(degrees)
            cos, sin = np.cos(angle), np.sin(angle)
            for frame in fs:
                frame["blocks"]["c"][:2, :2] = [[cos, -sin], [sin, cos]]
            results[degrees] = score(fs)
        for degrees in (0, 90):
            self.assertEqual(results[degrees]["tier"], 3)
            self.assertAlmostEqual(results[degrees]["interfaces"][1]["alignment_error_mm"], 0)
        self.assertAlmostEqual(results[0]["reward"], results[90]["reward"])
        rotated = results[45]
        self.assertTrue(rotated["success"])
        self.assertEqual(rotated["tier"], 2)
        self.assertEqual(rotated["interfaces"][1]["center_offset_mm"], 0)
        self.assertGreater(rotated["interfaces"][1]["alignment_error_mm"], P["alignment_tolerance_mm"])
        self.assertLess(rotated["reward"], results[0]["reward"])

    def test_alignment_uses_worst_frame_of_stable_window(self):
        fs = frames([[0, 0, 15], [0, 0, 45], [2.8, 0, 75]])
        self.assertEqual(score(fs)["tier"], 3)
        fs[1]["blocks"]["c"][0, 3] = 3.4  # Stable movement, but briefly across the alignment threshold.
        tower = score(fs)
        self.assertTrue(tower["success"])
        self.assertEqual(tower["tier"], 2)
        self.assertAlmostEqual(tower["interfaces"][1]["alignment_error_mm"], 3.4)
        self.assertFalse(tower["interfaces"][1]["aligned"])

    def test_alignment_tolerance_on_legacy_and_unmeasured_profiles(self):
        fs = frames([[0, 0, 15], [0, 0, 45], [3.5, 0, 75]])
        legacy = P.copy()
        del legacy["alignment_tolerance_mm"]
        self.assertEqual(evaluate_frames(fs, legacy, "L")["tier"], 3)
        self.assertEqual(score(fs)["tier"], 2)
        for value in (None, 0, P["support_offset_mm"]):
            with self.subTest(alignment_tolerance_mm=value):
                result = evaluate_frames(fs, dict(P, alignment_tolerance_mm=value), "L")
                self.assertFalse(result["valid"])
                self.assertIsNone(result["reward"])

    def test_complete_order_and_offsets(self):
        aligned = score(frames([[0, 0, 75], [0, 0, 15], [0, 0, 45]]))
        skew = score(frames([[5, 0, 75], [0, 0, 15], [3, 0, 45]]))
        fallen = score(frames(P["layouts"]["L"].values()))
        self.assertTrue(aligned["success"] and skew["success"] and not fallen["success"])
        self.assertEqual(skew["block_order"], ["b", "c", "a"])
        self.assertEqual(skew["offsets_mm"], [3, 2])
        self.assertGreater(aligned["reward"], skew["reward"])
        self.assertGreater(skew["reward"], fallen["reward"])

    def test_unsupported_lower_interface_and_floating_base(self):
        self.assertEqual(score(frames([[0, 0, 15], [10, 0, 45], [10, 0, 75]]))["stable_layers"], 1)
        self.assertEqual(score(frames([[0, 0, 15], [0, 0, 45], [0, 0, 79]]))["stable_layers"], 2)
        self.assertEqual(score(frames([[0, 0, 20], [0, 0, 50], [0, 0, 80]]))["stable_layers"], 0)

    def test_held_or_nearby_gripper(self):
        fs = frames([[0, 0, 15], [0, 0, 45], [0, 0, 75]])
        fs[-1]["gripper_pos"] = 70
        held = score(fs)
        self.assertEqual((held["reward"], held["tier"], held["success"]), (0, 0, False))
        fs[-1].update(gripper_pos=90, tcp_mm=[0, 0, 105])
        self.assertFalse(score(fs)["released"])

    def test_motion_and_tilt(self):
        fs = frames([[0, 0, 15], [0, 0, 45], [0, 0, 75]])
        fs[1]["blocks"]["c"][1, 3] = 2
        self.assertEqual(score(fs)["stable_layers"], 2)
        fs[1]["blocks"]["c"][1, 3] = 0
        angle = np.radians(15)
        fs[1]["blocks"]["c"][:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
        self.assertEqual(score(fs)["stable_layers"], 2)

    def test_occlusion_or_stale_frames_not_rewarded(self):
        fs = frames([[0, 0, 15], [0, 0, 45], [0, 0, 75]])
        fs[1]["blocks"].pop("b")
        occluded = score(fs)
        self.assertFalse(occluded["valid"] or occluded["success"])
        self.assertIsNone(occluded["reward"])
        fs = frames(P["layouts"]["L"].values())
        fs[1]["timestamp"] = fs[0]["timestamp"]
        self.assertFalse(score(fs)["valid"])

    def test_reset_pose_verification(self):
        fs = frames(P["layouts"]["L"].values())
        self.assertTrue(evaluate_frames(fs, P, "L", reset=True)["verified"])
        tower = frames([[0, 0, 15], [0, 0, 45], [0, 0, 75]])
        self.assertTrue(score(tower)["success"])
        self.assertFalse(evaluate_frames(tower, P, "L", reset=True)["verified"])
        fs[-1]["blocks"]["a"][1, 3] = 3
        self.assertFalse(evaluate_frames(fs, P, "L", reset=True)["verified"])

    def test_controller_and_post_reset_checks(self):
        profile = dict(P, window_s=0.04, max_gap_s=0.03)

        class Adapter:
            calls = 0
            after = False
            def station_observation(self):
                result = frames(P["layouts"]["L"].values())[0]
                if self.after:
                    result["blocks"]["b"][1, 3] += 4
                result["timestamp"] = time.monotonic()
                return result
            def reset_available(self, layout):
                return True
            def execute_layout_reset(self, layout):
                self.calls += 1
                self.after = True
                return True

        adapter = Adapter()
        st = Station(profile, adapter)
        self.assertTrue(st.ready("L")["ready"])
        self.assertFalse(st.reset("L")["verified"])
        self.assertEqual(adapter.calls, 1)
        st = Station(dict(profile, commissioned=False), adapter)
        self.assertFalse(st.reset("L")["verified"])
        self.assertEqual(adapter.calls, 1)

    def test_marker_camera_with_generated_pixels(self):
        try:
            import cv2
            aruco = cv2.aruco
        except (ImportError, AttributeError):
            self.skipTest("opencv aruco unavailable")
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        identity = np.eye(4).tolist()
        size = 30
        config = dict(camera_id="test-head", resolution=[640, 480], dictionary="DICT_4X4_50",
                      camera_matrix=[[620, 0, 320], [0, 620, 240], [0, 0, 1]], distortion=[0]*5,
                      max_reprojection_px=1.5, tag_agreement_mm=3, tag_agreement_deg=4,
                      reference=dict(id=0, size_mm=size, world_from_tag_mm=identity),
                      bodies={k: [dict(id=i, size_mm=size, tag_from_body_mm=identity)]
                              for i, k in enumerate(["a", "b", "c", "tcp"], 1)})
        image = np.full((480, 640), 255, dtype=np.uint8)
        for marker, (x, y) in enumerate([(150, 90), (245, 100), (320, 195), (180, 260), (325, 330)]):
            image[y:y+60, x:x+60] = aruco.generateImageMarker(dictionary, marker, 60)
        capture = dict(rgb=cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), timestamp=time.monotonic(),
                       gripper_pos=90, camera_id="test-head")
        camera = TagCamera(config, P["block_ids"])
        frame = camera.observe(capture, P)
        self.assertEqual(set(frame["blocks"]), set(P["block_ids"]))
        self.assertAlmostEqual(frame["blocks"]["a"][0, 3], 95*size/59, delta=2)
        capture["rgb"][100:160, 245:305] = 255
        with self.assertRaises(ValueError):
            camera.observe(capture, P)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.tower = frames([[0, 0, 15], [0, 0, 45], [0, 0, 75]])[0]
        self.target = frames(P["layouts"]["L"].values())[0]
        self.scene = self.tower
        self.disable_reset_effect = False
        self.final_tracking_error = False
        self.commands = []
        self.joints = np.array([0, 0, 0, 0, 0, 90.0])
        self.route = dict(commissioned=True, calibration_id=P["calibration_id"], start_mm=1,
                          start_angle_deg=2, start_joint_tolerance=0.1, tracking_tolerance=0.2,
                          start_joints=self.joints.tolist(), period_s=0.001,
                          blocks={k: pose.tolist() for k, pose in self.tower["blocks"].items()},
                          waypoints=[[1, 0, 0, 0, 0, 90], [2, 0, 0, 0, 0, 90]])
        self.profile = dict(P, window_s=0.05, max_gap_s=0.05, reset_routes={"L": [self.route]})
        case = self

        class Rig:
            args = SimpleNamespace(max_step=2)
            def measured(self):
                return case.joints.copy()
            def send(self, target):
                case.commands.append(target.tolist())
                case.joints = target.copy()
                if len(case.commands) == 2:
                    if case.final_tracking_error:
                        case.joints[0] -= 1.0
                    if not case.disable_reset_effect:
                        case.scene = case.target
                return target.copy()

        class Adapter(RouteAdapter):
            def __init__(self):
                self.profile, self.rig, self.camera = case.profile, Rig(), object()
            def station_observation(self):
                return dict(case.scene, timestamp=time.monotonic())

        self.adapter = Adapter()
        self.station = Station(self.profile, self.adapter)

    def test_mismatch_and_ambiguous_scene_do_not_send(self):
        self.scene = copy.deepcopy(self.tower)
        self.scene["blocks"]["b"][0, 3] += 3
        self.assertFalse(self.station.reset("L")["verified"])
        self.scene = self.tower
        self.profile["reset_routes"]["L"].append(copy.deepcopy(self.route))
        self.assertFalse(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, [])

    def test_late_oversized_step_rejected_before_any_motion(self):
        self.route["waypoints"][-1][0] = 8
        self.assertFalse(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, [])

    def test_transient_start_pose_does_not_select_route(self):
        nominal = self.adapter.station_observation
        count = 0
        def moving_block():
            nonlocal count
            count += 1
            frame = copy.deepcopy(nominal())
            if count == 2:
                frame["blocks"]["b"][0, 3] += 4
            return frame
        self.adapter.station_observation = moving_block
        self.assertFalse(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, [])

    def test_matched_route_verifies_final_pose_and_joint_state(self):
        self.assertTrue(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, self.route["waypoints"])
        self.commands.clear()
        self.assertTrue(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, [])

    def test_end_scene_not_achieved(self):
        self.disable_reset_effect = True
        self.assertFalse(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, self.route["waypoints"])

    def test_end_joint_not_achieved(self):
        self.final_tracking_error = True
        self.assertFalse(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, self.route["waypoints"])

    def test_invalid_measured_joints_do_not_send(self):
        self.joints[1] = float("nan")
        self.assertFalse(self.station.reset("L")["verified"])
        self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main()
