"""Use the live SO-101 camera and locally taught recovery routes."""
import json
import time

import numpy as np

if __package__:
    from .station import Station, TagCamera, angle_deg, evaluate_frames, transform, validate_profile, validated_window, vector
else:
    from station import Station, TagCamera, angle_deg, evaluate_frames, transform, validate_profile, validated_window, vector


def validate_route(route, profile, max_step, *, require_commissioned=True):
    if route["calibration_id"] != profile["calibration_id"] or (require_commissioned and route["commissioned"] is not True):
        raise ValueError("Uncommissioned reset route or calibration mismatch")
    if set(route["blocks"]) != set(profile["block_ids"]):
        raise ValueError("Each route requires a measured starting pose for every block")
    for pose in route["blocks"].values():
        transform(pose)
    previous = vector(route["start_joints"], (6,))
    if not 0 <= previous[-1] <= 100:
        raise ValueError("Invalid starting gripper position")
    for key in ("start_mm", "start_angle_deg", "start_joint_tolerance", "tracking_tolerance"):
        if not np.isfinite(route[key]) or route[key] <= 0:
            raise ValueError("Invalid taught-route tolerance")
    if not 0 < len(route["waypoints"]) <= 3000:
        raise ValueError("Missing or oversized recovery recording")
    if not 0 < route["period_s"] <= 1 or not np.isfinite(max_step) or max_step <= 0:
        raise ValueError("Invalid recording interval or execution step limit")
    for point in route["waypoints"]:
        target = vector(point, (6,))
        if not 0 <= target[-1] <= 100 or np.max(np.abs(target - previous)) > max_step:
            raise ValueError("Taught waypoint exceeds the selected execution limit")
        previous = target


class RouteAdapter:
    def __init__(self, rig):
        self.rig = rig
        self.profile = json.loads(rig.args.station_profile.read_text(encoding="utf-8"))
        self.camera = None

    def station_observation(self):
        if self.camera is None:
            self.camera = TagCamera(self.profile["tag_camera"], self.profile["block_ids"])
        return self.camera.observe(self.rig.capture_head(), self.profile)

    def reset_available(self, layout_id):
        # Called during preflight, before the hardware is opened.
        validate_profile(self.profile, layout_id)
        self.camera = self.camera or TagCamera(self.profile["tag_camera"], self.profile["block_ids"])
        routes = self.profile.get("reset_routes", {}).get(layout_id, [])
        for route in routes:
            validate_route(route, self.profile, self.rig.args.max_step)
        return bool(routes)

    def execute_layout_reset(self, layout_id):
        # Require a fresh window before moving, including the no-motion path for an already reset scene.
        if not self.reset_available(layout_id):
            return False
        station = Station(self.profile, self)
        observed = station.collect_window()
        frames = validated_window(observed, self.profile)
        if evaluate_frames(observed, self.profile, layout_id, reset=True)["verified"]:
            return True
        measured = vector(self.rig.measured(), (6,))
        matching = []
        for route in self.profile["reset_routes"][layout_id]:
            if np.max(np.abs(measured-route["start_joints"])) > route["start_joint_tolerance"]:
                continue
            for name, specified in route["blocks"].items():
                start = transform(specified)
                poses = (frame["blocks"][name] for frame in frames)
                if any(np.linalg.norm(pose[:3, 3] - start[:3, 3]) > route["start_mm"]
                       or angle_deg(pose[:3, :3].T @ start[:3, :3]) > route["start_angle_deg"]
                       for pose in poses):
                    break
            else:
                matching.append(route)
        if len(matching) != 1 or not 0 <= time.monotonic() - frames[-1]["timestamp"] <= self.profile["max_gap_s"]:
            return False
        route = matching[0]
        previous = measured
        for point in route["waypoints"]:
            target = np.array(point)
            actual = vector(self.rig.measured(), (6,))
            if (np.max(np.abs(actual-previous)) > route["tracking_tolerance"]
                    or np.max(np.abs(actual-target)) > self.rig.args.max_step):
                return False
            sent = vector(self.rig.send(target), (6,))
            if not np.allclose(sent,target,rtol=0,atol=1e-3):
                return False
            time.sleep(route["period_s"])
            previous = target
        final = vector(self.rig.measured(), (6,))
        return bool(np.max(np.abs(final - previous)) <= route["tracking_tolerance"])


def make_adapter(rig):
    return RouteAdapter(rig)
