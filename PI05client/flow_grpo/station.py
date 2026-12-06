"""Three-block station in millimetres. The calibrated table plane is world Z=0.

Hardware adapter: capture_head() returns rgb, timestamp (monotonic acquisition
time), camera_id, measured gripper_pos. Alternatively station_observation()
supplies timestamp, calibration_id, three world_from_block transforms, tcp_mm
and gripper_pos. reset_available(layout_id) and execute_layout_reset(layout_id)
belong to the locally commissioned reset controller; the latter returns True
only when it has stopped. No robot coordinates are embedded in this module.
"""

import itertools
import json
import math
from pathlib import Path
import time

import numpy as np


def vector(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Expected finite geometry of shape {shape}")
    return result


def transform(value):
    result = vector(value, (4, 4))
    rot = result[:3, :3]
    if not (np.allclose(result[3], [0, 0, 0, 1], atol=1e-6)
            and np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
            and abs(np.linalg.det(rot) - 1) < 1e-4):
        raise ValueError("Expected a rigid right-handed transform")
    return result


def angle_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def alignment_tolerance(p):
    # Profiles commissioned before edge alignment was measured lack this field.
    return p.get("alignment_tolerance_mm", p["support_offset_mm"] / 2)


def validate_profile(p, layout_id):
    if p["commissioned"] is not True or not isinstance(p["calibration_id"], str) or not p["calibration_id"].strip():
        raise ValueError("A commissioned world calibration is required")
    ids = p["block_ids"]
    if not isinstance(ids, list) or len(set(ids)) != 3 or len(ids) != 3 or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("Expected three unique block IDs")
    target = p["layouts"][layout_id]
    if set(target) != set(ids):
        raise ValueError("Layout must describe all three blocks")
    for value in target.values():
        vector(value, (3,))
    for key in ("edge_mm", "contact_tolerance_mm", "support_offset_mm", "tilt_deg", "motion_mm",
                "motion_deg", "withdraw_mm", "layout_tolerance_mm", "window_s", "max_gap_s"):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"Expected positive finite {key}")
    tolerance = alignment_tolerance(p)
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not 0 < tolerance < p["support_offset_mm"]):
        raise ValueError("alignment_tolerance_mm must be positive and below support_offset_mm")
    if (type(p["min_frames"]) is not int or p["min_frames"] < 2 or p["max_gap_s"] > p["window_s"]
            or p["contact_tolerance_mm"] >= p["edge_mm"] / 2 or p["support_offset_mm"] >= p["edge_mm"] / 2
            or p["tilt_deg"] >= 45 or p["motion_deg"] >= 90 or not 0 <= p["open_min"] <= 100):
        raise ValueError("Invalid support, release, or stability thresholds")
    centers = [vector(target[k], (3,)) for k in ids]
    if any(abs(x[2] - p["edge_mm"]/2) > p["contact_tolerance_mm"] for x in centers):
        raise ValueError("Reset targets must rest on the calibrated table")
    if any(np.linalg.norm(a[:2]-b[:2]) <= p["edge_mm"] + 2*p["layout_tolerance_mm"]
           for a, b in itertools.combinations(centers, 2)):
        raise ValueError("Reset target tolerance regions overlap")


def canonical_frame(frame, p):
    if frame["calibration_id"] != p["calibration_id"] or set(frame["blocks"]) != set(p["block_ids"]):
        raise ValueError("Calibration mismatch or an occluded block")
    if not math.isfinite(frame["timestamp"]) or not math.isfinite(frame["gripper_pos"]):
        raise ValueError("Invalid frame timestamp or measured gripper position")
    return dict(timestamp=float(frame["timestamp"]), gripper_pos=float(frame["gripper_pos"]),
                tcp_mm=vector(frame["tcp_mm"], (3,)),
                blocks={k: transform(v) for k, v in frame["blocks"].items()})


def released(frame, p):
    # Distance to the closest point of each oriented cube (not its center).
    for pose in frame["blocks"].values():
        local = pose[:3, :3].T @ (frame["tcp_mm"] - pose[:3, 3])
        if np.linalg.norm(np.maximum(np.abs(local) - p["edge_mm"] / 2, 0)) < p["withdraw_mm"]:
            return False
    return frame["gripper_pos"] >= p["open_min"]


def upright(pose, p):
    # Cubes can rest on any of their six faces.
    return max(abs(pose[2, :3])) >= math.cos(math.radians(p["tilt_deg"]))


def stable(frames, ids, p):
    for name in ids:
        poses = [frame["blocks"][name] for frame in frames]
        if not all(upright(pose, p) for pose in poses):
            return False
        for a, b in itertools.combinations(poses, 2):
            if (np.linalg.norm(a[:3, 3] - b[:3, 3]) > p["motion_mm"]
                    or angle_deg(a[:3, :3].T @ b[:3, :3]) > p["motion_deg"]):
                return False
    return True


def validated_window(frames, p):
    frames = [canonical_frame(f, p) for f in frames]
    ts = np.array([f["timestamp"] for f in frames])
    if (len(ts) < p["min_frames"] or ts[-1] - ts[0] < p["window_s"]
            or np.any(np.diff(ts) <= 0) or np.any(np.diff(ts) > p["max_gap_s"])):
        raise ValueError("Missing, repeated, or discontinuous stability frames")
    return frames


def face_corners_xy(pose, half_edge, top):
    """World XY corners in counterclockwise order, for any resting cube face."""
    rotation = pose[:3, :3]
    vertical = int(np.argmax(np.abs(rotation[2])))
    upward = rotation[:, vertical] * np.sign(rotation[2, vertical])
    face_center = pose[:2, 3] + (half_edge if top else -half_edge) * upward[:2]
    basis = np.delete(rotation[:2, :], vertical, axis=1)
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = face_center + half_edge * (signs @ basis.T)
    return corners if np.linalg.det(basis) > 0 else corners[::-1]


def supported_interface(frames, lower, upper, p):
    poses = [(f["blocks"][lower], f["blocks"][upper]) for f in frames]
    delta = np.array([b[:3, 3] - a[:3, 3] for a, b in poses])
    radial = float(np.max(np.linalg.norm(delta[:, :2], axis=1)))
    edge = p["edge_mm"]
    if radial > p["support_offset_mm"] or np.max(np.abs(delta[:, 2] - edge)) > p["contact_tolerance_mm"]:
        return None

    # Match entire square faces one-to-one. A 90° turn just changes the first
    # corner. A shifted or twisted face displaces at least one matched corner.
    error = 0.0
    for a, b in poses:
        beneath = face_corners_xy(a, edge / 2, top=True)
        above = face_corners_xy(b, edge / 2, top=False)
        per_frame = min(np.max(np.linalg.norm(beneath - np.roll(above, shift, axis=0), axis=1))
                        for shift in range(4))
        error = max(error, float(per_frame))
    tolerance = alignment_tolerance(p)
    return dict(lower=lower, upper=upper, center_offset_mm=radial, alignment_error_mm=error,
                aligned=error <= tolerance, quality=tolerance / (tolerance + error))


def evaluate_frames(frames, p, layout_id, *, reset=False):
    """Score a recorded or live window. Unobservable windows have no reward."""
    fail = {"verified": False} if reset else {"valid": False, "success": False, "reward": None}
    try:
        validate_profile(p, layout_id)
        frames = validated_window(frames, p)
    except (KeyError, ValueError, TypeError) as exc:
        return {**fail, "reason": str(exc)}
    ids = p["block_ids"]
    clear = all(released(f, p) for f in frames)
    if reset:
        errors = {k: max(float(np.linalg.norm(f["blocks"][k][:3, 3] - p["layouts"][layout_id][k]))
                         for f in frames) for k in ids}
        grounded = all(abs(f["blocks"][k][2, 3] - p["edge_mm"]/2) <= p["contact_tolerance_mm"]
                       for f in frames for k in ids)
        ok = clear and grounded and max(errors.values()) <= p["layout_tolerance_mm"] and stable(frames, ids, p)
        return {"verified": bool(ok), "max_position_error_mm": errors,
                "reason": "layout verified" if ok else "layout, release, or stability tolerance exceeded"}
    result = {"valid": True, "success": False, "reward": 0.0, "stable_layers": 0,
              "block_order": [], "offsets_mm": [], "released": clear, "tier": 0,
              "aligned_interfaces": 0, "interfaces": [], "reward_scheme": "tower_alignment_v1",
              "alignment_tolerance_mm": alignment_tolerance(p)}
    if not clear:
        return result
    stationary = [name for name in ids if stable(frames, [name], p)]
    grounded = {name for name in stationary if all(
        abs(f["blocks"][name][2, 3] - p["edge_mm"] / 2) <= p["contact_tolerance_mm"] for f in frames)}
    links = {(a, b): supported_interface(frames, a, b, p) for a, b in itertools.permutations(stationary, 2)}
    for length in (3, 2, 1):
        candidates = []
        for order in itertools.permutations(stationary, length):
            if order[0] not in grounded:
                continue
            interfaces = [links[pair] for pair in zip(order, order[1:])]
            if any(link is None for link in interfaces):
                continue
            aligned = sum(link["aligned"] for link in interfaces)
            tier = 1 + aligned if length == 3 else 0
            if length == 3:
                reward = tier + 0.49 * sum(link["quality"] for link in interfaces) / 2
            elif length == 2:
                reward = 0.25 + 0.24 * interfaces[0]["quality"]
            else:
                reward = 0.0
            candidates.append((reward, tier, aligned, order, interfaces))
        if candidates:
            reward, tier, aligned, order, interfaces = max(candidates, key=lambda c: c[0])
            result.update(reward=reward, stable_layers=length, success=(length == 3),
                          block_order=list(order), offsets_mm=[link["center_offset_mm"] for link in interfaces],
                          tier=tier, aligned_interfaces=aligned, interfaces=interfaces)
            break
    return result


class TagCamera:
    """Observe reference, side-face block tags and jaw TCP using a calibrated head camera."""

    def __init__(self, config, ids):
        import cv2
        self.cv = cv2
        self.c = config
        self.k = vector(config["camera_matrix"], (3, 3))
        self.dist = np.asarray(config["distortion"], dtype=float)
        if (self.dist.ndim != 1 or self.dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(self.dist).all()
                or min(self.k[0, 0], self.k[1, 1]) <= 0 or not np.allclose(self.k[2], [0, 0, 1])):
            raise ValueError("Invalid camera intrinsics")
        ref = config["reference"]
        self.ref = ref["id"]
        self.world_from_ref = transform(ref["world_from_tag_mm"])
        self.markers = {self.ref: ("reference", ref["size_mm"], np.eye(4))}
        for body in [*ids, "tcp"]:
            if not config["bodies"][body]:
                raise ValueError(f"Missing geometry for {body}")
            for item in config["bodies"][body]:
                if item["id"] in self.markers:
                    raise ValueError("Duplicate fiducial ID")
                self.markers[item["id"]] = (body, item["size_mm"], transform(item["tag_from_body_mm"]))
        if any(type(i) is not int or i < 0 or not math.isfinite(v[1]) or v[1] <= 0 for i, v in self.markers.items()):
            raise ValueError("Invalid fiducial ID or side length")
        for key in ("max_reprojection_px", "tag_agreement_mm", "tag_agreement_deg"):
            if not math.isfinite(config[key]) or config[key] <= 0:
                raise ValueError(f"Invalid {key}")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config["dictionary"]))
        self.detector = cv2.aruco.ArucoDetector(dictionary)

    def observe(self, capture, p):
        cv2, c = self.cv, self.c
        rgb = np.asarray(capture["rgb"])
        if (capture["camera_id"] != c["camera_id"] or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or list(rgb.shape[1::-1]) != c["resolution"]):
            raise ValueError("Head camera identity or calibrated resolution mismatch")
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        found = {}
        for marker_id, pixels in zip([] if ids is None else ids.ravel(), corners):
            if marker_id not in self.markers:
                continue
            if marker_id in found:
                raise ValueError("Ambiguous duplicate tag in frame")
            _, side, _ = self.markers[marker_id]
            corners3d = side/2 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float)
            px = pixels.reshape(4, 2).astype(float)
            ok, r, t = cv2.solvePnP(corners3d, px, self.k, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            rot = cv2.Rodrigues(r)[0]
            if np.any((corners3d @ rot.T + t.ravel())[:, 2] <= 0):
                continue
            projected = cv2.projectPoints(corners3d, r, t, self.k, self.dist)[0].reshape(4, 2)
            if np.max(np.linalg.norm(px - projected, axis=1)) > c["max_reprojection_px"]:
                continue
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rot, t.ravel()
            found[marker_id] = pose
        if self.ref not in found:
            raise ValueError("Table reference tag unavailable")
        world_from_camera = self.world_from_ref @ np.linalg.inv(found[self.ref])
        bodies = {}
        for i, pose in found.items():
            if i == self.ref:
                continue
            body, _, tag_from_body = self.markers[i]
            candidate = world_from_camera @ pose @ tag_from_body
            if body in bodies:
                previous = bodies[body]
                if (np.linalg.norm(candidate[:3, 3] - previous[:3, 3]) > c["tag_agreement_mm"]
                        or angle_deg(candidate[:3, :3].T @ previous[:3, :3]) > c["tag_agreement_deg"]):
                    raise ValueError(f"Inconsistent tag poses for {body}")
            else:
                bodies[body] = candidate
        if set(bodies) != {*p["block_ids"], "tcp"}:
            raise ValueError("Occluded block or jaw marker")
        tcp = bodies.pop("tcp")[:3, 3]
        return dict(blocks=bodies, tcp_mm=tcp, calibration_id=p["calibration_id"],
                    timestamp=capture["timestamp"], gripper_pos=capture["gripper_pos"])


class Station:
    def __init__(self, profile, hardware):
        self.p = profile
        self.hw = hardware
        self.camera = None

    def ready(self, layout_id):
        try:
            validate_profile(self.p, layout_id)
            if not callable(getattr(self.hw, "station_observation", None)):
                if not callable(getattr(self.hw, "capture_head", None)):
                    raise ValueError("Missing time-stamped head camera and gripper telemetry")
                if self.camera is None:
                    self.camera = TagCamera(self.p["tag_camera"], self.p["block_ids"])
            if (not callable(getattr(self.hw, "reset_available", None))
                    or not callable(getattr(self.hw, "execute_layout_reset", None))
                    or self.hw.reset_available(layout_id) is not True):
                raise ValueError("No commissioned reset controller for this layout")
            return {"ready": True, "calibration_id": self.p["calibration_id"]}
        except Exception as exc:
            return {"ready": False, "reason": str(exc)}

    def observe(self):
        if self.camera is None:
            return self.hw.station_observation()
        return self.camera.observe(self.hw.capture_head(), self.p)

    def collect_window(self):
        started = time.monotonic()
        frames = []
        while time.monotonic() - started <= self.p["window_s"] + 2*self.p["max_gap_s"]:
            frame = self.observe()
            now = time.monotonic()
            t = frame["timestamp"]
            if t < started - self.p["max_gap_s"] or now < t or now - t > self.p["max_gap_s"]:
                raise ValueError("Stale or incompatible camera clock")
            if t >= started and (not frames or t != frames[-1]["timestamp"]):
                frames.append(frame)
                if len(frames) >= self.p["min_frames"] and t - frames[0]["timestamp"] >= self.p["window_s"]:
                    break
            time.sleep(min(0.04, self.p["max_gap_s"]/4))
        return frames

    def window(self, layout_id, reset=False):
        return evaluate_frames(self.collect_window(), self.p, layout_id, reset=reset)

    def reset(self, layout_id):
        try:
            ready = self.ready(layout_id)
            if not ready["ready"]:
                raise ValueError(ready["reason"])
            # Check that all bodies are observable before invoking the independently
            # commissioned recovery routine. Vision verifies its final state.
            seen = canonical_frame(self.observe(), self.p)
            if not 0 <= time.monotonic() - seen["timestamp"] <= self.p["max_gap_s"]:
                raise ValueError("Stale pre-reset observation")
            if self.hw.execute_layout_reset(layout_id) is not True:
                raise ValueError("Reset controller did not confirm completion")
            return self.window(layout_id, reset=True)
        except Exception as exc:
            return {"verified": False, "reason": str(exc)}

    def score(self, layout_id):
        try:
            ready = self.ready(layout_id)
            if not ready["ready"]:
                raise ValueError(ready["reason"])
            return self.window(layout_id)
        except Exception as exc:
            return {"valid": False, "reward": None, "success": False, "reason": str(exc)}


def open_station(profile_path, hardware_adapter):
    with Path(profile_path).open(encoding="utf-8") as file:
        return Station(json.load(file), hardware_adapter)
