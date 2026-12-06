"""Inspect head images, calibrate intrinsics and assemble a taught reset route."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

if __package__:
    from .station import TagCamera
    from .station_adapter import validate_route
else:
    from station import TagCamera
    from station_adapter import validate_route


def read_json(path):
    return path.read_text(encoding="utf-8")


def image_at(path, resolution):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or list(frame.shape[1::-1]) != resolution:
        raise ValueError(f"Expected a native {resolution} head image: {path}")
    return frame


def inspect_frame(args, profile):
    c = profile["tag_camera"]
    if args.image:
        frame = image_at(args.image, c["resolution"])
        source = str(args.image)
    else:
        node = Path(c["camera_id"]).resolve(strict=True)
        if not node.is_char_device() or node.parent != Path("/dev") or not node.name.startswith("video"):
            raise ValueError(f"Expected a V4L2 head camera device: {node}")
        check = subprocess.run(["fuser", str(node)], capture_output=True)
        if check.returncode != 1 or check.stderr:
            raise ValueError(f"Head camera is busy or its ownership could not be checked: {node}")
        cap = cv2.VideoCapture(str(node), cv2.CAP_V4L2)
        try:
            # Match the hardware client. Raw YUYV can exceed the USB/IP bandwidth.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,c["resolution"][0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,c["resolution"][1])
            cap.set(cv2.CAP_PROP_FPS,30)
            deadline = time.monotonic() + 5
            usable = 0
            while time.monotonic() < deadline and usable < 12:
                ok, frame = cap.read()
                if ok and list(frame.shape[1::-1]) == c["resolution"]:
                    usable += 1
            if usable < 12 or not ok:
                raise ValueError("Head camera unavailable or resolution differs from the profile")
        finally:
            cap.release()
        source = c["camera_id"]
    if args.save_image:
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise ValueError("PNG encoding failed")
        with args.save_image.open("xb") as output:
            output.write(png.tobytes())
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c["dictionary"]))
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    markers = [{"id": int(i), "corners_px": px.reshape(4, 2).tolist()}
               for i, px in zip([] if ids is None else ids.ravel(), corners)]
    result = dict(source=source, camera_id=c["camera_id"], resolution=c["resolution"], markers=markers,
                  calibration_id=profile["calibration_id"])
    if args.poses:
        if not result["calibration_id"]:
            raise ValueError("A measured calibration with a revision ID is required for poses")
        observation = TagCamera(c, profile["block_ids"]).observe(
            {"rgb": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "camera_id": c["camera_id"],
             "timestamp": time.monotonic(), "gripper_pos": None}, profile)
        result.update(blocks={k: v.tolist() for k, v in observation["blocks"].items()},
                      tcp_mm=observation["tcp_mm"].tolist())
    return result


def intrinsics(args, profile):
    if args.cols < 3 or args.rows < 3 or not math.isfinite(args.square_mm) or args.square_mm <= 0:
        raise ValueError("Provide the measured chessboard's inner-corner counts and square length")
    resolution = profile["tag_camera"]["resolution"]
    pattern = (args.cols, args.rows)
    model = np.zeros((args.cols * args.rows, 3), np.float32)
    model[:, :2] = np.mgrid[:args.cols, :args.rows].T.reshape(-1, 2) * args.square_mm
    files, corners, rejected = [], [], []
    for path in args.images:
        gray = cv2.cvtColor(image_at(path, resolution), cv2.COLOR_BGR2GRAY)
        ok, found = cv2.findChessboardCornersSB(gray, pattern)
        if not ok or any(np.sqrt(np.mean((found - prev)**2)) < 1 for prev in corners):
            rejected.append(str(path))
            continue
        corners.append(found)
        files.append(str(path))
    if len(corners) < 3:
        raise ValueError("Need visible chessboard corners from at least three distinct board views")
    rms, k, distortion, rots, translations = cv2.calibrateCamera([model] * len(corners), corners,
                                                                  tuple(resolution), None, None)
    errors = []
    for points, rot, translation in zip(corners, rots, translations):
        projected = cv2.projectPoints(model, rot, translation, k, distortion)[0]
        errors.append(float(np.sqrt(np.mean(np.sum((points - projected)**2, axis=-1)))))
    return dict(camera_id=profile["tag_camera"]["camera_id"], resolution=resolution, camera_matrix=k.tolist(),
                distortion=distortion.ravel().tolist(), rms_px=rms, per_view_rms_px=dict(zip(files, errors)),
                rejected_views=rejected, square_mm=args.square_mm, inner_corners=pattern)


def route_draft(args, profile):
    pose = json.loads(read_json(args.poses))
    recording = json.loads(read_json(args.recording))
    if not profile["calibration_id"] or pose.get("calibration_id") != profile["calibration_id"]:
        raise ValueError("Starting poses must carry the current measured calibration revision")
    if pose.get("camera_id") != profile["tag_camera"]["camera_id"]:
        raise ValueError("Starting poses came from a different camera")
    if recording.get("calibration_id") != profile["calibration_id"]:
        raise ValueError("Taught recording must carry the matching calibration revision")
    route = dict(commissioned=False, calibration_id=profile["calibration_id"], blocks=pose["blocks"],
                 start_joints=recording["start_joints"], period_s=recording["period_s"], waypoints=recording["waypoints"],
                 start_mm=args.start_mm, start_angle_deg=args.start_angle_deg,
                 start_joint_tolerance=args.start_joint_tolerance, tracking_tolerance=args.tracking_tolerance)
    validate_route(route, profile, args.max_step, require_commissioned=False)
    return route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    actions = parser.add_subparsers(required=True, dest="action")
    view = actions.add_parser("inspect", help="List visible tags and optionally compute calibrated world poses")
    source = view.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Native-resolution fixed head image")
    source.add_argument("--head-camera", action="store_true", help="Read one frame from the profile's free V4L2 device")
    view.add_argument("--poses", action="store_true")
    view.add_argument("--save-image", type=Path, help="Write an unused PNG filename")
    calib = actions.add_parser("intrinsics", help="Fit pinhole intrinsics from native head images of a checkerboard")
    calib.add_argument("--cols", required=True, type=int)
    calib.add_argument("--rows", required=True, type=int)
    calib.add_argument("--square-mm", required=True, type=float)
    calib.add_argument("images", type=Path, nargs="+")
    route = actions.add_parser("route-draft", help="Combine a recorded recovery and measured starting block poses")
    route.add_argument("--poses", type=Path, required=True, help="Output JSON from inspect --poses")
    route.add_argument("--recording", type=Path, required=True, help="Measured demonstrator recovery trajectory JSON")
    for field in ("start-mm", "start-angle-deg", "start-joint-tolerance", "tracking-tolerance", "max-step"):
        route.add_argument("--" + field, type=float, required=True)
    args = parser.parse_args()
    try:
        profile = json.loads(read_json(args.profile))
        action = {"inspect": inspect_frame, "intrinsics": intrinsics, "route-draft": route_draft}[args.action]
        print(json.dumps(action(args, profile), ensure_ascii=False, allow_nan=False, indent=2))
    except (KeyError, TypeError, OSError, ValueError, cv2.error) as exc:
        parser.exit(2, f"Station commissioning input error: {exc}\n")


if __name__ == "__main__":
    main()
