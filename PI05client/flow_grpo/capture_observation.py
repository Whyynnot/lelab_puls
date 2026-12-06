"""Read calibrated SO101 positions and two fresh native RGB frames into PI05 fixtures."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E112959-if00"
TASK = "pick up the blocks and put them on the top of each other"
ROLES = ("head", "wrist")


def open_client(args):
    roots = ([args.client_root] if args.client_root else []) + list(Path(__file__).resolve().parents)
    roots.append(Path.home() / "vla" / "lelab_puls-hwx")
    for root in roots:
        for folder in (root, root / "PI05client"):
            if (folder / "run_hardware_grasp.py").is_file():
                sys.path.insert(0, str(folder))
                import run_hardware_grasp as hw
                hw.torch.set_num_threads(1)
                return hw
    raise ValueError("Provide --client-root pointing at hwx or its PI05client directory")


def connect_readonly(args, hw, stack):
    from lelab_camera_config_20261114.restore_cameras import parse_controls, run, verify_controls
    profiles = hw.profiles()
    if Path(args.port).resolve(strict=True) != Path(FOLLOWER).resolve(strict=True):
        raise ValueError("Follower device identity does not match serial 5B8E112959")
    lockdir = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
    lock = stack.enter_context((lockdir / f"so101-flow-{os.getuid()}.lock").open("a"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in (args.port, *(profiles[r]["device"] for r in ROLES)):
        path = Path(name).resolve(strict=True)
        probe = subprocess.run(["fuser", str(path)], capture_output=True)
        if probe.returncode != 1 or probe.stderr.strip():
            raise RuntimeError(f"Device busy or ownership check failed: {path}")
    configs = {}
    for role in ROLES:
        p = profiles[role]
        if p["expected_card"].lower() not in run(p["device"], "--info").lower():
            raise RuntimeError(f"Camera does not match the expected {role} hardware")
        cap = p["capture"]
        configs[role] = hw.OpenCVCameraConfig(index_or_path=hw.camera_source(p["device"]),
            width=cap["width"], height=cap["height"], fps=cap["fps"], fourcc=cap["fourcc"],
            backend=hw.Cv2Backends.V4L2)
    robot = hw.SO101Follower(hw.SO101FollowerConfig(id=args.calibration_id, port=args.port,
        use_degrees=True, disable_torque_on_disconnect=False, cameras=configs))
    hw.connect_calibrated_follower(robot, args.port)
    stack.callback(robot.bus.disconnect, disable_torque=False)
    details = {}
    for role in ROLES:
        p, camera = profiles[role], robot.cameras[role]
        camera.connect()
        stack.callback(camera.disconnect)
        current = parse_controls(run(p["device"], "--list-ctrls"))
        mismatch, automatic = verify_controls(p["controls"], current)
        missing = sorted(set(p["controls"]) - set(current))
        details[role] = dict(device=p["device"], actual={k: v.get("value") for k, v in current.items()},
                             profile_mismatches=mismatch, missing_controls=missing, automatic_controls=automatic)
    return robot, details


def acquire(robot, joint_names, previous, max_age, max_skew, timeout):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() <= deadline:
        images, stamps = {}, {}
        for role in ROLES:
            camera = robot.cameras[role]
            with camera.frame_lock:
                frame, stamp = camera.latest_frame, camera.latest_timestamp
            if frame is not None and stamp is not None and stamp > previous[role]:
                images[role], stamps[role] = frame, stamp
        now = time.perf_counter()
        if (len(stamps) == 2 and all(0 <= now - t <= max_age for t in stamps.values())
                and abs(stamps["head"] - stamps["wrist"]) <= max_skew):
            started = time.perf_counter()
            positions = robot.bus.sync_read("Present_Position", num_retry=2)
            ended = time.perf_counter()
            state = np.array([positions[k.removesuffix(".pos")] for k in joint_names], dtype=np.float32)
            if state.shape != (6,) or not np.isfinite(state).all():
                raise ValueError("Expected six finite, calibrated joint positions")
            if ended - min(stamps.values()) > max_age:
                continue
            for role in ROLES:
                if images[role].dtype != np.uint8 or images[role].shape != (480, 640, 3):
                    raise ValueError(f"Expected native 640x480 uint8 RGB from {role}")
            return images, stamps, state, started, ended
        time.sleep(0.002)
    raise TimeoutError("Timed out waiting for two fresh camera frames within the requested age/skew")


def publish(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".capture-", delete=False) as file:
        temp = Path(file.name)
    try:
        with temp.open("wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def destination(args, n):
    return args.output if n == 0 else args.output.with_name(f"{args.output.stem}-{n + 1:04d}.npz")


def capture(args, robot, hw, controls):
    stamps = {role: -math.inf for role in ROLES}
    for n in range(args.frames):
        path = destination(args, n)
        images, stamps, state, started, ended = acquire(robot, hw.JOINTS, stamps, args.max_age_ms/1000,
                                                        args.max_skew_ms/1000, args.timeout)
        metadata = dict(source="hardware_capture", captured_at_utc=datetime.now(timezone.utc).isoformat(),
                        timestamp_clock="time.perf_counter seconds (host capture worker after RGB conversion)",
                        calibration_id=args.calibration_id, camera_controls=controls)
        payload = dict(state=state, task=np.array(args.task), joint_names=np.array(hw.JOINTS),
                       state_read_start=started, state_read_end=ended, metadata=np.array(json.dumps(metadata)))
        for role in ROLES:
            payload[role] = hw.wire_rgb(images[role], (224, 224, 3))
            payload[role+"_timestamp"] = stamps[role]
            if args.raw_dir:
                ok, encoded = cv2.imencode(".png", cv2.cvtColor(images[role], cv2.COLOR_RGB2BGR))
                if not ok:
                    raise ValueError(f"Could not encode {role} PNG")
                publish(args.raw_dir / f"{path.stem}-{role}.png", encoded.tobytes())
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **payload)
        publish(path, buffer.getvalue())
        print(json.dumps(dict(path=str(path), head_timestamp=stamps["head"], wrist_timestamp=stamps["wrist"],
                              camera_skew_ms=abs(stamps["head"] - stamps["wrist"])*1000,
                              state_read_start=started, state_read_end=ended, state=state.tolist())), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="Output for frame one; later frames append -0002 etc.")
    p.add_argument("--raw-dir", type=Path, help="Optional native head/wrist PNG directory")
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--client-root", type=Path)
    p.add_argument("--port", default=FOLLOWER)
    p.add_argument("--calibration-id", default="so101-5B8E112959")
    p.add_argument("--task", default=TASK)
    p.add_argument("--max-age-ms", type=float, default=500)
    p.add_argument("--max-skew-ms", type=float, default=100)
    p.add_argument("--timeout", type=float, default=5, help="Fresh-pair timeout per frame in seconds")
    args = p.parse_args()
    if (args.frames < 1 or not args.task.strip() or args.output.suffix != ".npz"
            or not all(math.isfinite(v) and v > 0 for v in (args.max_age_ms, args.max_skew_ms, args.timeout))):
        p.error("Expected a .npz output, positive finite timing limits, positive frame count and nonempty task")
    for n in range(args.frames):
        file = destination(args, n)
        targets = [file] + ([args.raw_dir / f"{file.stem}-{r}.png" for r in ROLES] if args.raw_dir else [])
        if any(t.exists() for t in targets):
            p.error(f"Output already exists for frame {n + 1}")
    hw = open_client(args)
    with ExitStack() as stack:
        robot, controls = connect_readonly(args, hw, stack)
        print(json.dumps({"camera_profile_checks": {r: {"mismatches": c["profile_mismatches"],
                         "missing": c["missing_controls"]} for r, c in controls.items()}}), flush=True)
        capture(args, robot, hw, controls)


if __name__ == "__main__":
    main()
