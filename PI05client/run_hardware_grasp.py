"""One real SO101 grasp: local cameras and arm, remote pi05 over Zenoh.

Linux port of the Windows client. The policy stays on robottwin.
This process only captures observations, sends them through the SSH tunnel,
and applies the returned joint targets.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import threading
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.inference import RemoteInferenceConfig
from lerobot.inference.contracts import ObservationSnapshot
from lerobot.inference.execution import ChunkRequest, estimate_delay
from lerobot.policies.chunk import ExecutionMode
from lerobot.policies.rtc.action_queue import ActionQueue, QueueSnapshot
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.remote_inference import RemoteClient
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig


# Locate the shared workspace camera package independently of the launch directory.
import sys as _camera_sys
from pathlib import Path as _CameraPath
for _camera_parent in _CameraPath(__file__).resolve().parents:
    if (_camera_parent / "camera_config" / "camera_config.json").is_file():
        _camera_sys.path.insert(0, str(_camera_parent))
        break

from camera_config import profiles, install_lerobot_camera_defaults

JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
TASK = "pick up the red block and put it on the plate"
# Per control tick. Joints are degrees; gripper is the dataset 0-100 scale.
MAX_STEP = 10.0
SECONDS = 15.0
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "hardware_grasp.json"


def camera_source(value: str) -> int | str:
    """Accept an OpenCV index or a /dev/videoN path."""
    text = value.strip()
    if text.isdigit():
        return int(text)
    name = Path(text).name
    if name.startswith("video") and name.removeprefix("video").isdigit():
        return int(name.removeprefix("video"))
    return text


def pad_to_square(frame: np.ndarray) -> np.ndarray:
    image = np.ascontiguousarray(frame)
    if image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError(f"camera frame shape {image.shape}")
    height, width = image.shape[:2]
    ratio = max(width / 224, height / 224)
    resized_h, resized_w = int(height / ratio), int(width / ratio)
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).float()
    resized = F.interpolate(tensor, size=(resized_h, resized_w), mode="bilinear", align_corners=False)
    resized = resized.round().clamp(0, 255).to(torch.uint8)
    top = (224 - resized_h) // 2
    left = (224 - resized_w) // 2
    padded = F.pad(resized, (left, 224 - resized_w - left, top, 224 - resized_h - top))
    return padded.squeeze(0).permute(1, 2, 0).numpy()


def clip_target(command: dict[str, float], current: dict[str, float]) -> dict[str, float]:
    limited = {}
    for name in JOINTS:
        delta = float(command[name]) - float(current[name])
        delta = max(-MAX_STEP, min(MAX_STEP, delta))
        limited[name] = float(current[name]) + delta
    return limited


def reset_to_initial_pose(robot, initial: dict[str, float], period: float) -> None:
    """Move back to the captured startup pose in bounded, measured steps."""
    if not robot.bus.is_connected or not initial:
        return

    print("Returning arm to its initial pose...", flush=True)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        present = robot.bus.sync_read("Present_Position", num_retry=2)
        current = {f"{name}.pos": float(value) for name, value in present.items()}
        if all(abs(current[name] - initial[name]) <= 1.0 for name in JOINTS):
            print("Arm returned to its initial pose.", flush=True)
            return
        target = clip_target(initial, current)
        robot.send_action(target)
        time.sleep(max(0.05, period))
    raise TimeoutError("Timed out while returning the arm to its initial pose")


def state_vector(observation: dict) -> np.ndarray:
    return np.asarray([float(observation[name]) for name in JOINTS], dtype=np.float32)


def capture_features(robot) -> dict[str, np.ndarray]:
    observation = robot.get_observation()
    return {
        "observation.state": state_vector(observation),
        "observation.images.head": pad_to_square(observation["head"]),
        "observation.images.wrist": pad_to_square(observation["wrist"]),
        "measured": {name: float(observation[name]) for name in JOINTS},
    }


def observation_snapshot(captured: dict, task: str) -> ObservationSnapshot:
    return ObservationSnapshot(
        {
            key: captured[key]
            for key in (
                "observation.state",
                "observation.images.head",
                "observation.images.wrist",
            )
        },
        time.monotonic(),
        task,
        0,
        uuid4().hex,
    )


def run_rtc_control(robot, client, args, period: float, initial: dict[str, float]) -> dict:
    """Play actions at the policy rate while the next guided chunk is in flight.

    The request carries the unconsumed model and canonical actions plus the delay
    estimated from the previous turnaround. The reply replaces the future queue
    after dropping the steps consumed while that request was outstanding.
    """
    mode = ExecutionMode.RTC_GUIDED
    horizon = args.rtc_horizon
    prediction_steps = client.capabilities.prediction_steps
    if not 0 < horizon < prediction_steps:
        raise ValueError(f"--rtc-horizon must be between 1 and {prediction_steps - 1}")
    queue = ActionQueue(RTCConfig(enabled=True, mode="guided", execution_horizon=horizon))
    turnaround = 1.0
    lock = threading.Lock()
    state: dict = {"thread": None, "error": None, "inferences": 0, "accepted": 0}
    sent = 0
    clipped = 0
    held = 0

    def start_request() -> None:
        nonlocal turnaround
        thread = state["thread"]
        if (thread is not None and thread.is_alive()) or state["error"] is not None:
            return
        snapshot = queue.snapshot()
        available = 0 if snapshot.model_actions is None else int(snapshot.model_actions.shape[0])
        with lock:
            last = turnaround
        threshold = max(horizon, math.ceil(last / period) + 2)
        if available > threshold:
            return
        delay = estimate_delay(last, period, mode, 0, available)
        if available:
            delay = min(delay, available, prediction_steps - 1)
        captured = capture_features(robot)
        request = ChunkRequest(
            observation=observation_snapshot(captured, args.task),
            continuation=snapshot,
            request_id=uuid4().hex,
            generation=snapshot.generation,
            mode=mode,
            delay=delay,
            submitted_at=time.monotonic(),
        )
        submitted = time.perf_counter()

        def run() -> None:
            nonlocal turnaround
            try:
                chunk = client.infer(request)
                elapsed = time.perf_counter() - submitted
                measured = max(0, math.ceil(elapsed / period))
                model = chunk.model_actions
                if model is None:
                    raise RuntimeError("RTC response is missing model-space actions")
                accepted = queue.merge(
                    model,
                    chunk.canonical_actions,
                    measured,
                    task=args.task,
                    snapshot=request.continuation,
                )
                with lock:
                    turnaround = max(elapsed, 0.5 * turnaround)
                state["inferences"] += 1
                if accepted:
                    state["accepted"] += 1
                left = queue.snapshot().canonical_actions
                queued = 0 if left is None else int(left.shape[0])
                print(
                    f"inference={state['inferences']} delay={delay} measured={measured} "
                    f"accepted={accepted} infer_ms={elapsed * 1000:.0f} queued={queued}",
                    flush=True,
                )
            except Exception as exc:
                state["error"] = exc

        state["thread"] = threading.Thread(target=run, name="rtc-infer", daemon=True)
        state["thread"].start()

    current = dict(initial)
    started = time.perf_counter()
    next_tick = started
    print(
        f"RTC guided control for {args.seconds:.0f}s at {1 / period:.0f} Hz, refill horizon {horizon}",
        flush=True,
    )
    while time.perf_counter() - started < args.seconds:
        if state["error"] is not None:
            raise state["error"]
        start_request()
        action = queue.get()
        next_tick += period
        if action is None:
            robot.send_action(current)
            held += 1
        else:
            command = action_dict(action)
            target = clip_target(command, current)
            if any(abs(target[name] - command[name]) > 1e-3 for name in JOINTS):
                clipped += 1
            applied = robot.send_action(target)
            current = {name: float(applied[name]) for name in JOINTS}
            sent += 1
        time.sleep(max(0.0, next_tick - time.perf_counter()))
    thread = state["thread"]
    if thread is not None:
        thread.join(timeout=5)
    if state["error"] is not None:
        raise state["error"]
    print(
        f"Grasp window finished inferences={state['inferences']} sent={sent} "
        f"clipped={clipped} held={held}",
        flush=True,
    )
    return {
        "schedule": "rtc_guided",
        "inferences": state["inferences"],
        "accepted_chunks": state["accepted"],
        "commands_sent": sent,
        "clipped_commands": clipped,
        "held_commands": held,
        "final_pose": current,
        "rtc_horizon": horizon,
    }


def action_dict(action: torch.Tensor) -> dict[str, float]:
    values = action.detach().float().cpu().numpy().reshape(-1)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise RuntimeError(f"invalid action {values}")
    return {name: float(values[index]) for index, name in enumerate(JOINTS)}


def main() -> None:
    # Ctrl+C already raises KeyboardInterrupt. Convert common termination
    # signals into the same graceful path so the finally block can reset first.
    def graceful_termination(signum, _frame):
        raise KeyboardInterrupt(f"termination signal {signal.Signals(signum).name}")

    for signal_name in ("SIGTERM", "SIGHUP", "SIGQUIT"):
        termination_signal = getattr(signal, signal_name, None)
        if termination_signal is not None:
            signal.signal(termination_signal, graceful_termination)

    install_lerobot_camera_defaults()
    shared_cameras = profiles()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO101 serial device")
    parser.add_argument("--head-camera", default=shared_cameras["head"]["device"])
    parser.add_argument("--wrist-camera", default=shared_cameras["wrist"]["device"])
    parser.add_argument("--endpoint", default="tcp/127.0.0.1:17448")
    parser.add_argument("--deployment", default="so101-pi05-test")
    parser.add_argument("--semantics", default="so101-checkpoint-units-v1")
    parser.add_argument("--mode", choices=("rtc_guided", "chunk"), default="rtc_guided")
    parser.add_argument(
        "--rtc-horizon",
        type=int,
        default=25,        help="Refill the action queue when fewer than this many steps remain",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    head_camera = camera_source(args.head_camera)
    wrist_camera = camera_source(args.wrist_camera)
    torch.set_num_threads(1)
    robot = SO101Follower(
        SO101FollowerConfig(
            id="SO101",
            port=args.port,
            disable_torque_on_disconnect=True,
            max_relative_target=None,
            use_degrees=True,
            cameras={
                "head": OpenCVCameraConfig(
                    index_or_path=head_camera,
                    fps=30,
                    width=640,
                    height=480,
                    backend=Cv2Backends.V4L2,
                    fourcc="MJPG",
                ),
                "wrist": OpenCVCameraConfig(
                    index_or_path=wrist_camera,
                    fps=30,
                    width=640,
                    height=480,
                    backend=Cv2Backends.V4L2,
                    fourcc="MJPG",
                ),
            },
        )
    )
    sent = 0
    clipped = 0
    inferences = 0
    started = None
    error = None
    initial = None
    final = None
    client = None
    schedule: dict = {"schedule": args.mode}
    try:
        print(
            f"Connecting arm on {args.port} and cameras head={head_camera} wrist={wrist_camera}",
            flush=True,
        )
        robot.bus.connect()
        if not robot.calibration:
            raise RuntimeError(
                "missing calibration file for SO101. Expected "
                "~/.cache/huggingface/lerobot/calibration/robots/so_follower/SO101.json"
            )
        if not robot.is_calibrated:
            print("Motors differ from the saved calibration; writing SO101.json", flush=True)
            robot.bus.disable_torque()
            robot.bus.write_calibration(robot.calibration)
        present = robot.bus.sync_read("Present_Position", num_retry=2)
        robot.bus.sync_write("Goal_Position", present)
        for camera in robot.cameras.values():
            camera.connect()
        robot.configure()
        initial = {f"{name}.pos": float(value) for name, value in present.items()}
        print("Arm holding current pose", json.dumps(initial), flush=True)

        config = RemoteInferenceConfig(
            endpoint=args.endpoint,
            deployment=args.deployment,
            semantics=args.semantics,
            mode=args.mode,
            encoding="jpeg",
            jpeg_quality=85,
            chunk_merge="append",
            action_timeout_s=120,
            handshake_timeout_s=60,
            startup_timeout_s=30,
            refill_seconds=0.5,
        )
        print(f"Admitting remote session at {args.endpoint} mode={args.mode}", flush=True)
        client = RemoteClient.connect(config)
        client.admit(
            features=client.capabilities.features,
            action_feature=client.capabilities.action_feature,
            semantics=config.semantics,
            action_interval=client.capabilities.action_interval,
            mode=config.mode,
        )
        period = client.capabilities.action_interval
        if args.mode == "rtc_guided":
            result = run_rtc_control(robot, client, args, period, initial)
            inferences = result["inferences"]
            sent = result["commands_sent"]
            clipped = result["clipped_commands"]
            final = result["final_pose"]
            schedule = result
        else:
            current = dict(initial)
            print(
                f"Synchronous chunk control for {args.seconds:.0f}s at {1 / period:.0f} Hz",
                flush=True,
            )
            started = time.perf_counter()
            while time.perf_counter() - started < args.seconds:
                captured = capture_features(robot)
                current = captured["measured"]
                request = ChunkRequest(
                    observation=observation_snapshot(captured, args.task),
                    continuation=QueueSnapshot(0, 0, 0, None, None, ()),
                    request_id=uuid4().hex,
                    generation=0,
                    mode=ExecutionMode.CHUNK,
                    delay=0,
                    submitted_at=time.monotonic(),
                )
                began = time.perf_counter()
                chunk = client.infer(request)
                infer_s = time.perf_counter() - began
                inferences += 1
                actions = chunk.canonical_actions[: chunk.execution_steps]
                print(
                    f"inference={inferences} steps={len(actions)} infer_ms={infer_s * 1000:.0f}",
                    flush=True,
                )
                next_tick = time.perf_counter()
                for row in actions:
                    if time.perf_counter() - started >= args.seconds:
                        break
                    next_tick += period
                    target = clip_target(action_dict(row), current)
                    if any(abs(target[name] - action_dict(row)[name]) > 1e-3 for name in JOINTS):
                        clipped += 1
                    applied = robot.send_action(target)
                    current = {name: float(applied[name]) for name in JOINTS}
                    sent += 1
                    time.sleep(max(0, next_tick - time.perf_counter()))
            final = current
            schedule = {
                "schedule": "synchronous_chunk",
                "inferences": inferences,
                "commands_sent": sent,
                "clipped_commands": clipped,
            }
            print(
                f"Grasp window finished inferences={inferences} sent={sent} clipped={clipped}",
                flush=True,
            )
    except Exception as exc:
        error = repr(exc)
        print("GRASP_FAILED", error, flush=True)
        raise
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if robot.bus.is_connected:
            if initial is not None:
                try:
                    reset_to_initial_pose(
                        robot,
                        initial,
                        client.capabilities.action_interval if client is not None else 1 / 30,
                    )
                except BaseException as reset_error:
                    print(f"RESET_FAILED {reset_error!r}", flush=True)
            final_read = None
            try:
                final_read = robot.bus.sync_read("Present_Position", num_retry=2)
            except Exception:
                final_read = None
            if robot.is_connected:
                robot.disconnect()
            else:
                robot.bus.disconnect(robot.config.disable_torque_on_disconnect)
                for cam in robot.cameras.values():
                    if cam.is_connected:
                        cam.disconnect()
            if final_read is not None:
                final = {f"{name}.pos": float(value) for name, value in final_read.items()}
        args.output.write_text(
            json.dumps(
                {
                    **schedule,
                    "task": args.task,
                    "seconds": args.seconds,
                    "port": args.port,
                    "head_camera": args.head_camera,
                    "wrist_camera": args.wrist_camera,
                    "endpoint": args.endpoint,
                    "mode": args.mode,
                    "inferences": inferences,
                    "commands_sent": sent,
                    "clipped_commands": clipped,
                    "initial_pose": initial,
                    "final_pose": final,
                    "error": error,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
