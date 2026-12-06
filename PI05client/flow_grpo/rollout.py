"""Collect a four-episode SO101 Flow-GRPO group over the local SSH tunnel."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import base64
import fcntl
from http.client import HTTPException
import importlib
import json
import math
import os
from pathlib import Path
import operator_config
import signal
import subprocess
import sys
import time
from urllib import error, request
from uuid import uuid4

import cv2
import numpy as np
if __package__:
    from . import rtc_wire
else:
    import rtc_wire


TASK = "pick up the blocks and put them on the top of each other"
FOLLOWER = operator_config.follower
INITIAL = np.array([-6.9, -103.9, 96.7, 74.4, -2.1, 0.67], dtype=np.float32)


class TransportError(RuntimeError):
    pass


class TransportUnavailable(TransportError):
    """No conclusive application response, so the exact request may be retried."""


_packed_samplers = set()


def set_sample_wire(url, media_type):
    url = url.rstrip("/")
    if media_type == rtc_wire.CONTENT_TYPE:
        _packed_samplers.add(url)
    else:
        _packed_samplers.discard(url)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def dump(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        json.dump(payload, out, ensure_ascii=False, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)


def rpc(url, route, body=None, timeout=60):
    endpoint = url.rstrip("/")
    packed = (route in ("/sample_chunk", "/probe") and endpoint in _packed_samplers
              and isinstance(body, dict) and body.get("execution_mode") == "rtc_guided")
    if packed:
        data = rtc_wire.pack_request(body, route)
    else:
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
    for attempt in range(3):
        req = request.Request(endpoint + route, data=data,
                              headers={"Content-Type": rtc_wire.CONTENT_TYPE if packed else "application/json"})
        try:
            with request.urlopen(req, timeout=timeout) as response:
                if response.headers.get_content_type() == rtc_wire.CONTENT_TYPE:
                    payload = rtc_wire.unpack_reply(response.read(rtc_wire.MAX_BYTES + 1))
                else:
                    payload = json.load(response)
                server_timing = response.headers.get("Server-Timing") if route == "/sample_chunk" else None
            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object")
            if route == "/health":
                set_sample_wire(endpoint, payload.get("rtc_wire"))
            if server_timing:
                payload["_server_timing"] = server_timing
            return payload
        except error.HTTPError as exc:
            detail = exc.read(1024).decode(errors="replace")
            if exc.code not in (502, 503, 504):
                raise TransportError(f"{route} HTTP {exc.code}: {detail}") from exc
            if attempt == 2:
                raise TransportUnavailable(f"{route} HTTP {exc.code}: {detail}") from exc
        except (OSError, HTTPException) as exc:
            if attempt == 2:
                raise TransportUnavailable(f"{route} failed: {exc}") from exc
        except ValueError as exc:
            if attempt == 2:
                raise TransportError(f"{route} failed: {exc}") from exc
        time.sleep(0.25 * (attempt + 1))


def vec(values):
    data = np.asarray(values, dtype=np.float64)
    if data.shape != (6,) or not np.isfinite(data).all():
        raise ValueError("Expected six finite SO101 joint values")
    return data


def jpeg(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buffer).decode("ascii")


class SyntheticRig:
    """A deterministic joint follower and two test frames. Opens no devices."""
    def __init__(self, hw):
        from simulate_remote import synthetic_rgb
        self.state = INITIAL.copy()
        self.views = {role: synthetic_rgb(224, 224, i)
                      for i, role in enumerate(("head", "wrist"))}

    def capture(self):
        return {**self.views, "state": self.state.copy(), "timestamp": time.time(), "monotonic_ns": time.monotonic_ns()}

    def measured(self):
        return self.state.copy()

    def send(self, target):
        self.state = np.asarray(target, dtype=np.float32)
        return self.state.copy()


class SyntheticStation:
    def __init__(self, rig):
        self.rig = rig

    def ready(self, layout):
        return {"ready": True, "fixture": "joint_response_only"}

    def reset(self, layout):
        self.rig.state = INITIAL.copy()
        return {"verified": np.array_equal(self.rig.state, INITIAL), "layout_id": layout,
                "fixture": "joint_response_only"}

    def score(self, layout):
        motion = float(np.linalg.norm(self.rig.state - INITIAL))
        return {"valid": True, "reward": motion / (motion + 10.0),
                "fixture": "joint_response_only", "joint_displacement": motion}


class HardwareRig:
    """Use the deployed follower calibration, joint order and camera preprocessing."""
    def __init__(self, hw, args):
        self.hw = hw
        self.args = args
        self.robot = None

    def connect(self, resources):
        hw = self.hw
        port = self.args.port
        if Path(port).resolve(strict=True) != Path(FOLLOWER).resolve(strict=True):
            raise ValueError("Follower port differs from the configured device")
        hw.install_lerobot_camera_defaults()
        cameras = hw.profiles()
        devices = [port] + [cameras[role]["device"] for role in ("head", "wrist")]
        for name in devices:
            path = Path(name).resolve(strict=True)
            probe = subprocess.run(["fuser", str(path)], capture_output=True, text=True)
            if probe.returncode != 1 or probe.stderr.strip():
                raise RuntimeError(f"Device busy or ownership check failed: {path}")
        configs = {
            role: hw.OpenCVCameraConfig(
                index_or_path=hw.camera_source(cameras[role]["device"]), fps=30, width=640,
                height=480, backend=hw.Cv2Backends.V4L2, fourcc="MJPG")
            for role in ("head", "wrist")
        }
        self.robot = hw.SO101Follower(hw.SO101FollowerConfig(
            id=self.args.calibration_id, port=port, use_degrees=True,
            disable_torque_on_disconnect=True,
            max_relative_target=None if getattr(self.args, "rtc_guided", False) else self.args.max_step,
            cameras=configs))
        def close_camera(camera):
            if camera.is_connected:
                camera.disconnect()
        for camera in self.robot.cameras.values():
            resources.callback(close_camera, camera)
        hw.connect_calibrated_follower(self.robot, port)
        # Last registered cleanup runs first, releasing follower torque before cameras.
        resources.callback(self.robot.bus.disconnect, self.robot.config.disable_torque_on_disconnect)
        for camera in self.robot.cameras.values():
            camera.connect()
        hw.configure_and_hold(self.robot)
        if getattr(self.args, "rtc_guided", False):
            # Bus DEGREES = 360 * (ticks - midpoint) / (encoder resolution - 1).
            # Preserve the endpoints of the installed, verified follower calibration.
            half_ranges = []
            for joint in hw.JOINTS[:-1]:
                name = joint.removesuffix(".pos")
                cal = self.robot.bus.calibration[name]
                ticks = self.robot.bus.resolution(self.robot.bus.motors[name].model) - 1
                half_ranges.append((cal.range_max - cal.range_min) * 180 / ticks)
            self.target_low = np.array([-v for v in half_ranges] + [0.0])
            self.target_high = np.array(half_ranges + [100.0])

    def capture_head(self):
        camera = self.robot.cameras["head"]
        camera.read_latest(max_age_ms=500)
        with camera.frame_lock:
            frame, captured = camera.latest_frame, camera.latest_timestamp
        if frame is None or captured is None or time.perf_counter() - captured > 0.5:
            raise TimeoutError("Head camera frame is unavailable or stale")
        return {"rgb": frame, "timestamp": captured, "gripper_pos": float(self.measured()[-1]),
                "camera_id": self.hw.profiles()["head"]["device"]}

    def capture(self):
        frame = self.robot.get_observation()
        return {"state": vec(self.hw.state_vector(frame)), "head": frame["head"],
                "wrist": frame["wrist"], "timestamp": time.time(), "monotonic_ns": time.monotonic_ns()}

    def measured(self):
        values = self.robot.bus.sync_read("Present_Position", num_retry=2)
        return vec([values[name.removesuffix(".pos")] for name in self.hw.JOINTS])

    def send(self, target):
        applied = self.robot.send_action(dict(zip(self.hw.JOINTS, map(float, target))))
        return vec(self.hw.state_vector(applied))


@contextmanager
def camera_video(path):
    # Save one frame per receipt. Receipt timestamps provide physical timing.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (448, 224))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video for writing: {path}")
    try:
        yield writer
    finally:
        writer.release()


def views(hw, observation):
    return [hw.wire_rgb(observation[role], (224, 224, 3)) for role in ("head", "wrist")]


def play(args, hw, rig, report, folder):
    """Network/tensor retry ends before motor I/O. A physical command has no retry."""
    if getattr(args, "rtc_guided", False):
        if __package__:
            from .rtc_rollout import play_rtc
        else:
            from rtc_rollout import play_rtc
        return play_rtc(args, hw, rig, report, folder, rpc=rpc, jpeg=jpeg, views=views, camera_video=camera_video)
    with (folder / "commands.jsonl").open("x", buffering=1) as journal, camera_video(folder / "views.avi") as video:
        captured = rig.capture()
        pair = views(hw, captured)
        start = time.monotonic()
        receipts = report["receipts"]
        while len(receipts) < args.steps and time.monotonic() - start < args.seconds:
            chunk_id = str(uuid4())
            query = {k: report[k] for k in ("group_id", "episode_id", "layout_id", "task",
                                            "source", "policy_version")}
            query.update({k: report[k] for k in ("group_size", "rollout_batch_size", "train_minibatch_size", "train_epochs")
                          if k in report})
            query.update(chunk_id=chunk_id, state=vec(captured["state"]).tolist(),
                           sampling_mode=report["sampling_mode"], head_jpeg=jpeg(pair[0]), wrist_jpeg=jpeg(pair[1]))
            response = rpc(args.url, "/sample_chunk", query, args.timeout)
            if response.get("chunk_id") != chunk_id or response.get("policy_version") != report["policy_version"]:
                raise TransportError("Server returned a different chunk or policy version")
            try:
                actions = np.asarray(response["actions"], dtype=float)
                if actions.ndim != 2 or actions.shape[1] != 6 or not len(actions) or not np.isfinite(actions).all():
                    raise ValueError("Expected a nonempty finite list of 6-joint actions")
                count = int(response["execution_steps"])
                period = float(response["action_interval"])
                if not 1 <= count <= len(actions) or not math.isfinite(period) or not 0.005 <= period <= 1:
                    raise ValueError("Invalid execution horizon or action interval")
            except (KeyError, TypeError, ValueError) as exc:
                raise TransportError(f"Invalid sample_chunk response: {exc}") from exc
            for step_index, requested in enumerate(actions[:min(count, args.horizon)]):
                if len(receipts) >= args.steps or time.monotonic() - start >= args.seconds:
                    break
                before = vec(rig.measured())
                target = before + np.clip(requested - before, -args.max_step, args.max_step)
                target[-1] = np.clip(target[-1], 0, 100)
                record = dict(chunk_id=chunk_id, step_index=step_index,
                              requested_action=requested.tolist(), measured_before=before.tolist(),
                              timestamp=time.time(), monotonic_ns=time.monotonic_ns())
                # An intent without a receipt means execution is unknown, and must not be replayed.
                journal.write(json.dumps(dict(event="intent", target=target.tolist(), **record)) + "\n")
                journal.flush()
                os.fsync(journal.fileno())
                sent = vec(rig.send(target))
                sent_time = time.monotonic()
                record["sent_timestamp"] = time.time()
                time.sleep(max(0, sent_time + period - time.monotonic()))
                captured = rig.capture()
                pair = views(hw, captured)
                record.update(sent_target=sent.tolist(), measured_after=vec(captured["state"]).tolist(),
                              measured_timestamp=captured["timestamp"],
                              clipped=bool(np.any(np.abs(sent - requested) > 1e-4)),
                              video_frame=len(receipts))
                receipts.append(record)
                journal.write(json.dumps(dict(event="confirmed", **record)) + "\n")
                video.write(cv2.cvtColor(np.concatenate(pair, axis=1), cv2.COLOR_RGB2BGR))
        if not receipts:
            raise TransportError("Episode expired before the first action could be executed")


def publish(url, report, folder):
    rpc(url, "/episode", report)
    dump(folder / "published.json", {"acknowledged_at": utc(), "episode_id": report["episode_id"]})


def run_group(args, hw, rig, station, policy_version):
    group_id = str(uuid4())
    source = "hardware" if args.hardware else "synthetic"
    group = args.output_dir / source / group_id
    group.mkdir(parents=True)
    print(f"Group {group_id}  {group}", flush=True)
    for index in range(4):
        eid = str(uuid4())
        folder = group / f"{index}-{eid}"
        folder.mkdir()
        report = dict(group_id=group_id, episode_id=eid, episode_index=index, layout_id=args.layout,
                      policy_version=policy_version, task=args.task, source=source, started_at=utc(),
                       intervened=False, split="holdout" if args.evaluation else "train",
                       sampling_mode="ode" if args.evaluation else "flow_sde",
                       receipts=[], metrics={}, reward=None, status="aborted")
        dump(folder / "start.json", report)
        try:
            reset = station.reset(args.layout)
            report["initial_layout"] = reset
            if not reset.get("verified"):
                raise RuntimeError(f"Layout reset did not pass verification: {reset}")
            with ExitStack() as episode_hardware:
                if args.manual_reset:
                    rig.connect(episode_hardware)
                play(args, hw, rig, report, folder)
                if args.manual_reset:
                    report["terminal_observation"] = station.capture_evidence(folder)
                    dump(folder / "terminal_observation.json", report["terminal_observation"])
                if not args.operator_score:
                    metrics = station.score(args.layout)
            if args.operator_score:
                print(f"回合末端图像：{folder}", flush=True)
                metrics = station.operator_score(args.layout, report["terminal_observation"])
            report["metrics"] = metrics
            if not metrics.get("valid") or not math.isfinite(float(metrics["reward"])):
                raise RuntimeError(f"Unusable scoring observation: {metrics}")
            if index == 3:
                final_reset = station.reset(args.layout)
                report["final_layout"] = final_reset
                dump(group / "final_reset.json", final_reset)
                if not final_reset.get("verified"):
                    raise RuntimeError(f"Final reset did not pass verification: {final_reset}")
            report.update(status="complete", reward=float(metrics["reward"]))
        except KeyboardInterrupt:
            report.update(status="aborted", intervened=True, error="operator interrupted collection")
        except TransportError as exc:
            report.update(status="transport_error", error=str(exc))
        except Exception as exc:
            report.update(status="device_error", error=f"{type(exc).__name__}: {exc}")
        report["finished_at"] = utc()
        dump(folder / "episode.json", report)
        publish(args.url, report, folder)
        print(f"episode {index + 1}/4: {report['status']} reward={report['reward']}", flush=True)
        if report["status"] != "complete":
            raise RuntimeError(f"Group stopped: {report['error']}")
    return group


def collect_and_update(args, hw, rig, station):
    readiness = station.ready(args.layout)
    if not readiness.get("ready"):
        raise SystemExit(f"Station unavailable: {readiness}")
    source = "hardware" if args.hardware else "synthetic"
    mode = "ode" if args.evaluation else "flow_sde"
    health = rpc(args.url, "/health", timeout=args.timeout)
    if (health.get("source"), health.get("sampling_mode")) != (source,mode):
        raise SystemExit("Sampler source or mode differs from requested rollout")
    if getattr(args, "rtc_guided", False):
        caps = health.get("rtc_guided") or {}
        if (caps.get("fps"), caps.get("horizon"), caps.get("prediction_steps")) != (30, 25, 50):
            raise SystemExit("This sampler does not advertise the native 30 Hz / 25 horizon / 50-step RTC contract")
    policy_version = health.get("policy_version")
    if not isinstance(policy_version, str) or not policy_version:
        raise SystemExit("Missing active policy_version in sampler health response")
    with ExitStack() as resources:
        if args.hardware:
            lockdir = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
            lock = resources.enter_context((lockdir / f"so101-flow-{os.getuid()}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not args.manual_reset:
                rig.connect(resources)
        group = run_group(args, hw, rig, station, policy_version)
    if args.update_after_group:
        update = dict(update_id=str(uuid4()), groups=[group.name], policy_version=policy_version,
                      source=source, allow_synthetic=(source=="synthetic"))
        dump(group / "update-request.json",update)
        result = rpc(args.url, "/update", update, timeout=600)
        dump(group / "update-result.json",result)
        print(f"Updated {result['policy_version']}  {result['metrics']}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--hardware", action="store_true")
    mode.add_argument("--probe",type=Path,metavar="OBSERVATION_NPZ",
                      help="Test captured inputs without actuating or creating a training episode")
    mode.add_argument("--republish", type=Path, metavar="EPISODE_JSON",
                      help="Re-send a saved receipt, without loading robot code or opening devices")
    p.add_argument("--url", default="http://127.0.0.1:17449")
    p.add_argument("--output-dir", type=Path, default=Path("flow_runs"))
    p.add_argument("--client-root", type=Path)
    p.add_argument("--task", default=TASK)
    p.add_argument("--layout", dest="layouts", action="append", help="Repeat to rotate between layouts")
    p.add_argument("--groups",type=int,default=1,help="Number of complete four-episode groups to collect")
    p.add_argument("--evaluation", action="store_true", help="Run held-out evaluation with the ODE sampler")
    p.add_argument("--update-after-group", action="store_true", help="Train and activate one adapter after four completed rollouts")
    p.add_argument("--rtc-guided", action="store_true", help="Use native 30 Hz guided queue playback (refill 25, max step 10)")
    p.add_argument("--steps", type=int, help="Maximum control ticks for RTC, or number of actions for synchronous play")
    p.add_argument("--seconds", type=float)
    p.add_argument("--horizon", type=int)
    p.add_argument("--max-step", type=float)
    p.add_argument("--timeout", type=float, default=90)
    p.add_argument("--port", default=FOLLOWER)
    p.add_argument("--calibration-id", default=operator_config.calibration)
    p.add_argument("--station-profile", type=Path)
    p.add_argument("--manual-reset", action="store_true",
                   help="Confirm each layout at the terminal with follower torque released")
    p.add_argument("--operator-score", action="store_true",
                   help="Explicitly grade terminal evidence using categorical labels during manual-reset training")
    p.add_argument("--station-adapter", default="station_adapter",
                   help="Site module exporting make_adapter(hardware_rig); default uses calibrated reset routes")
    args = p.parse_args()
    for name, default in (("steps", 9000 if args.rtc_guided else 300), ("seconds", 300 if args.rtc_guided else 60),
                          ("horizon", 25 if args.rtc_guided else 10), ("max_step", 10 if args.rtc_guided else 2)):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.rtc_guided and (args.horizon != 25 or args.max_step != 10):
        p.error("--rtc-guided follows the native refill horizon 25 and maximum step 10")
    if args.manual_reset and not args.hardware:
        p.error("--manual-reset requires --hardware")
    if args.operator_score and (not args.manual_reset or args.evaluation):
        p.error("--operator-score requires --hardware --manual-reset training")
    if args.evaluation and args.update_after_group:
        p.error("held-out evaluation cannot request an update")
    if args.probe:
        with np.load(args.probe,allow_pickle=False) as obs:
            body = dict(state=vec(obs["state"]).tolist(),task=str(obs["task"].item()),
                        head_jpeg=jpeg(obs["head"]),wrist_jpeg=jpeg(obs["wrist"]))
        print(json.dumps(rpc(args.url,"/probe",body,args.timeout),allow_nan=False))
        return
    if args.republish:
        report = json.loads(args.republish.read_text(encoding="utf-8"))
        publish(args.url, report, args.republish.parent)
        return
    if not (args.groups > 0 and 0 < args.steps <= 108000 and 0 < args.seconds <= 3600 and 1 <= args.horizon <= 50
            and 0 < args.max_step <= 10 and 0 < args.timeout <= 300):
        p.error("Invalid steps, seconds, horizon, max-step, or timeout")
    if args.hardware and not args.operator_score and (not args.station_profile or not args.station_profile.is_file()):
        p.error("Camera-scored hardware requires a calibrated --station-profile")
    roots = ([args.client_root] if args.client_root else []) + list(Path(__file__).resolve().parents)
    candidates = [p for root in roots for p in (root, root / "PI05client")]
    client_root = next((p for p in candidates if (p / "run_hardware_grasp.py").is_file()), None)
    if client_root is None:
        p.error("Pass --client-root pointing at the deployed hwx repository or its PI05client directory")
    sys.path.insert(0, str(client_root))
    import run_hardware_grasp as hw
    hw.torch.set_num_threads(1)
    if args.hardware:
        rig = HardwareRig(hw, args)
        if args.manual_reset:
            from manual_station import ManualStation
            station = ManualStation(rig, None if args.operator_score else args.station_profile)
        else:
            from station import open_station
            station = open_station(args.station_profile, importlib.import_module(args.station_adapter).make_adapter(rig))
    else:
        rig = SyntheticRig(hw)
        station = SyntheticStation(rig)
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, interrupt)
    layouts = args.layouts or ["layout-01"]
    for index in range(args.groups):
        args.layout = layouts[index % len(layouts)]
        collect_and_update(args, hw, rig, station)


if __name__ == "__main__":
    main()
