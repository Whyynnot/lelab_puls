"""Persistent operator workflow for rollout, group pose capture and explicit return."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
import fcntl
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import rollout
import operator_config


BATCH = ("group_size", "rollout_batch_size", "train_minibatch_size")
DEFAULTS = dict(group_size=8, rollout_batch_size=32, train_minibatch_size=8, train_epochs=3,
                layout_names=["train-a", "train-b", "train-c", "train-d"])
LABELS = ("flat", "held", "two", "none", "lower", "upper", "both", "invalid")
ACTIONS = {
    "idle": ["configure"],
    "checking": [],
    "reset": ["reset", "abort"],
    "ready": ["start", "abort"],
    "starting": ["abort"],
    "rolling": ["finish", "abort"],
    "stopping": ["abort"],
    "aborting": [],
    "score": ["score", "abort"],
    "final_reset": ["reset", "abort"],
    "recording_pose": [],
    "returning_pose": ["stop_return"],
    "checking_release": [],
    "pose_unconfirmed": ["check_release"],
    "archiving": [],
    "updating": [],
    "completed": ["configure"],
    "skipped": ["configure"],
    "aborted": ["configure"],
    "error": ["retry"],
}


class Conflict(Exception):
    """Another request already advanced the console."""


def config_values(body):
    legacy_fields = {*BATCH, "layout"}
    if not isinstance(body, dict) or set(body) not in (set(DEFAULTS), legacy_fields):
        raise ValueError("请提交起始状态顺序、三项批量参数和训练轮次")
    group, batch, mini = (body[k] for k in BATCH)
    if (
        any(type(v) is not int for v in (group, batch, mini))
        or not 2 <= group <= 64
        or not group <= batch <= 256
        or batch % group
        or not 1 <= mini <= batch
    ):
        raise ValueError("每组 2–64 回合，每批最多 256 回合且须包含完整组，梯度小批次为 1 至每批回合数")
    groups = batch // group
    if set(body) == legacy_fields:
        # Older consoles recorded one layout for all groups and trained for two epochs.
        layouts, epochs = [body["layout"]] * groups, 2
    else:
        layouts, epochs = body["layout_names"], body["train_epochs"]
    if not isinstance(layouts, list) or len(layouts) != groups:
        raise ValueError(f"请按组顺序填写 {groups} 个起始状态")
    if any(not isinstance(layout, str) or not 1 <= len(layout.strip()) <= 80
           or any(ord(c) < 32 for c in layout) for layout in layouts):
        raise ValueError("每个起始状态名称应为 1–80 个字符")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("训练轮次必须是正整数")
    return dict(group_size=group, rollout_batch_size=batch, train_minibatch_size=mini,
                train_epochs=epochs, layout_names=[layout.strip() for layout in layouts])


def numeric_grade(body):
    label = body.get("label") or None
    quality = body.get("quality")
    note = body.get("note", "")
    if label is not None and label not in LABELS:
        raise ValueError("未知的目视判分选项")
    if not isinstance(note, str) or len(note) > 1000:
        raise ValueError("备注最多 1000 个字符")
    if quality is not None and (type(quality) not in (int, float) or not 0 <= quality <= 1):
        raise ValueError("目视质量须在 0 至 1 之间")
    reward = body.get("reward")
    if label != "invalid" and (type(reward) not in (int, float) or not math.isfinite(reward)):
        raise ValueError("请输入有限数值作为本回合奖励")
    return dict(
        source="operator",
        reward_scheme="operator_numeric_v1",
        valid=label != "invalid",
        reward=None if label == "invalid" else reward,
        label=label,
        visual_quality=quality,
        note=note,
        confirmed_at=rollout.utc(),
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_policy(report, config):
    report.update({k: config[k] for k in (*BATCH, "train_epochs")})
    return report


def watch_parent(expected_parent, interrupt):
    import ctypes
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, interrupt)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != expected_parent:
        raise RuntimeError("Console parent is unavailable")


def child_pose(job, expected_parent, check_release=False):
    # A new console waits here for an interrupted worker to close its serial port.
    with (job / "worker.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        pose_transaction(job, expected_parent, check_release)


def pose_transaction(job, expected_parent, check_release):
    cancelled = threading.Event()
    watch_parent(expected_parent, lambda *_: cancelled.set())
    from pose_reset import PoseCancelled, perform_pose

    spec = read(job / "request.json")
    simulated = spec["source"] == "synthetic"
    sim_file = job.parents[1] / "synthetic-pose.json"
    try:
        def stopped():
            return cancelled.is_set() or (not check_release and (job / "stop-requested").exists())

        record = spec["reference"] or {}
        details = perform_pose(
            "check_release" if check_release else spec["operation"],
            source=spec["source"], client_root=Path(spec["client_root"]),
            target=record.get("position"), expected_calibration=record.get("calibration_fingerprint"),
            cancelled=stopped,
            synthetic_state=read(sim_file)["position"] if simulated and not check_release and sim_file.is_file() else None,
            on_position=(lambda position: rollout.dump(sim_file, {"position": list(map(float, position))})) if simulated else None,
        )
        if not details["verified"] or not details["released"]:
            raise RuntimeError("姿态或扭矩解除未能核验")
        result = {"status": "ok", "measurement": details}
    except PoseCancelled as exc:
        result = {"status": "stopped", "error": str(exc)}
    except Exception as exc:
        result = {"status": "failed", "error": str(exc)}
    rollout.dump(job / ("release-check.json" if check_release else "result.json"), result)


def child_capture(spec_path, expected_parent):
    """Single-use control process. An orphaned child interrupts its own control loop."""
    import cv2
    from manual_station import ManualStation

    def interrupt(*unused):
        raise KeyboardInterrupt()

    watch_parent(expected_parent, interrupt)
    spec, folder = read(spec_path), spec_path.parent
    report = read(folder / "start.json")
    args = SimpleNamespace(**spec["args"])
    rollout.set_sample_wire(args.url,spec.get("rtc_wire"))
    client = Path(args.client_root)
    if not (client / "run_hardware_grasp.py").is_file():
        raise FileNotFoundError("原客户端 run_hardware_grasp.py 不可用")
    sys.path.insert(0, str(client))
    import run_hardware_grasp as hw

    hw.torch.set_num_threads(1)
    hardware = report["source"] == "hardware"
    rig = rollout.HardwareRig(hw, args) if hardware else rollout.SyntheticRig(hw)
    if not hardware:
        sim_file = folder.parents[2] / "synthetic-pose.json"
        if sim_file.is_file():
            rig.state = rollout.vec(read(sim_file)["position"]).copy()
        rig.views = {k: cv2.resize(v, (640, 480)) for k, v in rig.views.items()}
    try:
        with ExitStack() as stack:
            if hardware:
                lockdir = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
                fd = stack.enter_context((lockdir / f"so101-flow-{os.getuid()}.lock").open("a"))
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                rig.connect(stack)
            (folder / "connected").touch(exist_ok=False)
            rollout.play(args, hw, rig, report, folder)
            report["terminal_observation"] = ManualStation(rig).capture_evidence(folder)
            rollout.dump(folder / "terminal_observation.json", report["terminal_observation"])
        report["outcome"] = "captured"
    except KeyboardInterrupt:
        report.update(outcome="aborted", intervened=True, error="操作员中止采集")
    except Exception as exc:
        report.update(outcome="device_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if not hardware:
            rollout.dump(sim_file, {"position": rig.measured().tolist()})
        rollout.dump(folder / "captured.json", report)


class Runtime:
    def __init__(self, url, client_root, source):
        self.url, self.client_root, self.source = url, str(client_root), source
        self.rtc_wire = None

    def health(self):
        health = rollout.rpc(self.url, "/health", timeout=3)
        self.rtc_wire = health.get("rtc_wire")
        return health

    def pose(self, job, *, check_release=False):
        with (job / "pose.log").open("ab") as log:
            flag = "--check-release" if check_release else "--pose"
            subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), flag, str(job),
                            str(os.getpid())], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                           start_new_session=True, check=True)
        return read(job / ("release-check.json" if check_release else "result.json"))

    def spawn(self, folder):
        sampling_url = self.url
        if self.source == "hardware" and self.url.rstrip("/") == "http://127.0.0.1:17455":
            import paced_transport
            if paced_transport.enabled():
                active = read(folder / "start.json")["policy_version"]
                candidate = rollout.rpc(paced_transport.CANDIDATE_URL,"/health",timeout=5)
                if (candidate.get("policy_version") != active or candidate.get("source") != self.source
                        or candidate.get("training_scope") != "full"
                        or candidate.get("rtc_wire") != rollout.rtc_wire.CONTENT_TYPE):
                    raise RuntimeError("采样专线未连接到本批次的全量策略")
                sampling_url = paced_transport.CANDIDATE_URL
                self.rtc_wire = candidate["rtc_wire"]
        args = dict(
            url=sampling_url,
            client_root=self.client_root,
            port=rollout.FOLLOWER,
            calibration_id=operator_config.calibration,
            rtc_guided=True,
            seconds=300,
            steps=9000,
            max_step=10,
            horizon=25,
            timeout=90,
        )
        path = folder / "capture-spec.json"
        rollout.dump(path, {"args": args, "rtc_wire": self.rtc_wire})
        with (folder / "capture.log").open("ab") as out:
            return subprocess.Popen(
                [
                    sys.executable,
                    "-Bu",
                    str(Path(__file__).resolve()),
                    "--child",
                    str(path),
                    str(os.getpid()),
                ],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
            )

    def archive(self, folder, report):
        from archive_client import archive_episode

        rollout.publish(self.url, report, folder)
        result = archive_episode(self.url, folder, report)
        rollout.dump(folder / "archive-result.json", result)
        return result

    def _update_connection(self, call, *args, **kwargs):
        if self.source != "hardware" or self.url.rstrip("/") != "http://127.0.0.1:17455":
            return call(self.url, *args, **kwargs)
        import management_transport
        management_transport.ensure()
        try:
            return call(self.url, *args, **kwargs)
        except (rollout.TransportUnavailable, OSError, HTTPException):
            # The GPU may have already committed this ID after the SSH socket closed.
            management_transport.ensure()
            return call(self.url, *args, **kwargs)

    def update(self, request):
        # Dense updates on a complete real batch can run longer than an hour.
        return self._update_connection(rollout.rpc, "/update", request, timeout=24*60*60)

    def archive_update(self, update_id):
        from archive_client import archive_update

        return self._update_connection(archive_update, update_id)


class Console:
    def __init__(self, root, runtime):
        self.root, self.runtime = Path(root).resolve(), runtime
        self.root.mkdir(parents=True, exist_ok=True)
        self.cv = threading.Condition(threading.RLock())
        self.child = None
        self.pose_worker = None
        self.closing = False
        self.health = {"online": False}
        self.state_file = self.root / "console-state.json"
        self.s = (
            read(self.state_file)
            if self.state_file.exists()
            else {
                "stage": "idle",
                "revision": 0,
                "config": deepcopy(DEFAULTS),
                "run_id": None,
                "episodes": [],
                "group_index": 0,
                "episode_index": 0,
                "batch_episode_index": 0,
                "policy_version": None,
                "error": None,
                "archive": None,
                "update": None,
                "episode_id": None,
                "groups": [],
            }
        )
        if self.s.get("source", self.runtime.source) != self.runtime.source:
            raise ValueError("Console state directory belongs to another source")
        self.s["config"] = config_values(self.s["config"])
        for row in self.s["episodes"]:
            row.setdefault("layout_id", self.s["config"]["layout_names"][row["group_index"] - 1])
        self.s["source"] = self.runtime.source
        self.s.setdefault("group_poses", {})
        self.s.setdefault("pose_status", None)
        # Leave the recorded final reset intact, but require a fresh confirmation
        # before another episode if a restart interrupted the group transition.
        self.s["last_reset"] = None
        if self.s["stage"] in ("starting", "rolling", "stopping", "aborting"):
            self.change("error", error="控制台重启，当前动作已中断。点击重试将归档本回合。", retry="interrupt")
        elif self.s["stage"] in ("checking", "updating", "archiving"):
            stage = self.s["stage"]
            self.change("error", error="上次操作中断，重试可从已保存的记录继续。", retry=stage)
        elif self.s["stage"] == "ready":
            self.change("reset", initial_layout=None, error=None)
        elif self.s["stage"] in ("recording_pose", "returning_pose", "checking_release"):
            # Also covers a restart before the worker opened the bus.
            self._stop_pose()
            self._start_release_check("上次姿态操作中断，本次回位结果未确认。")

    def change(self, stage, **values):
        self.s.update(values, stage=stage, revision=self.s["revision"] + 1)
        rollout.dump(self.state_file, self.s)
        if stage in ("completed", "skipped", "aborted"):
            rollout.dump(self.root / self.s["run_id"] / "run-state.json", self.s)

    def folder(self):
        s = self.s
        return (
            self.root
            / s["run_id"]
            / s["source"]
            / s["groups"][s["group_index"] - 1]
            / f"{s['episode_index']-1}-{s['episode_id']}"
        )

    def _next(self, same_reset=False):
        s = self.s
        g = s["config"]["group_size"]
        n = sum(row["status"] == "complete" for row in s["episodes"])
        group_idx, slot = divmod(n, g)
        if group_idx == len(s["groups"]):
            s["groups"].append(str(uuid4()))
        reset = s.get("last_reset") if same_reset else None
        if reset and (str(group_idx + 1) not in s["group_poses"]
                      or reset.get("layout_id") != s["config"]["layout_names"][group_idx]):
            reset = None
        self.change(
            "ready" if reset else "reset",
            group_index=group_idx + 1,
            episode_index=slot + 1,
            batch_episode_index=n + 1,
            episode_id=str(uuid4()),
            initial_layout=reset,
            final_layout=None,
            grading=None,
            error=None,
            retry=None,
            pose_status=None,
        )

    def _new_report(self):
        s = self.s
        return group_policy(
            dict(
                group_id=s["groups"][-1],
                episode_id=s["episode_id"],
                episode_index=s["episode_index"] - 1,
                policy_version=s["policy_version"],
                layout_id=s["config"]["layout_names"][s["group_index"] - 1],
                task=rollout.TASK,
                source=s["source"],
                started_at=rollout.utc(),
                intervened=False,
                split="train",
                sampling_mode="flow_sde",
                receipts=[],
                metrics={},
                reward=None,
                status="aborted",
                initial_layout=s.get("initial_layout"),
            ),
            s["config"],
        )

    def _start_folder(self):
        f = self.folder()
        f.mkdir(parents=True, exist_ok=True)
        if not (f / "start.json").exists():
            rollout.dump(f / "start.json", self._new_report())
        return f

    def view(self):
        with self.cv:
            s = {
                k: deepcopy(v)
                for k, v in self.s.items()
                if k not in ("groups", "grading", "last_reset", "initial_layout", "final_layout",
                             "group_poses", "pose_job", "pose_origin")
            }
            s["health"] = deepcopy(self.health)
            s["actions"] = self._actions()
            group = s["group_index"]
            layouts = s["config"]["layout_names"]
            s["current_layout_id"] = layouts[group - 1] if group else None
            target_group = self._reset_target_group()
            s["reset_target_group_index"] = target_group
            s["reset_target_layout_id"] = layouts[target_group - 1] if target_group else None
            s["reset_pose"] = deepcopy(self.s["group_poses"].get(str(target_group)))
            s["groups_done"] = (
                len([r for r in s["episodes"] if r["status"] == "complete"]) // s["config"]["group_size"]
            )
            f = self.folder() if s["episode_id"] else None
            s["images"] = {"kind": None, "head": None, "wrist": None}
            if f is not None:
                terminal = (f / "captured.json").exists()
                for role in ("head", "wrist"):
                    file = f / (f"terminal-3-{role}.png" if terminal else f"live-{role}.jpg")
                    if file.is_file():
                        s["images"].update(kind="terminal" if terminal else "live")
                        s["images"][role] = f"/api/image/{s['episode_id']}/{file.name}"
            return s

    def _reset_target_group(self):
        group = self.s["group_index"]
        stage = self.s["stage"]
        if stage in ("recording_pose", "returning_pose", "checking_release", "pose_unconfirmed"):
            stage = self.s["pose_origin"]
        if stage == "final_reset":
            return min(group + 1, len(self.s["config"]["layout_names"]))
        return group

    def _actions(self):
        stage = self.s["stage"]
        if self.closing or (stage == "returning_pose" and self.s["pose_status"] == "stopping"):
            return []
        if stage in ("reset", "final_reset"):
            if str(self._reset_target_group()) not in self.s["group_poses"]:
                return ["record_pose", "abort"]
            return ["return_pose", "reset", "abort"]
        return list(ACTIONS[stage])

    def _stop_pose(self):
        job_id = self.s.get("pose_job")
        if job_id:
            (self.root / self.s["run_id"] / "pose-operations" / job_id / "stop-requested").touch()

    def shutdown(self):
        with self.cv:
            self.closing = True
            self._stop_pose()
            if self.child and self.child.poll() is None:
                self.child.terminate()

    def _begin_pose(self, command, group, layout):
        s = self.s
        job = self.root / s["run_id"] / "pose-operations" / str(uuid4())
        job.mkdir(parents=True)
        origin = s["stage"]
        record = command == "record_pose"
        rollout.dump(job / "request.json", dict(
            operation="record" if record else "restore", source=s["source"],
            client_root=str(self.runtime.client_root), group_index=group, layout_id=layout,
            reference=s["group_poses"].get(str(group)), requested_at=rollout.utc(),
        ))
        self.change("recording_pose" if record else "returning_pose", pose_origin=origin, pose_job=job.name,
                    pose_status=None, error=None)
        self.pose_worker = threading.Thread(target=self._finish_pose, args=(job, record, group, layout, origin),
                                           name="console-pose", daemon=False)
        self.pose_worker.start()

    def _finish_pose(self, job, record, group, layout, origin):
        try:
            result = self.runtime.pose(job)
            status = result["status"]
            if status == "ok":
                measured = result["measurement"]
                if (not measured.get("verified") or not measured.get("released")
                        or not measured.get("calibration_fingerprint")):
                    raise ValueError("姿态或扭矩解除未能核验")
                position = rollout.vec(measured["position"]).tolist()
        except Exception as exc:
            result = {"status": "failed", "error": str(exc)}
            status = "failed"
        with self.cv:
            if status == "failed":
                self._start_release_check(result.get("error") or "姿态操作失败。")
                return
            stopped = self.s["pose_status"] == "stopping" or self.closing
            if status == "ok" and not stopped:
                status = "recorded" if record else "returned"
                if record:
                    self.s["group_poses"][str(group)] = dict(
                        group_index=group, layout_id=layout, position=position, recorded_at=rollout.utc(),
                        calibration_fingerprint=measured["calibration_fingerprint"],
                    )
            elif status == "ok":
                status = "stopped"
            self.change(origin, pose_job=None, pose_status=status, error=None)

    def _start_release_check(self, reason):
        self.change("checking_release", pose_status="failed", pose_failure=reason, error=reason)
        if not self.closing:
            self.pose_worker = threading.Thread(target=self._verify_release, name="console-release", daemon=False)
            self.pose_worker.start()

    def _verify_release(self):
        s = self.s
        job = self.root / s["run_id"] / "pose-operations" / s["pose_job"]
        try:
            result = self.runtime.pose(job, check_release=True)
            if result["status"] != "ok" or not result["measurement"]["released"]:
                raise RuntimeError(result.get("error") or "六个舵机的扭矩状态未确认")
        except Exception as exc:
            with self.cv:
                self.change("pose_unconfirmed", error=f"尚未确认从臂已解除扭矩。{exc}")
            return
        with self.cv:
            self.change(s["pose_origin"], pose_job=None, pose_status="failed", error=s["pose_failure"])

    def image(self, episode_id, name):
        allowed = {
            f"{p}-{r}.{ext}"
            for p, ext in (("terminal-3", "png"), ("live", "jpg"))
            for r in ("head", "wrist")
        }
        with self.cv:
            if name not in allowed or not episode_id or episode_id != self.s.get("episode_id"):
                raise FileNotFoundError()
            return self.folder() / name

    def _async(self, operation):
        threading.Thread(
            target=self._worker, args=(operation,), name=f"console-{operation}", daemon=True
        ).start()

    def _worker(self, operation):
        try:
            getattr(self, "_" + operation)()
        except Exception as exc:
            with self.cv:
                self.change("error", error=f"{type(exc).__name__}: {exc}", retry=operation)

    def _sampler(self):
        health = self.runtime.health()
        caps = health.get("rtc_guided", {})
        total = health.get("total_parameters")
        if (health.get("training_scope") != "full" or type(total) is not int
                or total <= 0 or health.get("trainable_parameters") != total):
            raise ValueError("采样服务尚未启用全量微调，请核对训练范围后重试")
        if (
            health.get("source") != self.runtime.source
            or health.get("sampling_mode") != "flow_sde"
            or [caps.get(k) for k in ("fps", "horizon", "prediction_steps")] != [30, 25, 50]
            or not health.get("configurable_batch")
            or (self.s["config"]["train_epochs"] != 2 and not health.get("configurable_epochs"))
            or health.get("archive_format") != 1
            or not isinstance(health.get("policy_version"), str)
            or not health["policy_version"]
        ):
            raise ValueError("采样服务来源、RTC、批量参数、训练轮次或归档版本不匹配")
        return health

    def _checking(self):
        health = self._sampler()
        with self.cv:
            self.health = {**health, "online": True}
            self.s["policy_version"] = health["policy_version"]
            self._next()

    def _capture(self):
        try:
            health = self._sampler()
        except Exception as exc:
            with self.cv:
                if self.s["stage"] == "aborting":
                    self._aborted("开始动作前已中止")
                else:
                    self.change("reset", error=str(exc))
            return
        with self.cv:
            if health["policy_version"] != self.s["policy_version"]:
                # No device or decision exists for this slot. Earlier slots have
                # already been sealed and must stay bound to their behavior policy.
                self.change("aborted", error="服务端已切换策略，本批结束。请使用当前策略重新配置。")
                return
            if self.s["stage"] == "aborting":
                self._aborted("开始动作前已中止")
                return
            f = self._start_folder()
            # If a launch fails, retry archives an interruption and never relaunches.
            try:
                self.child = self.runtime.spawn(f)
            except Exception as exc:
                self._aborted(str(exc))
                return
            child = self.child
        try:
            while child.poll() is None:
                with self.cv:
                    if self.s["stage"] == "starting" and (f / "connected").exists():
                        self.change("rolling")
                time.sleep(0.08)
        finally:
            # Even a monitor or state-file error must wait for the control
            # process to release its hardware before enabling recovery.
            if child.poll() is None:
                child.terminate()
                child.wait()
            with self.cv:
                self.child = None
        with self.cv:
            cap = read(f / "captured.json") if (f / "captured.json").exists() else {}
            if self.s["stage"] == "aborting" or cap.get("outcome") != "captured":
                self._aborted(cap.get("error", "采集进程已退出，回合无效"))
            else:
                self.change("score")

    def _aborted(self, reason):
        self.s["grading"] = {"valid": False, "reward": None, "source": "operator", "reason": reason}
        self.change("archiving", error=reason)
        self._async("archiving")

    def _interrupt(self):
        with self.cv:
            self._aborted("采集或控制台中断")

    def _archiving(self):
        with self.cv:
            s = self.s
            folder = self._start_folder()
            if not (folder / "episode.json").exists():
                cap = folder / "captured.json"
                report = read(cap if cap.exists() else folder / "start.json")
                outcome = report.pop("outcome", None)
                grade = s["grading"]
                complete = grade["valid"] and outcome == "captured"
                report.update(
                    status="complete" if complete else "aborted",
                    intervened=not complete,
                    metrics=grade,
                    reward=grade["reward"] if complete else None,
                    finished_at=rollout.utc(),
                )
                if not complete:
                    report["error"] = grade.get("reason", "观察无效或操作员中止")
                    if grade.get("label") == "invalid":
                        report["retry_slot"] = True
                if s.get("final_layout"):
                    report["final_layout"] = s["final_layout"]
                    rollout.dump(folder.parent / "final_reset.json", s["final_layout"])
                rollout.dump(folder / "episode.json", report)
            report = read(folder / "episode.json")
        archive = self.runtime.archive(folder, report)
        with self.cv:
            s = self.s
            s["archive"] = archive
            s["episodes"].append(
                dict(
                    group_index=s["group_index"],
                    episode_index=s["episode_index"],
                    episode_id=s["episode_id"],
                    group_id=report["group_id"],
                    layout_id=report["layout_id"],
                    reward=report["reward"],
                    label=report["metrics"].get("label"),
                    status=report["status"],
                    archive=archive.get("path"),
                )
            )
            if report["metrics"].get("label") == "invalid":
                self._next()
            elif report["status"] != "complete":
                self.change("aborted")
            elif s["batch_episode_index"] == s["config"]["rollout_batch_size"]:
                self.change("updating", error=None)
                self._async("updating")
            else:
                self._next(same_reset=bool(s.get("final_layout")))

    def _updating(self):
        with self.cv:
            s = self.s
            root = self.root / s["run_id"]
            request_file = root / "update-request.json"
            if request_file.exists():
                # Retry the exact submitted fields, also across client upgrades.
                request = read(request_file)
            else:
                request = group_policy(
                    dict(
                        update_id=s["update_id"],
                        groups=s["groups"][:],
                        layout_names=s["config"]["layout_names"][:],
                        policy_version=s["policy_version"],
                        source=s["source"],
                        allow_synthetic=s["source"] == "synthetic",
                    ),
                    s["config"],
                )
                rollout.dump(request_file, request)
        path = root / "update-result.json"
        if not path.exists():
            rollout.dump(path, self.runtime.update(request))
        result = read(path)
        archive = self.runtime.archive_update(request["update_id"])
        with self.cv:
            self.health["policy_version"] = result["policy_version"]
            self.change(
                "skipped" if result.get("status") == "skipped_zero_variance" else "completed",
                update=result,
                archive=archive,
                error=None,
            )

    def action(self, body):
        with self.cv:
            s = self.s
            name = body.get("action")
            if type(body.get("revision")) is not int or body["revision"] != s["revision"]:
                raise Conflict("页面状态已变化，请刷新后重试")
            if name not in self._actions():
                raise Conflict("当前阶段不接受此操作")
            if name == "configure":
                config = config_values(body.get("config"))
                rid = str(uuid4())
                (self.root / rid).mkdir()
                rollout.dump(self.root / rid / "config.json", config)
                self.change(
                    "checking",
                    run_id=rid,
                    config=config,
                    episodes=[],
                    groups=[],
                    group_poses={},
                    pose_origin=None,
                    pose_job=None,
                    pose_status=None,
                    final_layout=None,
                    last_reset=None,
                    update_id=str(uuid4()),
                    update=None,
                    error=None,
                    archive=None,
                    policy_version=None,
                    episode_id=None,
                    group_index=0,
                    episode_index=0,
                    batch_episode_index=0,
                    grading=None,
                )
                self._async("checking")
            elif name == "retry":
                op = s["retry"]
                self.change("aborting" if op in ("interrupt", "capture") else op, error=None)
                self._async("interrupt" if op == "capture" else op)
            elif name == "stop_return":
                self._stop_pose()
                self.change("returning_pose", pose_status="stopping")
            elif name == "check_release":
                self._start_release_check(s["pose_failure"])
            elif name in ("reset", "record_pose", "return_pose"):
                target_group = self._reset_target_group()
                layouts = s["config"]["layout_names"]
                target_layout = layouts[target_group - 1]
                changes_layout = target_layout != layouts[s["group_index"] - 1]
                if (changes_layout or "layout_id" in body) and body.get("layout_id") != target_layout:
                    raise Conflict("确认的起始状态与当前复位目标不匹配，请刷新页面")
                if name != "reset":
                    self._begin_pose(name, target_group, target_layout)
                    return self.view()
                marker = {
                    "verified": True,
                    "layout_id": target_layout,
                    "group_index": target_group,
                    "source": "operator",
                    "confirmed_at": rollout.utc(),
                    "group_pose": deepcopy(s["group_poses"][str(target_group)]),
                    "pose_status": s["pose_status"],
                }
                if s["stage"] == "final_reset":
                    self.change("archiving", final_layout=marker, last_reset=marker)
                    self._async("archiving")
                else:
                    self.change("ready", initial_layout=marker, error=None)
            elif name == "start":
                self.change("starting", pose_status=None)
                self._async("capture")
            elif name == "finish":
                (self.folder() / "finish-requested").touch(exist_ok=True)
                self.change("stopping")
            elif name == "score":
                grade = numeric_grade(body)
                if grade["valid"] and s["episode_index"] == s["config"]["group_size"]:
                    self.change("final_reset", grading=grade, pose_status=None)
                else:
                    self.change("archiving", grading=grade)
                    self._async("archiving")
            elif name == "abort":
                if s["stage"] in ("starting", "rolling", "stopping"):
                    if self.child and self.child.poll() is None:
                        self.child.send_signal(signal.SIGINT)
                    self.change("aborting")
                else:
                    self._aborted("操作员中止本采集批次")
            return self.view()


if __name__ == "__main__" and len(sys.argv) == 4:
    if sys.argv[1] == "--child":
        child_capture(Path(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] in ("--pose", "--check-release"):
        child_pose(Path(sys.argv[2]), int(sys.argv[3]), check_release=sys.argv[1] == "--check-release")
