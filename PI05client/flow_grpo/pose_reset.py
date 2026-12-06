"""Read or restore the calibrated five-joint pose and gripper, without using cameras."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import operator_config
import subprocess
import sys
import time

import numpy as np


JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos")
MOTORS = tuple(j.removesuffix(".pos") for j in JOINTS)
CALIBRATION_ID = operator_config.calibration
PERIOD = 0.05
# First five values are in degrees. Gripper opening is percent of calibrated span.
SPEED = np.array([12.] * 5 + [18.])
TOLERANCE = np.array([2.] * 5 + [3.])
TRACKING_LIMIT = np.array([5.] * 5 + [8.])


class PoseCancelled(RuntimeError):
    """The operator stopped the pose operation."""


def _six(values):
    a = np.asarray(values)
    if a.shape != (6,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("需要五个有限的关节角度和一个有限的夹爪开合读数")
    return a.astype(float)


def _checked(position, rig):
    p = _six(position)
    if np.any(p < rig.low - 1e-6) or np.any(p > rig.high + 1e-6):
        raise ValueError("关节姿态超出当前从臂的标定范围")
    return p


class _Simulator:
    def __init__(self, state, on_position):
        from rollout import INITIAL
        self.state = _six(INITIAL if state is None else state)
        self.low = np.array([-180.] * 5 + [0.])
        self.high = np.array([180.] * 5 + [100.])
        self.fingerprint = "synthetic-so101-degrees-gripper-percent-v1"
        self.on_position = on_position
        self.enabled = False

    def read(self):
        return self.state.copy()

    def hold(self):
        self.enabled = True

    def torque_off(self):
        return not self.enabled

    def send(self, target):
        self.state = target.copy()
        if self.on_position is not None:
            self.on_position(self.state.tolist())

    def release(self):
        self.enabled = False


class _Follower:
    def __init__(self, hw, robot):
        self.hw, self.robot = hw, robot
        self.needs_release = False
        bus = robot.bus
        if tuple(hw.JOINTS) != JOINTS or set(bus.motors) != set(MOTORS):
            raise RuntimeError("从臂关节或顺序与记录格式不符")
        ranges = []
        signature = []
        for name in MOTORS:
            cal = bus.calibration[name]
            motor = bus.motors[name]
            ticks = bus.resolution(motor.model) - 1
            if ticks <= 0 or cal.range_max <= cal.range_min:
                raise ValueError("无效的从臂关节标定")
            ranges.append((cal.range_max - cal.range_min) * 180 / ticks)
            signature.append([name, motor.id, motor.model, ticks, cal.id, cal.drive_mode,
                              cal.homing_offset, cal.range_min, cal.range_max, motor.norm_mode.value])
        self.low = np.array([-v for v in ranges[:5]] + [0.])
        self.high = np.array(ranges[:5] + [100.])
        self.fingerprint = hashlib.sha256(json.dumps(signature).encode()).hexdigest()

    def read(self):
        bus = self.robot.bus
        # The driver's normalized gripper reading clamps at 0/100. Examine its raw
        # encoder as well so an out-of-calibration opening cannot be saved as a limit.
        name = MOTORS[-1]
        gripper = bus.read("Present_Position", name, normalize=False, num_retry=2)
        cal = bus.calibration[name]
        if not cal.range_min <= gripper <= cal.range_max:
            raise ValueError("夹爪编码器读数超出标定范围")
        values = bus.sync_read("Present_Position", num_retry=2)
        return [values[name] for name in MOTORS]

    def torque_off(self):
        flags = self.robot.bus.sync_read("Torque_Enable", normalize=False, num_retry=2)
        return set(flags) == set(MOTORS) and all(value == 0 for value in flags.values())

    def hold(self):
        self.needs_release = True
        self.hw.configure_and_hold(self.robot)

    def send(self, target):
        self.robot.send_action(dict(zip(JOINTS, target.tolist())))

    def release(self):
        self.robot.bus.disable_torque(num_retry=2)
        if not self.torque_off():
            raise RuntimeError("无法确认六个舵机均已释放扭矩，请先检查从臂再进入工位")
        self.needs_release = False


@contextmanager
def _hardware(client_root):
    import fcntl
    from rollout import FOLLOWER

    client = Path(client_root).resolve(strict=True)
    if not (client / "run_hardware_grasp.py").is_file():
        raise FileNotFoundError("找不到已标定的 SO-101 客户端")
    sys.path.insert(0, str(client))
    import run_hardware_grasp as hw

    path = Path(FOLLOWER).resolve(strict=True)
    lockdir = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
    with (lockdir / f"so101-flow-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = subprocess.run(["fuser", str(path)], capture_output=True, timeout=3)
        if busy.returncode != 1 or busy.stderr.strip():
            raise RuntimeError("从臂串口正被使用或无法核对占用状态")
        robot = hw.SO101Follower(hw.SO101FollowerConfig(port=FOLLOWER, id=CALIBRATION_ID,
            use_degrees=True, cameras={}, disable_torque_on_disconnect=False))
        hw.connect_calibrated_follower(robot, FOLLOWER)
        rig = None
        try:
            rig = _Follower(hw, robot)
            yield rig
        finally:
            # Motion attempts release and verify torque before reaching this point.
            # Read-only capture must never change the prior motor state.
            robot.bus.disconnect(disable_torque=bool(rig and rig.needs_release))


def _operate(rig, operation, target, expected_calibration, cancelled, pause, period=PERIOD):
    def check_stop():
        if cancelled():
            raise PoseCancelled("姿态操作已停止")

    check_stop()
    if not rig.torque_off():
        raise RuntimeError("无法确认六个舵机扭矩均已释放，请检查工位")
    info = dict(calibration_id=CALIBRATION_ID, calibration_fingerprint=rig.fingerprint,
                joint_names=list(JOINTS))
    if operation == "check_release":
        return dict(info, verified=True, released=True)
    if operation == "restore" and rig.fingerprint != expected_calibration:
        raise ValueError("当前从臂标定与本组记录不符，请核对记录和标定")
    start = _checked(rig.read(), rig)
    position = start
    steps = 0
    if operation == "record":
        for _ in range(3):
            pause(period)
            check_stop()
            position = _checked(rig.read(), rig)
            if np.any(np.abs(position - start) > TOLERANCE):
                raise RuntimeError("起姿记录期间从臂或夹爪仍在移动，请支撑稳定后记录")
    else:
        goal = _checked(target, rig)
        check_stop()
        try:
            rig.hold()
            position = _checked(rig.read(), rig)
            if np.any(np.abs(position - start) > TRACKING_LIMIT):
                raise RuntimeError("使能扭矩期间姿态发生明显变化，已停止回位")
            base = position
            delta = goal - base
            count = max(1, math.ceil(np.max(np.abs(delta) / (SPEED * PERIOD))))
            deadline = time.monotonic() + count * PERIOD + 4
            settled = 0
            while settled < 3:
                check_stop()
                if time.monotonic() > deadline:
                    raise TimeoutError("从臂未在限定时间内到达起姿")
                command = base + delta * (min(steps + 1, count) / count)
                if np.any(np.abs(command - position) > TRACKING_LIMIT):
                    raise RuntimeError("回位时关节反馈偏离目标，已停止")
                rig.send(command)
                steps += 1
                pause(period)
                check_stop()
                position = _checked(rig.read(), rig)
                if np.any(np.abs(position - command) > TRACKING_LIMIT):
                    raise RuntimeError("回位时关节反馈偏离目标，已停止")
                settled = settled + 1 if steps >= count and np.all(np.abs(position - goal) <= TOLERANCE) else 0
        finally:
            # The startup helper may partially enable torque before raising.
            rig.release()
        # Verify the pose once the supported arm has settled under gravity.
        for _ in range(6):
            pause(period)
            check_stop()
            position = _checked(rig.read(), rig)
            if np.any(np.abs(position - goal) > TOLERANCE):
                raise RuntimeError("释放扭矩后起姿发生偏移，请检查从臂支撑")
    return dict(info, position=position.tolist(), start_position=start.tolist(), steps=steps,
                verified=True, released=True)


def perform_pose(operation, *, source, client_root, target=None, synthetic_state=None,
                 cancelled=lambda: False, expected_calibration=None, on_position=None):
    """Perform one operator-requested action; all trajectory feedback is outside GRPO."""
    if operation not in ("record", "restore", "check_release") or source not in ("hardware", "synthetic"):
        raise ValueError("未知的姿态操作或设备来源")
    if operation == "restore":
        _six(target)
        if not expected_calibration:
            raise ValueError("本组缺少对应的从臂标定标识")
    if source == "synthetic":
        rig = _Simulator(synthetic_state, on_position)
        result = _operate(rig, operation, target, expected_calibration, cancelled, time.sleep, period=0.0125)
    else:
        with _hardware(client_root) as rig:
            result = _operate(rig, operation, target, expected_calibration, cancelled, time.sleep)
    return dict(result, source=source)
