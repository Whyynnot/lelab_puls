"""Operator-confirmed layout resets with camera or operator terminal rewards."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

if __package__:
    from .station import Station, TagCamera, validate_profile
else:
    from station import Station, TagCamera, validate_profile


def confirmed_at():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def choice(prompt, options, quality_labels=()):
    while True:
        try:
            value = input(prompt).strip().lower()
        except EOFError:
            raise KeyboardInterrupt("operator input closed") from None
        if value in ("stop", "quit", "q"):
            raise KeyboardInterrupt("operator stopped collection")
        words = value.split()
        if len(words) == 1 and words[0] in options:
            return words[0], None
        if len(words) == 2 and words[0] in quality_labels:
            try:
                quality = float(words[1])
            except ValueError:
                quality = None
            if quality is not None and math.isfinite(quality) and 0 <= quality <= 1:
                return words[0], quality
        print("输入 " + " / ".join(options) + "，或输入 STOP 中止。", flush=True)


class ManualStation:
    def __init__(self, rig, profile_path=None):
        self.rig = rig
        self.station = None
        if profile_path is not None:
            profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
            self.station = Station(profile, rig)

    def ready(self, layout):
        if self.station is not None:
            try:
                p = self.station.p
                validate_profile(p, layout)
                self.station.camera = TagCamera(p["tag_camera"], p["block_ids"])
            except (KeyError, TypeError, ValueError, cv2.error) as exc:
                return {"ready": False, "reason": str(exc)}
        return {"ready": True, "reset_source": "operator",
                "score_source": "operator" if self.station is None else "calibrated_camera"}

    def reset(self, layout):
        choice(f"机械臂已断开。请将方块摆回 {layout}、将机械臂置于本组的相同起姿。"
               "确认松扭矩也有稳固支撑，所有人均已离开机械臂工作区。"
               "输入 READY 确认，或输入 STOP 中止：", ("ready",))
        return {"verified": True, "layout_id": layout, "source": "operator",
                "confirmed_at": confirmed_at()}

    def score(self, layout):
        try:
            if self.station is None:
                raise ValueError("Operator-scored episodes require an explicit terminal label")
            return self.station.window(layout)
        except Exception as exc:
            return {"valid": False, "success": False, "reward": None, "reason": str(exc)}

    def capture_evidence(self, folder):
        samples = []
        for index in range(3):
            if index:
                time.sleep(0.35)
            frame = self.rig.capture()
            sample = {"timestamp": float(frame["timestamp"]), "gripper_pos": float(frame["state"][-1])}
            clock = "monotonic_ns" if "monotonic_ns" in frame else "timestamp"
            if clock == "monotonic_ns":
                sample[clock] = frame[clock]
                if type(sample[clock]) is not int or sample[clock] < 0:
                    raise ValueError("Invalid terminal monotonic timestamp")
            if (not math.isfinite(sample["timestamp"]) or not math.isfinite(sample["gripper_pos"])
                    or (samples and (("monotonic_ns" in sample) != ("monotonic_ns" in samples[-1])
                                     or sample[clock] <= samples[-1][clock]))):
                raise ValueError("Invalid terminal timestamp or gripper telemetry")
            for role in ("head", "wrist"):
                rgb = np.asarray(frame[role])
                if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
                    raise ValueError(f"Expected native 640x480 RGB from {role}")
                name = f"terminal-{index + 1}-{role}.png"
                ok = cv2.imwrite(str(folder / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise OSError(f"Could not write {name}")
                sample[role] = name
            samples.append(sample)
        return {"frames": samples}

    def operator_score(self, layout, evidence):
        # These are categorical labels; no physical offsets are inferred.
        grades = {"flat": (1, 0, 0.0), "held": (0, 0, 0.0), "two": (2, 0, 0.25),
                  "none": (3, 1, 1.0), "lower": (3, 2, 2.0),
                  "upper": (3, 2, 2.0), "both": (3, 3, 3.0)}
        print("请依据本回合末端录像、照片和现场观察判分。两层及三层均须稳定且已经松爪撤开。"
              "flat 平铺或倒塔，held 仍被夹住或未撤爪，two 只有两层。"
              "三层塔用 none 两处都偏、lower 仅下方对齐、upper 仅上方对齐、both 两处都齐。"
              "可在 two 或三层标签后注明目测对齐质量 0 至 1，越齐越接近 1，例如 both 0.8。"
              "只输入标签时使用该级基础分。证据不足输入 invalid。", flush=True)
        label, quality = choice("判分：", (*grades, "invalid"), ("two", "none", "lower", "upper", "both"))
        result = {"source": "operator", "reward_scheme": "operator_tower_tier_v1",
                  "layout_id": layout, "label": label, "confirmed_at": confirmed_at(),
                  "visual_quality": quality, "terminal_frame_count": len(evidence["frames"])}
        if label == "invalid":
            return {**result, "valid": False, "reward": None, "success": False,
                    "reason": "operator could not assess terminal state"}
        layers, tier, reward = grades[label]
        if quality is not None:
            reward += (0.24 if label == "two" else 0.49) * quality
        return {**result, "valid": True, "stable_layers": layers, "success": layers == 3,
                "tier": tier, "reward": reward}
