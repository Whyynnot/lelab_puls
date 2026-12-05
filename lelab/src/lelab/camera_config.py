# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Translate native capture settings into LeRobot camera settings."""

from typing import Any

# Locate the shared workspace camera package independently of the launch directory.
import sys as _camera_sys
from pathlib import Path as _CameraPath
for _camera_parent in _CameraPath(__file__).resolve().parents:
    if (_camera_parent / "camera_config" / "camera_config.json").is_file():
        _camera_sys.path.insert(0, str(_camera_parent))
        break

from camera_config import camera_settings, install_lerobot_camera_defaults



def validate_camera_rotations(cameras: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Reject invalid OpenCV rotations without changing the API payload."""
    for name, config in cameras.items():
        if config.get("type", "opencv") != "opencv":
            continue
        rotation = config.get("rotation", 0)
        if type(rotation) is not int or rotation not in (0, 90, 180, 270):
            raise ValueError(f"Camera '{name}' rotation must be an integer: 0, 90, 180, or 270.")
    return cameras


def lerobot_camera_settings(config: dict[str, Any], role: str | None = None) -> dict[str, Any]:
    """Return LeRobot output dimensions and its signed rotation value.

    The API dimensions describe the native capture mode. LeRobot v0.6.0
    dimensions describe the rotated output, so quarter-turns swap them.
    """
    config = camera_settings(config, role)
    validate_camera_rotations({"camera": config})
    settings = config.copy()
    if config.get("type", "opencv") != "opencv":
        return settings

    # Some UVC cameras only offer 30 fps at 640x480 in MJPG; the driver's
    # default YUYV mode can silently clamp to 25 fps and fail LeRobot startup.
    # Keep an explicit user format; treat omitted/null formats consistently
    # across native recording, native rollout, and the FP8 robot worker.
    if settings.get("fourcc") is None:
        settings["fourcc"] = "MJPG"

    rotation = config.get("rotation", 0)
    if rotation in (90, 270):
        settings["width"], settings["height"] = config.get("height"), config.get("width")
    # Preserve omission for legacy CLI payloads. LeRobot defaults to no rotation.
    if "rotation" in config:
        settings["rotation"] = -90 if rotation == 270 else rotation
    return settings
