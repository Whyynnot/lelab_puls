"""Camera profiles used by the local LeLab and PI05 launchers."""
import json
from functools import wraps
from pathlib import Path

from lelab_camera_config_20261114.restore_cameras import parse_controls, run, validate_values, verify_controls, write_controls

CONFIG_PATH = Path(__file__).with_name("camera_config.json")


def profiles():
    return json.loads(CONFIG_PATH.read_text())["cameras"]


def profile_for(source):
    if source is None:
        return None
    path = Path(f"/dev/video{source}" if str(source).isdigit() else str(source))
    return next((p for p in profiles().values() if Path(p["device"]).resolve() == path.resolve()), None)


def camera_settings(config, role=None):
    if config.get("type", "opencv") != "opencv":
        return config.copy()
    profile = profiles().get(role) or profile_for(config.get("camera_index"))
    return {**(profile["capture"] if profile else {}), **config}


def configure_capture(capture, profile):
    if not capture.isOpened():
        raise RuntimeError("Camera is closed")
    device = profile["device"]
    if profile["expected_card"].lower() not in run(device, "--info").lower():
        raise ValueError(f"Camera identity mismatch at {device}")
    validate_values(profile, parse_controls(run(device, "--list-ctrls")))
    write_controls(device, profile["controls"])
    mismatches, _ = verify_controls(profile["controls"], parse_controls(run(device, "--list-ctrls")))
    if mismatches:
        raise RuntimeError(f"Camera controls on {device} differ from the configured profile: {mismatches}")


def install_lerobot_camera_defaults():
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera

    original = OpenCVCamera._configure_capture_settings
    if getattr(original, "_lelab_profiles", False):
        return

    @wraps(original)
    def configure(camera):
        original(camera)
        profile = profile_for(camera.index_or_path)
        if profile:
            configure_capture(camera.videocapture, profile)

    configure._lelab_profiles = True
    OpenCVCamera._configure_capture_settings = configure
