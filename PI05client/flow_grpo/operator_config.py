"""Station-specific settings stored outside the checkout, also visible to WSL user services."""
import json
from pathlib import Path
import re

FILE = Path.home() / ".config/so101-grpo/deployment.json"
settings = json.loads(FILE.read_text()) if FILE.is_file() else {}
client = Path(__file__).resolve().parent.parent
runs = Path(settings.get("runs", "~/.local/share/so101-grpo/runs")).expanduser()
host = settings.get("ssh_host", "sampler.invalid")
user = settings.get("ssh_user", "root")
port = int(settings.get("ssh_port", 22))
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", user) or not 1 <= port <= 65535:
    raise ValueError(f"Invalid SSH endpoint in {FILE}")
target = f"{user}@{host}"
key = Path(settings.get("identity_file", "~/.ssh/id_ed25519")).expanduser()
known = Path(settings.get("known_hosts", "~/.ssh/known_hosts")).expanduser()
follower = settings.get("follower_port", "/dev/serial/by-id/unconfigured-so101-follower")
calibration = settings.get("calibration_id", "unconfigured-so101-follower")
