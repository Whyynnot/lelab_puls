"""Manage a dedicated RTC sampling tunnel; 17455 continues to carry archives and updates."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import operator_config
import shlex
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


HOST = operator_config.host
CANDIDATE_URL = "http://127.0.0.1:17474"
MANAGEMENT_URL = "http://127.0.0.1:17455"
RUNS = operator_config.runs
MARKER = RUNS / "paced-sampling.json"
UNIT = "so101-paced-sampler.service"
CONTROL = Path(f"/run/user/{os.getuid()}/so101-paced-sampler.sock")
SCRIPT = Path(__file__).resolve()


def enabled():
    return MARKER.is_file()


def health(url):
    with urlopen(url + "/health", timeout=5) as response:
        info = json.load(response)
    n = info.get("trainable_parameters")
    if (info.get("source") != "hardware" or info.get("training_scope") != "full" or
            type(n) is not int or n <= 0 or n != info.get("total_parameters") or not info.get("policy_version")):
        raise RuntimeError("采样专线未连接到正式全量策略")
    return info


def windows_path(path):
    return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()


def windows_python():
    where = "/mnt/c/Windows/System32/where.exe"
    paths = subprocess.check_output([where, "python.exe"], text=True, errors="replace").splitlines()
    for path in paths:
        if not path.lower().endswith("python.exe") or "\\windowsapps\\" in path.lower():
            continue
        native = subprocess.check_output(["wslpath", "-u", path.strip()], text=True).strip()
        if os.access(native, os.X_OK):
            return native
    raise RuntimeError("找不到可执行的 Windows Python，无法建立 WLAN 采样专线")


def serve():
    known, key = operator_config.known, operator_config.key
    relay = SCRIPT.with_name("autodl_wlan.py")
    for entry in (key, known, relay):
        if not entry.is_file():
            raise FileNotFoundError(f"采样专线缺少 {entry}")
    # Keep credentials and host verification in WSL OpenSSH. Windows only relays encrypted bytes.
    proxy = shlex.join([windows_python(), "-Bu", windows_path(relay), HOST, str(operator_config.port)])
    args = ["ssh", "-F", "/dev/null", "-N", "-M", "-S", str(CONTROL),
            "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-i", str(key),
            "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known}",
            "-o", "ConnectTimeout=40", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            "-o", "ProxyCommand=" + proxy, "-L", "127.0.0.1:17474:127.0.0.1:7451",
            "-p", str(operator_config.port), operator_config.target]
    os.execvp(args[0], args)


def candidate():
    active = ["systemctl", "--user", "is-active", "--quiet", UNIT]
    if subprocess.run(active).returncode:
        # PID 1 supplies the interop endpoint across shell exits and GUI restarts.
        if not Path("/run/WSL/1_interop").is_socket():
            raise RuntimeError("WSL 的长期 Windows 互操作套接字不可用")
        cmd = ["systemd-run", "--user", "--quiet", "--collect", "--unit", UNIT,
               "--setenv=WSL_INTEROP=/run/WSL/1_interop",
               "--property=Restart=on-failure", "--property=RestartSec=5s",
               "/usr/bin/python3", "-Bu", str(SCRIPT), "serve"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode and subprocess.run(active).returncode:
            raise RuntimeError(f"无法启动采样专线：{proc.stderr.strip()}")
    end = time.monotonic() + 55
    error = None
    while time.monotonic() < end:
        try:
            # Check both socket owner and endpoint; an unrelated listener on 17474 is insufficient.
            status = subprocess.run(["ssh", "-S", str(CONTROL), "-O", "check", "-p", str(operator_config.port), operator_config.target],
                                    capture_output=True, timeout=3)
            if status.returncode == 0:
                return health(CANDIDATE_URL)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            error = exc
        time.sleep(.5)
    raise RuntimeError(f"采样专线尚未就绪。请查看 journalctl --user -u {UNIT}。{error or ''}")


def set_active(on, expected, episode):
    if expected == "score" and not episode:
        raise ValueError("评分阶段切换需指定 --expect-episode")
    if on:
        candidate()
    # Acquire the same exclusive lock as console_server before verifying the persisted state.
    # This prevents any race with an operator clicking Start while a route is changed.
    with (RUNS / "console.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("控制台仍在运行。请在待机或指定回合的评分阶段停止网页服务后切换。") from exc
        state_file = RUNS / "console-state.json"
        state = json.loads(state_file.read_bytes()) if state_file.is_file() else {"stage": "idle"}
        if (state.get("stage") != expected or (expected == "score" and state.get("episode_id") != episode)
                or (expected == "idle" and state.get("run_id"))):
            raise RuntimeError("当前回合或阶段已变化，取消切换")
        if on:
            direct, paced = health(MANAGEMENT_URL), health(CANDIDATE_URL)
            if direct["policy_version"] != paced["policy_version"]:
                raise RuntimeError("归档与采样连接指向不同版本")
            if expected == "score" and state.get("policy_version") != direct["policy_version"]:
                raise RuntimeError("本批采集策略与服务器版本已变化，取消切换")
            with tempfile.NamedTemporaryFile(dir=RUNS, delete=False) as tmp:
                temp = Path(tmp.name)
                try:
                    tmp.write(json.dumps({"url":CANDIDATE_URL, "verified_policy":direct["policy_version"]}).encode())
                    tmp.flush()
                    os.fsync(tmp.fileno())
                except BaseException:
                    temp.unlink(missing_ok=True)
                    raise
            try:
                os.replace(temp, MARKER)
            finally:
                temp.unlink(missing_ok=True)
        else:
            MARKER.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for op in ("serve", "candidate", "activate", "deactivate"):
        entry = sub.add_parser(op)
        if op in ("activate", "deactivate"):
            entry.add_argument("--expect-stage", choices=("idle", "score"), required=True)
            entry.add_argument("--expect-episode")
    args = p.parse_args()
    try:
        if args.mode == "serve":
            serve()
        elif args.mode == "candidate":
            print(json.dumps(candidate()))
        else:
            set_active(args.mode == "activate", args.expect_stage, args.expect_episode)
            print("采样专线" + ("已启用" if enabled() else "已停用"))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
