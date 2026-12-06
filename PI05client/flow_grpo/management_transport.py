"""Supervise the 17455 SSH forward without querying or restarting the training service."""
import os
from pathlib import Path
import operator_config
import re
import subprocess
import sys
import time

HOST = operator_config.target
PORT = 17455
UNIT = "so101-management.service"
RUNTIME = Path(f"/run/user/{os.getuid()}")
CONTROL = RUNTIME / "so101-management" / "ssh.sock"
CONTROLS = (CONTROL, RUNTIME / "so101-grpo-full.sock", RUNTIME / "so101-grpo-direct.sock")
KNOWN = operator_config.known
KEY = operator_config.key
SCRIPT = Path(__file__).resolve()


def ssh_options():
    return ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
            "-i", str(KEY), "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={KNOWN}",
            "-o", "ConnectTimeout=10", "-p", str(operator_config.port)]


def listener():
    return subprocess.check_output(["ss", "-H", "-lntp", f"sport = :{PORT}"], text=True, timeout=3)


def active_control():
    row = listener()
    if not row:
        return None
    if f"127.0.0.1:{PORT} " not in row:
        raise RuntimeError(f"管理端口 {PORT} 被其他监听地址占用")
    match = re.search(r'"ssh",pid=(\d+),', row)
    if not match:
        raise RuntimeError(f"管理端口 {PORT} 被其他进程占用")
    pid = match.group(1)
    for candidate in CONTROLS:
        if candidate.is_socket():
            result = subprocess.run([*ssh_options(), "-S", str(candidate), "-O", "check", HOST],
                                    text=True, capture_output=True, timeout=3)
            if result.returncode == 0 and f"(pid={pid})" in result.stderr:
                return candidate
    return None


def serve():
    # A launcher upgrade can occur while the old master carries a long update.
    # Take over only after that listener disappears, keeping its live streams intact.
    while listener():
        time.sleep(2)
    args = [*ssh_options(), "-N", "-M", "-S", str(CONTROL),
            "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
            "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{PORT}:127.0.0.1:7451", HOST]
    os.execvp(args[0], args)


def ensure(timeout=55):
    """Wait only for an authenticated management SSH master owning the loopback listener."""
    def loaded():
        return subprocess.check_output(["systemctl", "--user", "show", "-p", "LoadState",
                                        "--value", UNIT], text=True, timeout=4).strip() == "loaded"
    if not loaded():
        proc = subprocess.run(["systemd-run", "--user", "--quiet", "--collect", "--unit", UNIT,
                               f"--property=RuntimeDirectory={CONTROL.parent.name}",
                               "--property=RuntimeDirectoryMode=0700", "--property=Restart=always",
                               "--property=RestartSec=3s", "--property=StartLimitIntervalSec=0",
                               "/usr/bin/python3", "-Bu", str(SCRIPT), "serve"],
                              capture_output=True, text=True, timeout=8)
        # Two independent clients may simultaneously ask systemd to start the same unit.
        if proc.returncode and not loaded():
            raise RuntimeError(f"无法启动管理隧道 {UNIT}：{proc.stderr.strip()}")
    deadline = time.monotonic() + timeout
    while True:
        control = active_control()
        if control:
            return control
        if time.monotonic() >= deadline:
            raise TimeoutError(f"管理隧道尚未就绪，请查看 journalctl --user -u {UNIT}")
        time.sleep(.3)


def start_sampler_if_missing(control):
    # A full update can monopolize the HTTP handler for hours. Consult the remote
    # kernel's listener table; an occupied service is left completely alone.
    base = "/root/autodl-tmp/so101-flow"
    script = """
import os
from pathlib import Path
import operator_config
import sys
for table in ('/proc/net/tcp','/proc/net/tcp6'):
    for row in Path(table).read_text().splitlines()[1:]:
        entry = row.split()
        if int(entry[1].split(':')[-1],16) == 7451 and entry[3] == '0A':
            sys.exit(0)
os.execv(sys.executable,[sys.executable,'-Bu','/root/autodl-tmp/so101-flow/full-console/start_full_sampler.py'])
"""
    subprocess.run([*ssh_options(), "-S", str(control), HOST, f"{base}/venv/bin/python -"],
                   input=script, text=True, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        serve()
    elif sys.argv[1:] == ["ensure"]:
        print(ensure())
    else:
        sys.exit("usage: management_transport.py {ensure|serve}")
