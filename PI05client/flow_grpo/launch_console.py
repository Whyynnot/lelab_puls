"""Open the local operator service without accessing robot devices."""
import json
import fcntl
from pathlib import Path
import operator_config
import subprocess
import sys
import time
from urllib.request import urlopen

import management_transport
import paced_transport

page = "http://127.0.0.1:17861"
url = "http://127.0.0.1:17455"
project = Path(__file__).resolve().parent
runs = operator_config.runs
python = Path(sys.executable)


def online(address, expected, value=None):
    try:
        with urlopen(address, timeout=2) as response:
            status=json.load(response)
            return expected in status and (value is None or status[expected]==value)
    except (ValueError, OSError):
        return False


def connect_sampler():
    # Several browser activations may arrive while a cold model is loading.
    with (management_transport.RUNTIME / "so101-console-connections.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        control = management_transport.ensure()
        management_transport.start_sampler_if_missing(control)
        if paced_transport.enabled():
            check = subprocess.run(["ssh", "-S", str(paced_transport.CONTROL), "-O", "check", "-p", str(operator_config.port),
                                    management_transport.HOST], capture_output=True, timeout=3)
            if check.returncode:
                paced_transport.candidate()


def main():
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / "console.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-Bu", str(project / "launch_console.py"), "--connections"],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    if not online(page + "/api/state", "stage"):
        runs.mkdir(parents=True, exist_ok=True)
        with (runs / "console.log").open("ab") as log:
            proc = subprocess.Popen([str(python), "-Bu", str(project/"console_server.py"),
                    "--port", "17861", "--url", url, "--runs", str(runs)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        for _ in range(50):
            if online(page + "/api/state", "stage"):
                break
            if proc.poll() is not None:
                break
            time.sleep(.2)
    if not online(page + "/api/state", "stage"):
        sys.exit(f"Could not start the console. See {runs}/console.log")
    print(page)


if __name__ == "__main__":
    if sys.argv[1:] == ['--connections']:
        connect_sampler()
    else:
        main()
