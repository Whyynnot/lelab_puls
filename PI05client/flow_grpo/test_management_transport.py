"""Unit tests and an opt-in test of supervised SSH recovery on an isolated local port."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import management_transport as link


class ManagementTests(unittest.TestCase):
    def test_remote_listener_is_authoritative_even_if_http_is_busy(self):
        with patch.object(subprocess, "run") as ssh:
            link.start_sampler_if_missing(link.CONTROL)
        script = ssh.call_args.kwargs["input"]
        with patch.object(Path, "read_text", return_value="heading\n0: 0100007F:1D1B 0:0 0A"), \
             patch.object(os, "execv") as start, self.assertRaises(SystemExit) as outcome:
            exec(script, {})
        self.assertEqual(outcome.exception.code, 0)
        start.assert_not_called()
        with patch.object(Path, "read_text", return_value="heading\n0: 0100007F:1D1B 0:0 06"), \
             patch.object(os, "execv") as start:
            exec(script, {})
        self.assertTrue(start.call_args.args[1][-1].endswith("/start_full_sampler.py"))

    def test_standby_respects_legacy_master(self):
        with patch.object(link,"listener",side_effect=["existing ssh", ""]), \
             patch.object(link.time,"sleep") as delay, patch.object(os,"execvp") as replace:
            link.serve()
        delay.assert_called_once_with(2)
        self.assertIn("StrictHostKeyChecking=yes",replace.call_args.args[1])
        self.assertIn("ExitOnForwardFailure=yes",replace.call_args.args[1])

    def test_unknown_listener_refused(self):
        row = 'LISTEN 0 128 127.0.0.1:17455 0.0.0.0:* users:(("other",pid=123,fd=7))'
        with patch.object(link, "listener",return_value=row), self.assertRaises(RuntimeError):
            link.active_control()


def isolate():
    link.PORT = 17595
    link.UNIT = "so101-test-management-recovery.service"
    link.CONTROL = link.RUNTIME / "so101-test-management-recovery" / "ssh.sock"
    link.CONTROLS = (link.CONTROL,)
    link.SCRIPT = Path(__file__).resolve()


def integration():
    isolate()
    def field(name):
        return subprocess.check_output(["systemctl","--user","show",link.UNIT,"--value","-p",name],
                                       text=True).strip()
    if link.listener() or field("LoadState") != "not-found":
        raise RuntimeError("Test port or isolated unit is already in use")
    try:
        first = link.ensure()
        pid = int(field("MainPID"))
        assert first == link.CONTROL and pid > 1
        ssh = [*link.ssh_options(),"-S",str(first),link.HOST]
        with subprocess.Popen([*ssh,"sleep 2 && echo ok"],stdout=subprocess.PIPE) as unrelated:
            assert link.ensure() == first
            assert unrelated.communicate(timeout=10)[0].strip() == b"ok"
        subprocess.run(["systemctl","--user","kill","--kill-whom=main","-s","KILL",link.UNIT],check=True)
        for _ in range(60):
            if int(field("MainPID"))!=pid:
                break
            link.time.sleep(.1)
        assert link.ensure() == first
        new_pid = int(field("MainPID"))
        assert new_pid > 1 and new_pid != pid and int(field("NRestarts")) >= 1
        print("PASS supervised isolated recovery",pid,"->",new_pid,"and simultaneous ensure during busy channel")
    finally:
        subprocess.run(["systemctl","--user","stop",link.UNIT],check=True)
    assert not link.listener()


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        isolate()
        link.serve()
    elif sys.argv[1:] == ["--integration"]:
        integration()
    else:
        unittest.main()
