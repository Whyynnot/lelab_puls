"""Exercise operator decisions, interrupted transfers and restart without devices."""
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from console_control import Console, Conflict, config_values, numeric_grade, read
from console_server import handler_for
import rollout


class Child:
    def __init__(self, folder):
        self.folder = folder
        self.returncode = None
        self.disconnected = False
        (folder / "connected").touch()

    def poll(self):
        if self.returncode is None and (self.folder / "finish-requested").exists():
            report = read(self.folder / "start.json")
            report.update(outcome="captured", receipts=[{"step_index": 0}])
            (self.folder / "terminal-3-head.png").write_bytes(b"frame")
            rollout.dump(self.folder / "captured.json", report)
            self.disconnected = True
            self.returncode = 0
        return self.returncode

    def send_signal(self, sig):
        self.disconnected = True
        self.returncode = 130

    def terminate(self):
        self.send_signal(15)

    def wait(self):
        return self.returncode


class MockRuntime:
    source = "synthetic"
    client_root = "."

    def __init__(self):
        self.children = []
        self.episodes = []
        self.updates = []
        self.fail_archive = False
        self.fail_update_archive = False
        self.flat = False
        self.version = "test-policy"

    def health(self):
        return dict(
            source=self.source,
            sampling_mode="flow_sde",
            configurable_batch=True,
            configurable_epochs=True,
            training_scope="full",
            total_parameters=120,
            trainable_parameters=120,
            archive_format=1,
            policy_version=self.version,
            rtc_guided=dict(fps=30, horizon=25, prediction_steps=50),
        )

    def spawn(self, folder):
        child = Child(folder)
        self.children.append(child)
        return child

    def pose(self, job, *, check_release=False):
        return dict(status="ok", measurement=dict(position=[0, 1, 2, 3, 4, 20], released=True,
                    verified=True, calibration_fingerprint="fixture"))

    def archive(self, folder, report):
        if self.fail_archive:
            self.fail_archive = False
            raise ConnectionError("transfer interrupted")
        self.episodes.append(report)
        return {"path": "/test/" + report["episode_id"]}

    def update(self, request):
        self.updates.append(request)
        return dict(
            status="skipped_zero_variance" if self.flat else "updated",
            policy_version=self.version if self.flat else "next-policy",
            update_id=request["update_id"],
            metrics={},
        )

    def archive_update(self, update_id):
        if self.fail_update_archive:
            self.fail_update_archive = False
            raise ConnectionError("final seal interrupted")
        return {"path": "/test/" + update_id}


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runtime = MockRuntime()
        self.console = Console(self.tmp.name, self.runtime)

    def wait(self, stage):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            view = self.console.view()
            if view["stage"] == stage:
                return view
            time.sleep(0.01)
        self.fail(f"expected {stage}, got {view['stage']} {view.get('error')}")

    def action(self, name, **kwargs):
        # These rollout tests arrange the mandatory group pose before confirming the layout.
        view = self.console.view()
        if (name == "reset" and "record_pose" in view["actions"]
                and kwargs.get("layout_id", view["current_layout_id"]) == view["reset_target_layout_id"]):
            self.console.action(dict(revision=view["revision"], action="record_pose",
                                     layout_id=view["reset_target_layout_id"]))
            self.wait(view["stage"])
        return self.console.action(dict(revision=self.console.view()["revision"], action=name, **kwargs))

    def configure(self, batch=2):
        self.action(
            "configure",
            config=dict(layout="train-a", group_size=2, rollout_batch_size=batch, train_minibatch_size=1),
        )
        self.wait("reset")

    def collect(self):
        if self.console.view()["stage"] == "reset":
            self.action("reset")
        self.assertIsNone(self.console.child)
        self.action("start")
        self.wait("rolling")
        self.action("finish")
        view = self.wait("score")
        self.assertTrue(self.runtime.children[-1].disconnected)
        self.assertEqual(view["images"]["kind"], "terminal")

    def test_two_groups_retries_and_final_reset(self):
        self.configure(4)
        for i, after in enumerate(["reset", "ready", "reset", "completed"]):
            self.collect()
            self.runtime.fail_archive = i == 0
            self.action("score", reward=i * 0.5, label="both", quality=0.3, note="操作员")
            if i == 0:
                failed = self.wait("error")
                self.action("retry")
                self.assertEqual(self.wait(after)["episodes"][-1]["episode_id"], failed["episode_id"])
            if i in (1, 3):
                self.wait("final_reset")
                self.assertEqual(len(self.runtime.updates), 0)
                self.runtime.fail_update_archive = i == 3
                self.action("reset")
            if i == 3:
                self.wait("error")
                self.console = Console(self.tmp.name, self.runtime)
                self.action("retry")
            self.wait(after)
        req = self.runtime.updates[0]
        self.assertEqual(len(self.runtime.updates), 1)
        self.assertEqual(len(req["groups"]), 2)
        self.assertEqual(
            [req[k] for k in ("group_size", "rollout_batch_size", "train_minibatch_size")], [2, 4, 1]
        )
        self.assertEqual([e["episode_index"] for e in self.runtime.episodes], [0, 1, 0, 1])
        self.assertEqual([e["metrics"]["note"] for e in self.runtime.episodes], ["操作员"] * 4)
        self.assertEqual(
            [e.get("final_layout") is not None for e in self.runtime.episodes], [False, True, False, True]
        )
        self.assertEqual(self.console.view()["update"]["policy_version"], "next-policy")

    def test_invalid_retake_and_zero_variance(self):
        self.runtime.flat = True
        self.configure()
        self.collect()
        self.action("score", label="invalid", reward=None)
        self.wait("reset")
        self.collect()
        self.action("score", reward=3)
        self.wait("reset")
        self.collect()
        self.action("score", reward=3)
        self.wait("final_reset")
        self.action("reset")
        done = self.wait("skipped")
        self.assertEqual([e["status"] for e in self.runtime.episodes], ["aborted", "complete", "complete"])
        self.assertEqual([e["episode_index"] for e in self.runtime.episodes], [0, 0, 1])
        self.assertEqual(len(set(e["group_id"] for e in self.runtime.episodes)), 1)
        self.assertTrue(self.runtime.episodes[0]["retry_slot"])
        self.assertEqual(len(done["episodes"]), 3)
        self.assertEqual(done["update"]["policy_version"], "test-policy")

    def test_stale_abort_restart(self):
        self.configure()
        old = self.console.view()["revision"]
        self.action("reset")
        with self.assertRaises(Conflict):
            self.console.action(dict(revision=old, action="start"))
        self.console = Console(self.tmp.name, self.runtime)
        self.wait("reset")
        self.assertEqual(len(self.runtime.children), 0)
        self.action("reset")
        self.action("start")
        self.wait("rolling")
        self.action("abort")
        self.wait("aborted")
        self.assertTrue(self.runtime.children[-1].disconnected)
        self.assertFalse(self.runtime.updates)
        statefile = Path(self.tmp.name) / "console-state.json"
        state = read(statefile)
        rollout.dump(statefile, {**state, "stage": "rolling"})
        self.console = Console(self.tmp.name, self.runtime)
        self.assertEqual(self.wait("error")["retry"], "interrupt")
        self.assertEqual(len(self.runtime.children), 1)

    def test_changed_sampler_prevents_start(self):
        self.configure()
        self.runtime.version = "unexpected"
        self.action("reset")
        self.action("start")
        self.assertTrue(self.wait("aborted")["error"])
        self.assertFalse(self.runtime.children)

    def test_monitor_failure_stops_child_before_recovery(self):
        self.configure()
        self.action("reset")
        persist = self.console.change

        def fail_rolling(stage, **kw):
            if stage == "rolling":
                raise OSError("injected journal error")
            return persist(stage, **kw)

        self.console.change = fail_rolling
        self.action("start")
        self.assertEqual(self.wait("error")["retry"], "capture")
        self.assertTrue(self.runtime.children[-1].disconnected)
        self.action("retry")
        self.wait("aborted")
        self.assertFalse(self.runtime.updates)

    def test_valid_inputs(self):
        for amount in (True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                numeric_grade(dict(reward=amount))
        with self.assertRaises(ValueError):
            config_values(
                dict(layout="train-a", group_size=4, rollout_batch_size=5, train_minibatch_size=1)
            )

    def test_recovery_blocks_all_motion_until_torque_verified(self):
        self.configure()
        self.action("record_pose")
        self.wait("reset")
        self.assertFalse(self.runtime.children)
        verified = False
        calls = []

        def broken(job, *, check_release=False):
            calls.append(check_release)
            if check_release and verified:
                return dict(status="ok", measurement=dict(released=True))
            return dict(status="failed", error="unable to verify release")

        self.runtime.pose = broken
        self.action("return_pose")
        self.assertEqual(self.wait("pose_unconfirmed")["actions"], ["check_release"])
        with self.assertRaises(Conflict):
            self.action("reset")
        self.console = Console(self.tmp.name, self.runtime)
        verified = True
        self.action("check_release")
        self.assertEqual(self.wait("reset")["pose_status"], "failed")
        self.assertEqual(calls, [False, True, True])
        self.assertFalse(self.runtime.children)

    def test_restart_during_return_rechecks_release_without_resuming_motion(self):
        self.configure()
        self.action("record_pose")
        self.wait("reset")
        root = Path(self.tmp.name) / self.console.s["run_id"] / "pose-operations"
        job = next(root.iterdir())
        self.console.change("returning_pose", pose_origin="reset", pose_job=job.name)
        checks = []

        def release(job, *, check_release=False):
            checks.append(check_release)
            return dict(status="ok", measurement=dict(released=True))

        self.runtime.pose = release
        self.console = Console(self.tmp.name, self.runtime)
        state = self.wait("reset")
        self.assertEqual(checks, [True])
        self.assertTrue((job / "stop-requested").is_file())
        self.assertEqual(state["pose_status"], "failed")
        self.assertIsNotNone(state["reset_pose"])
        self.assertFalse(self.runtime.children)

    def test_partial_or_legacy_sampler_rejected_before_capture(self):
        health = self.runtime.health()
        for wrong in ({"training_scope":"lora"},{"trainable_parameters":10},{"total_parameters":0}):
            self.runtime.health = lambda wrong=wrong: {**health, **wrong}
            with self.assertRaisesRegex(ValueError, "全量微调"):
                self.console._sampler()
        self.assertFalse(self.runtime.children)

    def test_ordered_layouts_and_training_epochs(self):
        config = dict(layout_names=["左", "右"], group_size=2, rollout_batch_size=4,
                      train_minibatch_size=2, train_epochs=3)
        self.action("configure", config=config)
        self.wait("reset")
        for i, layout in enumerate(["左", "左", "右", "右"]):
            self.assertEqual(self.console.view()["current_layout_id"], layout)
            self.collect()
            self.action("score", reward=i)
            if i in (1, 3):
                handover = self.wait("final_reset")
                self.assertEqual(handover["reset_target_layout_id"], "右")
                self.assertEqual(handover["reset_target_group_index"], 2)
                self.assertNotIn("start", handover["actions"])
                if i == 1:
                    with self.assertRaises(Conflict):
                        self.action("reset")
                with self.assertRaises(Conflict):
                    self.action("reset", layout_id="左")
                self.action("reset", layout_id="右")
                if i == 1:
                    self.wait("ready")
                    self.assertEqual(len(self.runtime.children), 2)
                    self.assertEqual(self.console.s["initial_layout"], self.runtime.episodes[-1]["final_layout"])
            self.wait(["reset", "ready", "reset", "completed"][i])
        self.assertEqual([e["layout_id"] for e in self.console.view()["episodes"]], ["左", "左", "右", "右"])
        for episode in self.runtime.episodes:
            self.assertEqual(episode["initial_layout"]["layout_id"], episode["layout_id"])
            self.assertEqual(episode["train_epochs"], 3)
        self.assertEqual(self.runtime.updates[0]["layout_names"], ["左", "右"])
        self.assertEqual(self.runtime.updates[0]["train_epochs"], 3)

    def test_restart_during_handover_requires_fresh_reset(self):
        self.configure(4)
        self.collect()
        self.action("score", reward=1)
        self.wait("reset")
        self.collect()
        self.action("score", reward=2)
        self.wait("final_reset")
        self.runtime.fail_archive = True
        self.action("reset")
        self.wait("error")
        self.console = Console(self.tmp.name, self.runtime)
        self.action("retry")
        self.assertEqual(self.wait("reset")["group_index"], 2)
        self.assertIsNone(self.console.s["initial_layout"])
        self.assertEqual(len(self.runtime.children), 2)

    def test_config_migration_and_validation(self):
        legacy = dict(layout=" Old ", group_size=2, rollout_batch_size=4, train_minibatch_size=1)
        default = self.console.view()["config"]
        self.assertEqual((default["group_size"], default["rollout_batch_size"],
                          default["train_minibatch_size"], default["train_epochs"]), (8,32,8,3))
        self.assertEqual(len(default["layout_names"]), 4)
        path = Path(self.tmp.name) / "console-state.json"
        rollout.dump(path, dict(self.console.s, config=legacy))
        self.console = Console(self.tmp.name, self.runtime)
        self.assertEqual(self.console.view()["config"]["layout_names"], ["Old", "Old"])
        self.assertEqual(self.console.view()["config"]["train_epochs"], 2)
        for invalid in (dict(layout_names=["one"]), dict(layout_names=["one", "", "three", "four"]),
                        dict(train_epochs=True), dict(train_epochs=0), dict(train_epochs=1.5)):
            with self.assertRaises(ValueError):
                config_values(dict(default, **invalid))

    def test_http_mutation_guard(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), object)
        self.addCleanup(server.server_close)
        server.RequestHandlerClass = handler_for(self.console, Path(self.tmp.name), server.server_port)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        with urlopen(url + "/api/state") as stream:
            state = json.load(stream)
        headers = {"Content-Type": "application/json", "X-Console-Token": state["token"]}
        for kwargs, code in (
            ({"Origin": "http://foreign.invalid"}, 403),
            ({"X-Console-Token": "wrong"}, 403),
            ({"Host": "foreign.invalid"}, 403),
            ({"Origin": url}, 409),
        ):
            with self.assertRaises(HTTPError) as caught:
                urlopen(
                    Request(
                        url + "/api/action",
                        b'{"action":"start","revision":999}',
                        headers={**headers, **kwargs},
                    )
                )
            self.assertEqual(caught.exception.code, code)


if __name__ == "__main__":
    unittest.main()
