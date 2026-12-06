"""Exercise native RTC action scheduling and exact step attribution with no devices."""
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
import rollout


def load_client():
    for parent in Path(__file__).resolve().parents:
        if (parent / "PI05client/run_hardware_grasp.py").is_file():
            sys.path.insert(0, str(parent / "PI05client"))
            break
    import run_hardware_grasp as hw
    hw.torch.set_num_threads(1)
    return hw


class ReplayRig:
    """Slow, partially tracking actuators make measured and last-sent limits distinguishable."""
    def __init__(self, state=None, head=None, wrist=None):
        self.state = np.zeros(6) if state is None else np.array(state, dtype=float)
        self.head = np.zeros((480,640,3),dtype=np.uint8) if head is None else head
        self.wrist = self.head if wrist is None else wrist
        self.sent = []

    def measured(self):
        return self.state.copy()

    def capture(self):
        return {"state":self.measured(), "head":self.head, "wrist":self.wrist,
                "timestamp":time.time(), "monotonic_ns":time.monotonic_ns()}

    def send(self, target):
        target = np.asarray(target, dtype=float)
        self.sent.append((time.perf_counter(), target.copy()))
        self.state += 0.25 * (target-self.state)
        return target.copy()


def inputs(seconds):
    args = SimpleNamespace(rtc_guided=True, horizon=25, max_step=10., seconds=seconds, steps=9000,
                           timeout=5., hardware=False, url="unused")
    report = dict(group_id=str(uuid4()), episode_id=str(uuid4()), policy_version="fixture-sft",
                  task="stack", source="synthetic", sampling_mode="flow_sde", layout_id="bench", receipts=[])
    return args, report


class RTCControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = load_client()

    def test_guided_merges_keep_model_suffix_and_credit_only_sent_actions(self):
        calls = {}
        rig = ReplayRig()
        args, report = inputs(2.8)

        def sample(url, route, body, timeout):
            self.assertEqual(route, "/sample_chunk")
            self.assertEqual(body["execution_mode"], "rtc_guided")
            rtc = body["rtc"]
            self.assertEqual(rtc["horizon"],25)
            if calls:
                self.assertIn(rtc["parent_chunk_id"],calls)
                parent_raw = calls[rtc["parent_chunk_id"]][1]
                suffix = np.array(rtc["prev_chunk_left_over"])
                self.assertGreater(len(suffix),0)
                np.testing.assert_allclose(suffix, parent_raw[-len(suffix):])
                self.assertGreater(rtc["delay"],0)
            else:
                self.assertIsNone(rtc["prev_chunk_left_over"])
            k = len(calls)
            target = np.repeat((45+k*4+np.arange(50)*0.06)[:,None], 6, axis=1)
            raw = (target-50)/25
            calls[body["chunk_id"]] = (target,raw)
            time.sleep(.11)
            return dict(chunk_id=body["chunk_id"], policy_version=report["policy_version"],
                        sampling_mode=report["sampling_mode"], execution_mode="rtc_guided",
                        actions=target.tolist(), model_actions=raw.tolist(), execution_steps=50,
                        action_interval=1/30)

        with tempfile.TemporaryDirectory() as tmp, patch.object(rollout,"rpc",side_effect=sample), redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            rollout.play(args,self.hw,rig,report,folder)
            receipts = report["receipts"]
            self.assertGreaterEqual(len(calls),2)
            self.assertGreater(len(rig.sent),len(receipts))  # Empty-queue holds never enter the trainer.
            self.assertGreater(np.max([r["sent_target"][0] for r in receipts]),30)
            grouped = defaultdict(list)
            for receipt in receipts:
                cid, index = receipt["chunk_id"], receipt["step_index"]
                np.testing.assert_allclose(receipt["requested_action"], calls[cid][0][index], atol=1e-4)
                self.assertEqual(receipt["video_frame"],sum(len(steps) for steps in grouped.values()))
                grouped[cid].append(index)
            first, second = list(grouped)[:2]
            self.assertEqual(grouped[first][0],0)
            self.assertGreater(grouped[second][0],0)  # Latency-consumed prefix is not credited.
            for steps in grouped.values():
                self.assertEqual(steps,list(range(steps[0],steps[-1]+1)))
            self.assertTrue(all(np.max(np.abs(b[1]-a[1])) <= 10.0001 for a,b in zip(rig.sent,rig.sent[1:])))
            cap = cv2.VideoCapture(str(folder/"views.avi"))
            try:
                self.assertTrue(cap.isOpened())
                self.assertEqual(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)),len(receipts))
            finally:
                cap.release()
            journal = [json.loads(line) for line in (folder/"commands.jsonl").read_text().splitlines()]
            credited = [(r["chunk_id"],r["step_index"]) for r in receipts]
            self.assertEqual([(r["chunk_id"],r["step_index"]) for r in journal if r["event"]=="confirmed"],credited)
            with self.subTest(component="server trainer credit for executed client indices"):
                try:
                    from train_grpo import selected_delta
                except ModuleNotFoundError as exc:
                    if exc.name != "train_grpo":
                        raise
                    self.skipTest("Separate client checkout has no server trainer on PYTHONPATH")
                for steps in grouped.values():
                    torch = self.hw.torch
                    elementwise = torch.zeros((1,50,32), requires_grad=True)
                    policy = SimpleNamespace(logprob=lambda trace: elementwise)
                    old = {"old_logprob":torch.zeros_like(elementwise)}
                    selected_delta(policy,old,steps).backward()
                    expected_mask = torch.zeros_like(elementwise)
                    expected_mask[0,steps,:6] = 1
                    self.assertTrue(torch.equal(elementwise.grad,expected_mask))

    def test_wrong_policy_version_cannot_send_a_sampled_action(self):
        rig = ReplayRig()
        args, report = inputs(1)

        def stale(url, route, body, timeout):
            return dict(chunk_id=body["chunk_id"], policy_version="other", execution_mode="rtc_guided",
                        sampling_mode="flow_sde", actions=[[30]*6]*50, model_actions=[[1]*6]*50,
                        execution_steps=50,action_interval=1/30)

        with tempfile.TemporaryDirectory() as tmp, patch.object(rollout,"rpc",side_effect=stale), redirect_stdout(io.StringIO()):
            with self.assertRaises((RuntimeError, ValueError)):
                rollout.play(args,self.hw,rig,report,Path(tmp))
        self.assertFalse(report["receipts"])
        self.assertTrue(all(np.array_equal(target,np.zeros(6)) for _,target in rig.sent))

    def test_finish_during_refill_does_not_execute_or_credit_late_reply(self):
        rig = ReplayRig()
        args, report = inputs(4)
        chunk_ids = []
        late_finished = threading.Event()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)

            def refill(url, route, body, timeout):
                chunk_ids.append(body["chunk_id"])
                if len(chunk_ids) == 2:
                    (folder/"finish-requested").touch()
                    time.sleep(.15)
                    late_finished.set()
                return dict(chunk_id=body["chunk_id"], policy_version=report["policy_version"],
                            execution_mode="rtc_guided", sampling_mode="flow_sde", actions=[[3]*6]*50,
                            model_actions=[[1]*6]*50, execution_steps=50, action_interval=1/30)

            with patch.object(rollout,"rpc",side_effect=refill):
                rollout.play(args,self.hw,rig,report,folder)
                count=len(rig.sent)
                self.assertTrue(late_finished.wait(2))
                self.assertEqual(len(rig.sent),count)
            self.assertEqual(report["control"]["stop_reason"],"finish_requested")
            self.assertEqual({r["chunk_id"] for r in report["receipts"]},{chunk_ids[0]})


if __name__ == "__main__":
    unittest.main()
