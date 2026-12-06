"""Play a Flow-SDE or ODE policy on the reference SO-101 client's RTC clock."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import time
from uuid import uuid4

import cv2
import numpy as np


FPS = 30
HORIZON = 25
PREDICTION = 50


def save_preview(folder, observation):
    for role in ("head", "wrist"):
        path = folder / f"live-{role}.jpg"
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(observation[role], cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError(f"Could not encode {role} preview")
        temp = path.with_suffix(".tmp")
        temp.write_bytes(encoded.tobytes())
        os.replace(temp, path)


class GuidedRefill:
    """A single outstanding inference. Only the control thread can modify the queue."""
    def __init__(self, hw, args, report, rpc, jpeg):
        self.hw, self.args, self.report = hw, args, report
        self.rpc, self.jpeg = rpc, jpeg
        self.queue = hw.ActionQueue(hw.RTCConfig(enabled=True, mode="guided", execution_horizon=HORIZON))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rtc-infer")
        self.future = None
        self.turnaround = 1.0
        self.submitted = self.accepted = 0

    def infer(self, state, pair, snapshot, delay, submitted_at):
        parent = snapshot.provenance[0] if snapshot.provenance else None
        leftovers = snapshot.model_actions
        chunk = str(uuid4())
        query = {k: self.report[k] for k in ("group_id", "episode_id", "layout_id", "task", "source",
                                             "policy_version", "sampling_mode")}
        query.update({k: self.report[k] for k in ("group_size", "rollout_batch_size", "train_minibatch_size", "train_epochs")
                      if k in self.report})
        query.update(chunk_id=chunk, execution_mode="rtc_guided", state=state.tolist(),
                     head_jpeg=self.jpeg(pair[0]), wrist_jpeg=self.jpeg(pair[1]),
                     rtc={"horizon": HORIZON, "delay": delay, "parent_chunk_id": parent,
                          "prev_chunk_left_over": leftovers.tolist() if parent else None})
        response = self.rpc(self.args.url, "/sample_chunk", query, self.args.timeout)
        if (response.get("chunk_id") != chunk or response.get("policy_version") != query["policy_version"]
                or response.get("execution_mode") != "rtc_guided" or response.get("sampling_mode") != query["sampling_mode"]
                or response.get("execution_steps") != PREDICTION
                or not math.isclose(float(response["action_interval"]), 1/FPS, abs_tol=1e-6)):
            raise RuntimeError("RTC reply does not match the requested policy, schedule or chunk")
        raw = np.asarray(response["model_actions"], dtype=np.float32)
        canonical = np.asarray(response["actions"], dtype=np.float32)
        if (raw.shape != (PREDICTION,6) or canonical.shape != raw.shape
                or not np.isfinite(raw).all() or not np.isfinite(canonical).all()):
            raise ValueError("Expected finite 50x6 model and canonical RTC actions")
        return (chunk, self.hw.torch.from_numpy(raw), self.hw.torch.from_numpy(canonical),
                time.perf_counter() - submitted_at, snapshot, delay, response.get("_server_timing"))

    def refill(self, observation, pair, events):
        if self.future is not None and self.future.done():
            chunk, raw, canonical, elapsed, snapshot, delay, server_timing = self.future.result()
            measured = max(0, math.ceil(elapsed * FPS))
            accepted = self.queue.merge(raw, canonical, measured, task=self.report["task"],
                                        provenance=chunk, snapshot=snapshot)
            self.turnaround = max(elapsed, self.turnaround / 2)
            self.accepted += int(accepted)
            events.write(json.dumps(dict(chunk_id=chunk, elapsed_s=elapsed, estimated_delay=delay,
                                         measured_delay=measured, accepted=accepted, queued=self.queue.qsize(),
                                         server_timing=server_timing)) + "\n")
            self.future = None
        threshold = max(HORIZON, math.ceil(self.turnaround * FPS) + 2)
        if self.future is not None or self.queue.qsize() > threshold:
            return
        snapshot = self.queue.snapshot()
        available = 0 if snapshot.model_actions is None else len(snapshot.model_actions)
        delay = self.hw.estimate_delay(self.turnaround, 1/FPS, self.hw.ExecutionMode.RTC_GUIDED, 0, available)
        if available:
            delay = min(delay, available, HORIZON, PREDICTION - 1)
        self.submitted += 1
        self.future = self.pool.submit(self.infer, np.asarray(observation["state"]).copy(), pair, snapshot,
                                       delay, time.perf_counter())

    def pop(self):
        # One source chunk owns every row after guided replacement. snapshot-aware
        # merge trims its prefix, so its first surviving row can have a nonzero index.
        index = PREDICTION - self.queue.qsize()
        item = self.queue.get_with_provenance()
        if item is None:
            return None
        action, _, chunk = item
        return chunk, index, action.numpy().astype(float)

    def close(self):
        # Workers own immutable observations and episode-specific UUIDs only.
        # A late reply is never merged, sent to a motor or charged to a new episode.
        self.pool.shutdown(wait=False, cancel_futures=True)


def play_rtc(args, hw, rig, report, folder, *, rpc, jpeg, views, camera_video):
    stream = GuidedRefill(hw, args, report, rpc, jpeg)
    preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rtc-preview")
    preview = None
    receipts = report["receipts"]
    period = 1 / FPS
    low = getattr(rig, "target_low", np.array([-np.inf] * 5 + [0.0]))
    high = getattr(rig, "target_high", np.array([np.inf] * 5 + [100.0]))
    finish = folder / "finish-requested"
    ticks = held = clipped = 0
    pending = None
    try:
        with (folder/"commands.jsonl").open("x", buffering=1) as journal, \
             (folder/"rtc-chunks.jsonl").open("x", buffering=1) as chunks, camera_video(folder/"views.avi") as video:
            initial = rig.capture()
            last_target = np.asarray(initial["state"], dtype=float).copy()
            start = next_tick = next_preview = time.perf_counter()
            report["execution_mode"] = "rtc_guided"
            while True:
                observed = initial if ticks == 0 else rig.capture()
                capture_ns = int(observed.get("monotonic_ns", time.monotonic_ns()))
                state = np.asarray(observed["state"], dtype=float)
                if state.shape != (6,) or not np.isfinite(state).all():
                    raise ValueError("Missing finite six-joint feedback at a control tick")
                pair = views(hw, observed)
                if pending is not None:
                    is_action = "chunk_id" in pending
                    pending.update(measured_after=state.tolist(), measured_timestamp=float(observed["timestamp"]),
                                   measured_monotonic_ns=capture_ns)
                    if is_action:
                        pending["video_frame"] = len(receipts)
                        receipts.append(pending)
                        video.write(cv2.cvtColor(np.concatenate(pair, axis=1), cv2.COLOR_RGB2BGR))
                    journal.write(json.dumps(dict(event="confirmed" if is_action else "hold_confirmed", **pending)) + "\n")
                    pending = None
                now = time.perf_counter()
                if ticks >= args.steps or now-start >= args.seconds or finish.is_file():
                    break
                if now >= next_preview and (preview is None or preview.done()):
                    if preview is not None:
                        preview.result()
                    preview = preview_pool.submit(save_preview, folder,
                                                  {role: observed[role].copy() for role in ("head", "wrist")})
                    next_preview = now + 1.0
                stream.refill(observed, pair, chunks)
                item = stream.pop()
                record = dict(tick=ticks, timestamp=time.time(), monotonic_ns=time.monotonic_ns(),
                              measured_before=state.tolist(), before_monotonic_ns=capture_ns)
                target = last_target.copy()
                if item is None:
                    held += 1
                else:
                    chunk, step, requested = item
                    command = dict(zip(hw.JOINTS, map(float, requested)))
                    previous = dict(zip(hw.JOINTS, map(float, last_target)))
                    limited = hw.clip_target(command, previous)
                    target = np.clip([limited[name] for name in hw.JOINTS], low, high)
                    if np.max(np.abs(target-last_target)) > args.max_step + 1e-5:
                        raise ValueError("Calibrated target interval incompatible with current pose and per-tick limit")
                    record.update(chunk_id=chunk, step_index=step, requested_action=requested.tolist())
                journal.write(json.dumps(dict(event="intent" if item is not None else "hold_intent",
                                              target=target.tolist(), **record)) + "\n")
                journal.flush()
                os.fsync(journal.fileno())
                applied = np.asarray(rig.send(target), dtype=float)
                if applied.shape != (6,) or not np.isfinite(applied).all():
                    raise RuntimeError("Missing actual six-joint command result")
                record.update(sent_target=applied.tolist(), sent_timestamp=time.time(), sent_monotonic_ns=time.monotonic_ns())
                if item is not None:
                    record["clipped"] = bool(np.any(np.abs(applied-requested) > 1e-3))
                    clipped += int(record["clipped"])
                last_target = applied
                pending = record
                ticks += 1
                next_tick += period
                time.sleep(max(0, next_tick-time.perf_counter()))
            elapsed = time.perf_counter() - start
            report["control"] = dict(schedule="rtc_guided", fps=FPS, rtc_horizon=HORIZON, prediction_steps=PREDICTION,
                                     max_step=args.max_step, ticks=ticks, commands_sent=len(receipts), held_commands=held,
                                     clipped_commands=clipped, inferences=stream.submitted, accepted_chunks=stream.accepted,
                                     duration_s=elapsed, effective_hz=ticks/elapsed if elapsed > 0 else 0,
                                     stop_reason="finish_requested" if finish.is_file() else "rollout_window")
            if not receipts:
                raise RuntimeError("RTC episode ended with no executed policy action")
    finally:
        stream.close()
        preview_pool.shutdown(wait=True, cancel_futures=True)
