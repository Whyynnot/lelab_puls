"""Send synthetic SO101 observations to a remote PI05 server; never opens hardware."""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from lerobot.inference import ObservationSnapshot, RemoteInferenceConfig
from lerobot.inference.execution import ChunkRequest
from lerobot.policies import ExecutionMode, QueueSnapshot
from lerobot.remote_inference import RemoteClient


def synthetic_rgb(height: int, width: int, view: int) -> np.ndarray:
    """Create a deterministic tabletop-like frame with a red target block."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = (115, 125, 105)
    frame[height // 3 : height * 2 // 3, width // 3 : width * 2 // 3] = (145, 140, 120)
    y0, y1 = height // 2 - height // 12, height // 2 + height // 12
    x0, x1 = width // 2 - width // 12 + view * width // 16, width // 2 + width // 12 + view * width // 16
    frame[y0:y1, max(0, x0) : min(width, x1)] = (220, 30, 30)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp/127.0.0.1:17448")
    parser.add_argument("--mode", choices=("rtc_guided", "chunk"), default="rtc_guided")
    parser.add_argument("--deployment", default="so101-pi05-test")
    parser.add_argument("--task", default="pick up the red block and put it on the plate")
    parser.add_argument("--requests", type=int, default=2, help="Number of requests; 0 runs until interrupted")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between requests")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if args.requests < 0 or args.interval < 0:
        parser.error("--requests and --interval must be nonnegative")

    config = RemoteInferenceConfig(
        endpoint=args.endpoint,
        deployment=args.deployment,
        semantics="so101-checkpoint-units-v1",
        mode=args.mode,
        chunk_merge="append",
        encoding="raw",
        handshake_timeout_s=args.timeout,
        action_timeout_s=args.timeout,
        startup_timeout_s=args.timeout,
    )
    client = RemoteClient.connect(config)
    results: list[dict] = []
    interrupted = False
    try:
        caps = client.capabilities
        expected = {
            "observation.state": (6,),
            "observation.images.wrist": (224, 224, 3),
            "observation.images.head": (224, 224, 3),
        }
        actual = {feature.name: feature.shape for feature in caps.features}
        if actual != expected:
            raise RuntimeError(f"Unexpected server observation schema: {actual}")
        if ExecutionMode(args.mode) not in caps.modes or caps.language:
            raise RuntimeError(f"Unexpected server capabilities: modes={caps.modes}, language={caps.language}")
        client.admit(
            features=caps.features,
            action_feature=caps.action_feature,
            semantics=config.semantics,
            action_interval=caps.action_interval,
            mode=args.mode,
        )
        print(
            f"Connected deployment={args.deployment} instance={client.instance_id}; "
            f"action_shape={caps.action_feature.shape} prediction_steps={caps.prediction_steps} "
            f"execution_steps={caps.execution_steps} interval={caps.action_interval:.4f}s"
        )

        state = np.asarray([-6.9, -103.9, 96.7, 74.4, -2.1, 0.67], dtype=np.float32)
        index = 0
        while args.requests == 0 or index < args.requests:
            observation = ObservationSnapshot(
                {
                    "observation.state": state,
                    "observation.images.wrist": synthetic_rgb(224, 224, 0),
                    "observation.images.head": synthetic_rgb(224, 224, 1),
                },
                time.monotonic(),
                args.task,
                observation_id=uuid4().hex,
            )
            request = ChunkRequest(
                observation=observation,
                continuation=QueueSnapshot(0, 0, 0, None, None, ()),
                request_id=uuid4().hex,
                generation=client.generation,
                mode=ExecutionMode(args.mode),
                delay=0,
                submitted_at=time.monotonic(),
            )
            started = time.monotonic()
            chunk = client.infer(request)
            elapsed = time.monotonic() - started
            actions = chunk.canonical_actions.detach().cpu().numpy()
            steps = caps.prediction_steps if args.mode == "rtc_guided" else caps.execution_steps
            if actions.shape != (steps, *caps.action_feature.shape):
                raise RuntimeError(f"Unexpected action shape: {actions.shape}")
            if not np.isfinite(actions).all():
                raise RuntimeError("Server returned non-finite action values")
            results.append(
                {
                    "request": index + 1,
                    "latency_s": round(elapsed, 4),
                    "shape": list(actions.shape),
                    "first_action": actions[0].astype(float).tolist(),
                    "finite": True,
                }
            )
            print(
                f"request={index + 1}/{args.requests} latency={elapsed:.3f}s "
                f"actions={actions.shape} first={np.round(actions[0], 3).tolist()}",
                flush=True,
            )
            index += 1
            if args.requests == 0:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        interrupted = True
        print("Stopping simulated requests...", flush=True)
    finally:
        client.close()

    report = {
        "result": "stopped" if interrupted else "passed",
        "hardware_opened": False,
        "task": args.task,
        "deployment": args.deployment,
        "instance": client.instance_id,
        "requests": results,
    }
    output = Path(__file__).resolve().parent / "outputs" / "simulated_remote_test.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{'STOPPED' if interrupted else 'PASS'}: {len(results)} synthetic inference(s), report={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
