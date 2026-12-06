"""Compare unattended SO101 towers on reserved layouts using local rollout evidence."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics


def discover(root):
    if not root.is_dir():
        raise ValueError(f"Missing run directory: {root}")
    final = sorted(root.rglob("episode.json"))
    unfinished = [p for p in sorted(root.rglob("start.json")) if not (p.parent / "episode.json").is_file()]
    for path in [*final, *unfinished]:
        report = json.loads(path.read_text(encoding="utf-8"))
        if path.name == "start.json":
            report["status"] = "unfinished"
        yield path, report


def video_frames(path, receipts):
    import cv2
    if not receipts or [r.get("video_frame") for r in receipts] != list(range(len(receipts))):
        raise ValueError("missing or nonconsecutive receipt video_frame indices")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("missing or unreadable views.avi")
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (224, 448, 3):
                raise ValueError("unexpected paired-camera video dimensions")
            count += 1
    finally:
        capture.release()
    if count != len(receipts):
        raise ValueError("decoded video length differs from receipt count")
    return count


def elapsed(report):
    start, end = [datetime.fromisoformat(report[k].replace("Z", "+00:00")) for k in ("started_at", "finished_at")]
    if start.tzinfo is None or end.tzinfo is None or end < start:
        raise ValueError("invalid wall-clock interval")
    return (end - start).total_seconds()


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def stats(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    data = sorted(values)
    # Nearest-rank p95 remains defined when only one episode has a measurement.
    return {"n": len(data), "mean": statistics.mean(data), "median": statistics.median(data),
            "p95": data[math.ceil(0.95 * len(data)) - 1]}


def alignment_audit(metrics):
    tolerance = metrics.get("alignment_tolerance_mm")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid alignment tolerance")
    interfaces = metrics.get("interfaces")
    offsets = metrics["offsets_mm"]
    if not isinstance(interfaces, list) or len(interfaces) != len(offsets):
        raise ValueError("interface count differs from the stable layer count")
    order, errors, aligned = [], [], 0
    for link, offset in zip(interfaces, offsets):
        if not isinstance(link, dict):
            raise ValueError("invalid interface record")
        lower, upper = link.get("lower"), link.get("upper")
        if (not all(isinstance(x, str) and x for x in (lower, upper))
                or (order and lower != order[-1]) or upper == lower or upper in order):
            raise ValueError("interfaces do not describe consecutive distinct blocks")
        if not order:
            order.append(lower)
        order.append(upper)
        values = [link.get(k) for k in ("center_offset_mm", "alignment_error_mm", "quality")]
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values):
            raise ValueError("invalid interface measurement")
        center, error, quality = values
        if (center != offset or quality > 1 or type(link.get("aligned")) is not bool
                or link["aligned"] != (error <= tolerance)):
            raise ValueError("inconsistent interface offset, quality or alignment flag")
        errors.append(error)
        aligned += int(link["aligned"])
    if order and "block_order" in metrics and order != metrics["block_order"]:
        raise ValueError("interface order differs from recorded block order")
    tier = metrics.get("tier")
    if (type(metrics.get("aligned_interfaces")) is not int or metrics["aligned_interfaces"] != aligned
            or type(tier) is not int or tier != (1 + aligned if metrics["success"] else 0)):
        raise ValueError("alignment count or tier differs from the observed interfaces")
    return tier, errors


def inspect(path, report):
    entry = dict(status=report["status"], initial=None, final=None, invalid=None, action_frames=0)
    for phase in ("initial", "final"):
        value = report.get(phase + "_layout", {}).get("verified")
        if type(value) is bool:
            entry[phase] = value
    if entry["status"] != "complete":
        if entry["initial"] is False:
            entry["invalid"] = "initial_reset_failed"
        elif entry["final"] is False:
            entry["invalid"] = "final_reset_failed"
        elif report.get("metrics", {}).get("valid") is False:
            entry["invalid"] = "unobservable_score"
        else:
            entry["invalid"] = entry["status"]
        return entry
    if entry["initial"] is not True or (report.get("episode_index") == 3 and entry["final"] is not True):
        entry["invalid"] = "reset_unverified"
        return entry
    if type(report.get("intervened")) is not bool:
        entry["invalid"] = "intervention_unknown"
        return entry
    m = report.get("metrics", {})
    levels, offsets = m.get("stable_layers"), m.get("offsets_mm")
    if (m.get("valid") is not True or type(m.get("success")) is not bool or type(levels) is not int
            or not 0 <= levels <= 3 or m["success"] != (levels == 3)
            or not isinstance(offsets, list) or len(offsets) != max(0, levels - 1)
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in offsets)
            or type(report.get("reward")) not in (int, float) or not math.isfinite(report["reward"])):
        entry["invalid"] = "invalid_score"
        return entry
    if m.get("reward_scheme") == "tower_alignment_v1":
        try:
            entry["tier"], entry["alignment_errors"] = alignment_audit(m)
        except ValueError as exc:
            entry.update(invalid="invalid_score", detail=str(exc))
            return entry
    try:
        seconds = elapsed(report)
    except (KeyError, ValueError, TypeError, AttributeError):
        entry["invalid"] = "invalid_episode_time"
        return entry
    try:
        entry["action_frames"] = video_frames(path.parent / "views.avi", report.get("receipts", []))
    except (ValueError, TypeError, AttributeError) as exc:
        entry.update(invalid="invalid_video", detail=str(exc))
        return entry
    entry.update(seconds=seconds, offsets=offsets, intervened=report["intervened"], success=m["success"])
    return entry


def summarize(entries):
    valid = [e for e in entries if e["invalid"] is None]
    independent = [e for e in valid if not e["intervened"]]
    wins = sum(e["success"] for e in independent)
    tiers = Counter(e.get("tier", "unknown") for e in independent)
    errors = [e["alignment_errors"] for e in independent if "alignment_errors" in e]
    resets = [e[key] for e in entries for key in ("initial", "final") if e[key] is not None]
    return dict(attempts=len(entries), valid=len(valid), intervened_valid=len(valid)-len(independent),
                status=dict(Counter(e["status"] for e in entries)),
                invalid_by_reason=dict(Counter(e["invalid"] for e in entries if e["invalid"])),
                unassisted_success_per_evaluable=ratio(wins, len(valid)),
                unassisted_success_per_attempt=ratio(wins, len(entries)),
                unassisted_tier_counts={str(t): tiers[t] for t in (0, 1, 2, 3, "unknown")},
                bottom_middle_offset_mm=stats([e["offsets"][0] for e in independent if len(e["offsets"]) >= 1]),
                middle_top_offset_mm=stats([e["offsets"][1] for e in independent if len(e["offsets"]) == 2]),
                bottom_middle_alignment_error_mm=stats([x[0] for x in errors if x]),
                middle_top_alignment_error_mm=stats([x[1] for x in errors if len(x) == 2]),
                reset_verified_per_observed_result=ratio(sum(resets), len(resets)),
                missing_initial_reset_result=sum(e["initial"] is None for e in entries),
                elapsed_valid_s=stats([e["seconds"] for e in valid]),
                decoded_valid_video_frames=sum(e["action_frames"] for e in valid))


def evaluate(root, layouts, sft_version, adapter_version, training_roots=()):
    if not layouts or sft_version == adapter_version:
        raise ValueError("Specify distinct SFT and adapter policy versions and at least one reserved layout")
    versions = {sft_version: "sft", adapter_version: "adapter"}
    layouts = sorted(set(layouts))
    training_groups, training_ids = set(), set()
    for train_root in training_roots:
        for path, r in discover(train_root):
            if r.get("source") == "hardware":
                if r.get("layout_id") in layouts:
                    raise ValueError(f"Reserved layout appears in supplied training runs: {path}")
                training_groups.add(r.get("group_id"))
                training_ids.add(r.get("episode_id"))
    rows = {(key, lay): [] for key in versions for lay in layouts}
    skipped, identities, groups, invalid = Counter(), {}, {}, []
    tasks = set()
    for path, report in discover(root):
        source = report.get("source")
        layout, split = report.get("layout_id"), report.get("split")
        group, eid = report.get("group_id"), report.get("episode_id")
        if source != "hardware":
            skipped["nonhardware"] += 1
            continue
        if split == "train":
            if layout in layouts:
                raise ValueError(f"Reserved layout reused in hardware training: {path}")
            training_ids.add(eid)
            training_groups.add(group)
        if layout not in layouts or split != "holdout":
            if layout in layouts and split is None:
                raise ValueError(f"Unlabeled hardware run on reserved layout: {path}")
            skipped["other_layout_or_split"] += 1
            continue
        version = report.get("policy_version")
        if version not in versions or report.get("sampling_mode") != "ode":
            skipped["other_policy_or_sampler"] += 1
            continue
        if not isinstance(group, str) or not group or not isinstance(eid, str) or not eid:
            raise ValueError(f"Missing run identity: {path}")
        task = report.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"Missing evaluation task: {path}")
        tasks.add(task)
        if len(tasks) > 1:
            raise ValueError("Evaluation reports use different task instructions")
        fingerprint = hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).digest()
        if eid in identities:
            if fingerprint != identities[eid]:
                raise ValueError(f"Conflicting duplicate episode {eid}: {path}")
            skipped["identical_duplicate"] += 1
            continue
        identities[eid] = fingerprint
        if groups.setdefault(group, (version, layout)) != (version, layout):
            raise ValueError(f"Mixed layout or policy in evaluation group {group}")
        entry = inspect(path, report)
        rows[version, layout].append(entry)
        if entry["invalid"]:
            invalid.append(dict(episode_id=eid, policy_version=version, layout_id=layout,
                                status=entry["status"], reason=entry["invalid"],
                                detail=entry.get("detail", report.get("error"))))
    if groups.keys() & training_groups or identities.keys() & training_ids:
        raise ValueError("Training and evaluation share an episode or group ID")
    results = {}
    for version, label in versions.items():
        grouped = {lay: summarize(rows[version, lay]) for lay in layouts}
        rates = [s["unassisted_success_per_evaluable"]["rate"] for s in grouped.values()]
        results[label] = {"policy_version": version, "overall": summarize([e for lay in layouts for e in rows[version, lay]]),
                          "per_layout": grouped, "layout_balanced_unassisted_success_rate":
                              statistics.mean(rates) if None not in rates else None}
    return {"holdout_layouts": layouts, "comparison": results, "excluded": dict(skipped), "invalid_reports": invalid,
            "coverage_complete": all(any(e["invalid"] is None for e in rows[v, lay]) for v in versions for lay in layouts),
            "audited_training_roots": [str(x) for x in training_roots]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Local evaluation runs root")
    parser.add_argument("--layout", action="append", required=True, help="Reserved layout ID (repeatable)")
    parser.add_argument("--sft-version", required=True)
    parser.add_argument("--adapter-version", required=True)
    parser.add_argument("--training-root", type=Path, action="append", default=[],
                        help="Audit additional hardware training logs for layout and run-ID leakage")
    args = parser.parse_args()
    try:
        report = evaluate(args.runs, args.layout, args.sft_version, args.adapter_version, args.training_root)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
