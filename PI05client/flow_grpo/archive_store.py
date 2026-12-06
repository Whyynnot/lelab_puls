"""Portable, per-episode GRPO data on the sampler's persistent data disk."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from uuid import UUID


def identity(value):
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("Expected a canonical UUID")
    return value


def artifact_name(name):
    if not isinstance(name, str) or not re.fullmatch(
            r"(views\.avi|commands\.jsonl|rtc-chunks\.jsonl|terminal_observation\.json|start\.json|terminal-[1-3]-(?:head|wrist)\.png)", name):
        raise ValueError("Unknown episode evidence file")
    return name


def replace_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    replace_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def jsonl(path, rows):
    replace_bytes(path, b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode() for row in rows))


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link_file(source, target):
    if not source.is_file():
        raise ValueError(f"Missing archive source {source.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if os.path.samefile(source, target) or fingerprint(source) == fingerprint(target):
            return
        raise ValueError(f"Archive differs from stored data: {target.name}")
    try:
        os.link(source, target)
    except OSError:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temp = Path(handle.name)
        try:
            shutil.copyfile(source, temp)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def save_observation(root, chunk_id, body):
    folder = Path(root) / "chunks" / identity(chunk_id)
    for role in ("head", "wrist"):
        replace_bytes(folder/f"{role}.jpg", base64.b64decode(body[f"{role}_jpeg"], validate=True))
    write_json(folder/"observation.json", {k:v for k,v in body.items() if k not in ("head_jpeg","wrist_jpeg")})


def episode_record(ledger, eid):
    row = ledger.db.execute("SELECT payload FROM episodes WHERE id=?", (identity(eid),)).fetchone()
    if not row:
        raise ValueError("Publish the episode receipt before archiving")
    return json.loads(row[0])


def receive_file(handler, ledger):
    part = handler.path.split("/")
    if len(part) != 4 or part[:2] != ["", "archive_file"]:
        raise ValueError("Invalid file route")
    eid, name = identity(part[2]), artifact_name(part[3])
    episode_record(ledger, eid)
    size = int(handler.headers.get("Content-Length", -1))
    sha = handler.headers.get("X-Content-SHA256", "")
    if size < 0 or size > 16 * 1024**3 or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid length or SHA-256")
    folder = ledger.root/"dataset"/"episodes"/eid
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/name
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
        temp = Path(handle.name)
    try:
        digest = hashlib.sha256()
        left = size
        with temp.open("wb") as out:
            while left:
                data = handler.rfile.read(min(1024*1024, left))
                if not data:
                    raise ValueError("Transfer ended before declared length")
                digest.update(data)
                out.write(data)
                left -= len(data)
        if digest.hexdigest() != sha:
            raise ValueError("Evidence SHA-256 mismatch")
        if target.exists():
            if target.stat().st_size != size or fingerprint(target) != sha:
                raise ValueError("Conflicting previously uploaded file")
        else:
            if (folder/"manifest.json").exists():
                raise ValueError("Episode already sealed")
            os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return {"file":name,"size":size,"sha256":sha}


def dataset_dir(ledger):
    dataset = ledger.root/"dataset"
    if not (dataset/"README.md").is_file():
        guide = """# SO-101 Flow-GRPO dataset

Each episodes/<episode UUID>/manifest.json marks a sealed episode. episode.json contains the layout, policy, split, manual scores, reset confirmations and actual motor receipts. views.avi contains the paired cameras at receipt indices. The file list in the manifest includes SHA-256 checksums of the uploaded evidence.

Each line of decisions.jsonl identifies a sampled action chunk and its actual executed indices. The paths in a decision row are relative to the dataset root. chunks/<chunk UUID>/trace.pt contains the processed observation, stochastic transition, denoising conditions and per-element behavior-policy log probability density. These are continuous-action log densities, not success probabilities. Use torch.load with weights_only=True. New decisions also save the exact two input JPEGs and observation metadata. Older decisions without original wire images carry raw_observation_available=false.

Each updates/<update UUID>/ contains a portable training manifest and result. Training rows contain the advantage and links to the corresponding trace relative to that manifest. New updates also include train-time log probabilities and probability ratios for the selected steps. A full-policy update stores its native model.safetensors, processor state, tokenizer and configuration in pretrained_model/. The result's checkpoint field is relative to its update directory. Historical adapter updates reference adapter.pt. A skipped update records its reason. Copy the entire dataset directory to preserve its relative paths.
"""
        replace_bytes(dataset/"README.md", guide.encode())
        write_json(dataset/"dataset_info.json", {"format":"so101-flow-grpo-v1","episode_manifest":"episodes/*/manifest.json",
            "update_manifest":"updates/*/manifest.json","action_dimensions":6,"time_unit":"seconds","observation_image_format":"JPEG"})
    return dataset


def seal_episode(ledger, body):
    eid = identity(body["episode_id"])
    report = episode_record(ledger, eid)
    files = body["files"]
    if not isinstance(files,dict):
        raise ValueError("Expected evidence name to digest mapping")
    dataset = dataset_dir(ledger)
    folder = dataset/"episodes"/eid
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/"manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_bytes())
        if old["files"] != files:
            raise ValueError("Sealed evidence differs")
        return {"episode_id":eid,"path":str(folder),"files":len(files),"decision_count":old["decision_count"]}
    if report["status"]=="complete":
        expected = {"views.avi","commands.jsonl"}
        for frame in report.get("terminal_observation",{}).get("frames",[]):
            expected.update([frame["head"],frame["wrist"]])
        if not expected.issubset(files):
            raise ValueError(f"Missing required evidence: {sorted(expected - files.keys())}")
    for name, meta in files.items():
        p = folder/artifact_name(name)
        if (not p.is_file() or p.stat().st_size != meta["size"] or fingerprint(p) != meta["sha256"]):
            raise ValueError(f"Evidence not verified: {name}")
    executed = {}
    for item in report["receipts"]:
        executed.setdefault(item["chunk_id"],[]).append(item["step_index"])
    rows = []
    for cid, raw in ledger.db.execute("SELECT id,response FROM chunks WHERE eid=? ORDER BY rowid", (eid,)):
        response = json.loads(raw)
        origin = ledger.root/"chunks"/identity(cid)
        copy_to = dataset/"chunks"/cid
        is_flow = response.get("sampling_mode") == "flow_sde"
        trace = origin/"trace.pt"
        if is_flow:
            link_file(trace, copy_to/trace.name)
        raw_obs = all((origin/name).is_file() for name in ("observation.json","head.jpg","wrist.jpg"))
        if raw_obs:
            for name in ("observation.json","head.jpg","wrist.jpg"):
                link_file(origin/name, copy_to/name)
        rows.append({**response, "episode_id":eid,"group_id":report["group_id"],
                     "executed_steps":executed.get(cid,[]),"raw_observation_available":raw_obs,
                     "observation":f"chunks/{cid}/observation.json" if raw_obs else None,
                     "behavior_trace":f"chunks/{cid}/trace.pt" if is_flow else None})
    write_json(folder/"episode.json",report)
    jsonl(folder/"decisions.jsonl",rows)
    write_json(manifest, {"format":1,"source":report["source"],"episode_id":eid,"group_id":report["group_id"],
                          "status":report["status"],"policy_version":report["policy_version"],"reward":report["reward"],
                          "files":files,"decision_count":len(rows),"raw_observation_count":sum(x["raw_observation_available"] for x in rows),
                          "executed_steps":len(report["receipts"])})
    return {"episode_id":eid,"path":str(folder),"files":len(files),"decision_count":len(rows)}


def export_update(ledger, body):
    uid = identity(body["update_id"])
    record = ledger.db.execute("SELECT request,result FROM updates WHERE id=?", (uid,)).fetchone()
    if not record:
        raise ValueError("Update has no committed result")
    req, result = [json.loads(v) for v in record]
    dataset = dataset_dir(ledger)
    stage = ledger.root/"updates"/uid
    dest = dataset/"updates"/uid
    manifest = json.loads((stage/"manifest.json").read_bytes())
    episode_ids = []
    for group in req["groups"]:
        for (eid,) in ledger.db.execute("SELECT id FROM episodes WHERE gid=? AND status='complete' ORDER BY slot", (group,)):
            if not (dataset/"episodes"/eid/"manifest.json").is_file():
                raise ValueError(f"Seal episode {eid} before exporting update")
            episode_ids.append(eid)
    for row in manifest["rows"]:
        cid = identity(row["chunk_id"])
        if not (dataset/"chunks"/cid/"trace.pt").is_file():
            raise ValueError(f"Missing executed trace {cid}")
        row["trace_path"] = f"../../chunks/{cid}/trace.pt"
    archived = dict(result)
    if result.get("checkpoint"):
        # The learner publishes full weights directly into the portable dataset. In
        # production dataset/ may be a separate persistent mount from the ledger.
        expected = Path("dataset")/"updates"/uid/"pretrained_model"
        if Path(result["checkpoint"]) != expected:
            raise ValueError("Full policy checkpoint must belong to this dataset update")
        checkpoint = ledger.root/expected
        if not (checkpoint/"model.safetensors").is_file():
            raise ValueError("Committed full policy checkpoint has no model.safetensors")
        info = json.loads((checkpoint/"full_policy.json").read_bytes())
        if (info.get("format") != "pi05-full-grpo-v1" or info.get("training_scope") != "full"
                or info.get("source") != result["source"] or info.get("policy_version") != result["policy_version"]
                or info.get("manifest_sha256") != fingerprint(stage/"manifest.json")):
            raise ValueError("Full checkpoint provenance differs from its committed update")
        archived["checkpoint"] = "pretrained_model"
    for key, name in [("adapter","adapter.pt"),("logprobs_path","training_logprobs.jsonl")]:
        path = result.get(key)
        if path:
            origin = (ledger.root/path).resolve()
            if not origin.is_relative_to(stage.resolve()):
                raise ValueError("Update artifact outside recorded update")
            link_file(origin,dest/name)
            archived[key] = name
    archived["train_time_logprobs_available"] = bool(result.get("logprobs_path"))
    write_json(dest/"request.json",req)
    write_json(dest/"manifest.json",manifest)
    # Preserve the original bytes for the manifest digest stored with the weights.
    link_file(stage/"manifest.json",dest/"manifest.original.json")
    write_json(dest/"result.json",{**archived,"episode_ids":episode_ids,"format":1})
    reply = {"update_id":uid,"path":str(dest),"dataset":str(dataset),"episodes":len(episode_ids),
             "rows":len(manifest["rows"]),"train_time_logprobs_available":archived["train_time_logprobs_available"]}
    if archived.get("checkpoint"):
        reply["checkpoint"] = str(dest/archived["checkpoint"])
    return reply
