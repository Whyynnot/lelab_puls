"""Stream local rollout media to the same SSH-forwarded sampler that accepted the receipt."""
import hashlib
import http.client
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

if __package__:
    from .archive_store import identity
else:
    from archive_store import identity


def request(url, method, route, *, payload=None, file=None, metadata=None):
    target = urlsplit(url)
    if target.scheme not in ("http","https") or not target.hostname or target.query or target.fragment:
        raise ValueError("Invalid sampler URL")
    connection = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    for attempt in range(3):
        conn = connection(target.hostname,target.port,timeout=300)
        try:
            endpoint = target.path.rstrip("/") + route
            if file:
                with file.open("rb") as src:
                    conn.request(method,endpoint,src,headers={"Content-Length":str(metadata["size"]),
                        "Content-Type":"application/octet-stream","X-Content-SHA256":metadata["sha256"]})
            else:
                conn.request(method,endpoint,json.dumps(payload,allow_nan=False).encode(),
                             headers={"Content-Type":"application/json"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status in (502,503,504):
                raise OSError(f"Archive transport returned {resp.status}")
            if resp.status != 200:
                raise ValueError(f"Archive {route}: HTTP {resp.status} {data[:1024].decode(errors='replace')}")
            return json.loads(data)
        except (OSError,http.client.HTTPException):
            if attempt == 2:
                raise
            time.sleep(0.25 * (attempt+1))
        finally:
            conn.close()


def archive_episode(url, folder, report):
    folder = Path(folder)
    eid = identity(report["episode_id"])
    files = {}
    names = ["commands.jsonl","rtc-chunks.jsonl","start.json","views.avi","terminal_observation.json"]
    names += [f"terminal-{i}-{role}.png" for i in (1,2,3) for role in ("head","wrist")]
    for name in names:
        src = folder/name
        if not src.exists():
            continue
        with src.open("rb") as stream:
            meta = {"size":src.stat().st_size,"sha256":hashlib.file_digest(stream,"sha256").hexdigest()}
        reply = request(url,"PUT",f"/archive_file/{eid}/{name}",file=src,metadata=meta)
        if reply != {"file":name,**meta}:
            raise ValueError(f"Sampler failed to confirm evidence {name}")
        files[name] = meta
    return request(url,"POST","/archive_episode",payload={"episode_id":eid,"files":files})


def archive_update(url, update_id):
    return request(url,"POST","/archive_update",payload={"update_id":identity(update_id)})
