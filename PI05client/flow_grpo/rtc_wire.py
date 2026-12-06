"""Version 1 RTC frames: bounded JSON metadata, exact JPEG bytes, little-endian FP32 actions.

The four network-order lengths after the magic delimit metadata and three binary
sections. Requests carry head/wrist images and an optional inline prefix; replies
carry canonical/model actions and an empty third section. A training continuation
refers to the already committed parent in the same group and episode.
"""
import base64
import hashlib
import hmac
import json
import struct
from uuid import UUID

import numpy as np


CONTENT_TYPE = "application/vnd.so101.rtc-v1"
MAX_BYTES = 1024 * 1024
_MAX_META = 32 * 1024
_HEADER = struct.Struct("!4sIIII")
_N = 50
_DIM = 6
_SPEC = "_rtc_wire"


def _frame(magic, meta, a, b, c=b""):
    raw = json.dumps(meta, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    sizes = (len(raw), len(a), len(b), len(c))
    if sizes[0] > _MAX_META or _HEADER.size + sum(sizes) > MAX_BYTES:
        raise ValueError("RTC payload exceeds its size limit")
    return _HEADER.pack(magic, *sizes) + raw + a + b + c


def _unique(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("Duplicate RTC metadata key")
    return mapping


def _invalid_constant(_):
    raise ValueError("Nonfinite RTC metadata")


def _parts(data, magic):
    if not isinstance(data, bytes) or not _HEADER.size <= len(data) <= MAX_BYTES:
        raise ValueError("Invalid RTC payload size")
    tag, m, a, b, c = _HEADER.unpack_from(data)
    if tag != magic or not 0 < m <= _MAX_META or _HEADER.size + m+a+b+c != len(data):
        raise ValueError("Invalid RTC wire version, type, or section lengths")
    end = _HEADER.size+m
    meta = json.loads(data[_HEADER.size:end], object_pairs_hook=_unique, parse_constant=_invalid_constant)
    if not isinstance(meta, dict):
        raise ValueError("RTC metadata must be an object")
    return meta, data[end:end+a], data[end+a:end+a+b], data[end+a+b:]


def _floats(matrix, rows):
    values = np.asarray(matrix)
    if values.shape != (rows, _DIM) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Invalid RTC row count, dimensions, or numeric values")
    with np.errstate(over="ignore"):
        wire = values.astype("<f4", copy=False)
    if not np.array_equal(values, wire):
        raise ValueError("RTC binary actions must be exactly representable as FP32")
    return wire.tobytes(order="C")


def _matrix(data, rows):
    if len(data) != rows*_DIM*4:
        raise ValueError("Incorrect number of RTC action bytes")
    matrix = np.frombuffer(data, dtype="<f4").reshape(rows, _DIM)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite RTC action bytes")
    return matrix.tolist()


def _route(route):
    if route not in ("/sample_chunk", "/probe"):
        raise ValueError("Unsupported RTC route")


def _uuid(value):
    if not isinstance(value, str):
        raise ValueError("RTC identity must be a UUID")
    UUID(value)
    return value


def _request_meta(meta):
    if (meta.get("execution_mode") != "rtc_guided" or not isinstance(meta.get("rtc"), dict)
            or _SPEC in meta or "head_jpeg" in meta or "wrist_jpeg" in meta):
        raise ValueError("Invalid or colliding RTC request metadata")
    _uuid(meta.get("chunk_id"))
    rtc = meta["rtc"]
    if type(rtc.get("delay")) is not int or not 0 <= rtc["delay"] < _N or rtc.get("horizon") != 25:
        raise ValueError("Invalid RTC delay or horizon")


def _jpeg(data):
    if not data.startswith(b"\xff\xd8") or not 4 <= len(data) <= MAX_BYTES:
        raise ValueError("Missing or invalid RTC JPEG")
    return data


def pack_request(body, route):
    _route(route)
    meta = dict(body)
    a, b = (_jpeg(base64.b64decode(meta.pop(k), validate=True)) for k in ("head_jpeg","wrist_jpeg"))
    _request_meta(meta)
    rtc = meta["rtc"] = dict(meta["rtc"])
    prefix = rtc.pop("prev_chunk_left_over")
    parent = rtc.get("parent_chunk_id")
    rows = 0 if prefix is None else len(prefix)
    if not 0 <= rows <= _N or (parent is None) != (prefix is None) or (prefix is not None and not rows):
        raise ValueError("Invalid RTC parent/prefix combination")
    suffix = b""
    spec = {"rows":rows}
    if rows:
        _uuid(parent)
        suffix = _floats(prefix, rows)
        if route == "/sample_chunk":
            _uuid(meta.get("episode_id"))
            _uuid(meta.get("group_id"))
            spec["digest"] = hashlib.sha256(suffix).hexdigest()
            suffix = b""
    meta[_SPEC] = spec
    return _frame(b"GRC1", meta, a, b, suffix)


def unpack_request(data, route, parent_lookup=None):
    """Expand into the standard ledger request. parent_lookup(parent_id, episode_id, group_id)
    returns the issued parent's full 50x6 model_actions, or None for an unknown identity.
    """
    _route(route)
    meta, a, b, suffix = _parts(data, b"GRC1")
    spec = meta.pop(_SPEC, None)
    _request_meta(meta)
    rtc = meta["rtc"]
    if "prev_chunk_left_over" in rtc or not isinstance(spec, dict):
        raise ValueError("Invalid RTC prefix descriptor")
    rows = spec.get("rows")
    if type(rows) is not int or not 0 <= rows <= _N or bool(rows) != (rtc.get("parent_chunk_id") is not None):
        raise ValueError("Invalid RTC parent/prefix length")
    ref = bool(rows) and route == "/sample_chunk"
    if set(spec) != ({"rows","digest"} if ref else {"rows"}) or (ref and suffix):
        raise ValueError("Invalid RTC prefix representation for this route")
    if rows:
        parent = _uuid(rtc["parent_chunk_id"])
        if ref:
            digest = spec["digest"]
            if (not isinstance(digest,str) or len(digest) != 64 or not digest.isascii()
                    or parent_lookup is None):
                raise ValueError("Missing RTC parent lookup or invalid digest")
            actions = parent_lookup(parent, _uuid(meta.get("episode_id")), _uuid(meta.get("group_id")))
            if actions is None:
                raise ValueError("RTC parent is absent from this episode and group")
            suffix = _floats(actions, _N)[-rows*_DIM*4:]
            if not hmac.compare_digest(digest, hashlib.sha256(suffix).hexdigest()):
                raise ValueError("RTC parent suffix differs from the client's observed suffix")
        rtc["prev_chunk_left_over"] = _matrix(suffix, rows)
    else:
        if suffix:
            raise ValueError("Unexpected RTC suffix data")
        rtc["prev_chunk_left_over"] = None
    meta.update(head_jpeg=base64.b64encode(_jpeg(a)).decode("ascii"),
                wrist_jpeg=base64.b64encode(_jpeg(b)).decode("ascii"))
    return meta


def pack_reply(response):
    meta = dict(response)
    a, b = (_floats(meta.pop(k), _N) for k in ("actions","model_actions"))
    if meta.get("execution_steps") != _N or meta.get("execution_mode") != "rtc_guided":
        raise ValueError("Invalid RTC reply schedule")
    return _frame(b"GRP1", meta, a, b)


def unpack_reply(data):
    meta, a, b, reserved = _parts(data, b"GRP1")
    if (reserved or "actions" in meta or "model_actions" in meta or meta.get("execution_steps") != _N
            or meta.get("execution_mode") != "rtc_guided"):
        raise ValueError("Invalid RTC reply sections or schedule")
    meta.update(actions=_matrix(a, _N), model_actions=_matrix(b, _N))
    return meta
