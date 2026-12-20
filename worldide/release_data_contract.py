"""Legacy source keys and coordinate conventions for WorldIDE training data.

ARKit video keys identify captures, not physical visits. Visit-disjoint claims
require the official visit mapping; see audit_arkit_visit_scope.py.
"""

import hashlib
import json
import math
import re
from typing import Any

import numpy as np


def plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [plain(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def scene_key(scan_id: str) -> str:
    """Legacy keys: ARKit captures; repeated ScanNet/MP3D source groups.

    Kept stable for existing immutable artifacts. Never infer ARKit room-level
    disjointness solely from these keys.
    """
    value = str(scan_id)
    if re.fullmatch(r"Training_\d+", value):
        return "arkit:" + value.removeprefix("Training_")
    if re.fullmatch(r"\d{8}", value):
        return "arkit:" + value
    match = re.fullmatch(r"(scene\d+)_\d+", value)
    if match:
        return "scannet:" + match.group(1)
    match = re.fullmatch(r"(1mp3d_\d+)_region\d+", value)
    if match:
        return "mp3d:" + match.group(1)
    raise ValueError(f"unresolved physical scene: {value}")


def sector(signed_clockwise_degrees: float) -> str:
    degrees = (signed_clockwise_degrees + 180.0) % 360.0 - 180.0
    if -45.0 <= degrees < 45.0:
        return "ahead"
    if 45.0 <= degrees < 135.0:
        return "right"
    if -135.0 <= degrees < -45.0:
        return "left"
    return "behind"


def row_scenes(row: dict, source_to_scene: dict[str, str], hash_to_scene: dict[str, str]) -> set[str]:
    result = set()
    uid = str(row.get("source_uid") or "")
    if uid in source_to_scene:
        result.add(source_to_scene[uid])
    for key, value in row.items():
        if "certificate" not in key or not isinstance(value, str) or not value.startswith("{"):
            continue
        cert = json.loads(value)
        if cert.get("source_video_id"):
            result.add(scene_key(str(cert["source_video_id"])))
        if cert.get("scan_id"):
            result.add(scene_key(str(cert["scan_id"])))
    for key in ("source_group_sha256", "source_trajectory_sha256"):
        if str(row.get(key)) in hash_to_scene:
            result.add(hash_to_scene[str(row[key])])
    return result


def stable(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
