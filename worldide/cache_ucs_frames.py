"""Materialize exact causal Uniform-128 UCS frame packets before GPU inference."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile


def packet_key(video: str, query_time: float) -> str:
    value = f"{video}|{query_time:.9f}|128|448"
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def expected_indices(query_time: float, fps: float, length: int):
    import numpy as np

    if fps <= 0 or length <= 0 or query_time < 0:
        raise ValueError("invalid causal video boundary")
    target = np.linspace(
        0, max(1, int(query_time * fps)), 128, dtype=int,
    )
    return sorted({min(max(int(index), 0), length - 1) for index in target})


def valid_packet(path: Path, indices: list[int]) -> bool:
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as packet:
            metadata = json.loads(packet.read("meta.json"))
            names = packet.namelist()
            return (
                metadata.get("indices") == indices
                and metadata.get("encoding") == "jpeg_rgb_q90"
                and len(names) == len(indices) + 1
                and all(packet.getinfo(f"frame_{index:03d}.jpg").file_size > 0
                        for index in range(len(indices)))
            )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def cache_video(job: tuple[str, list[float], str, str]) -> dict:
    import cv2
    from decord import VideoReader, cpu
    import numpy as np

    relative, times, video_root, cache_root = job
    source = Path(video_root) / relative
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    cv2.setNumThreads(1)
    reader = VideoReader(str(source), ctx=cpu(0), num_threads=2)
    length = len(reader)
    fps = float(reader.get_avg_fps())
    if fps <= 0 or length <= 0:
        raise ValueError(f"unreadable UCS video: {source}")
    target_root = Path(cache_root)
    done = hits = 0
    plans = []
    for query_time in times:
        indices = expected_indices(query_time, fps, length)
        target = target_root / f"{packet_key(relative, query_time)}.zip"
        if valid_packet(target, indices):
            hits += 1
            done += 1
            continue
        plans.append((indices, target))
    # Several query times from one source need many of the same frame indices.
    # Decode their union once; each packet still contains the exact original
    # indices and pixel values in the same order as the independent path.
    for offset in range(0, len(plans), 4):
        batch = plans[offset:offset + 4]
        union = sorted({index for indices, _target in batch for index in indices})
        decoded = reader.get_batch(union).asnumpy()
        frame_by_index = {}
        for index, frame in zip(union, decoded, strict=True):
            height, width = frame.shape[:2]
            if max(height, width) > 448:
                factor = 448 / max(height, width)
                frame = cv2.resize(
                    frame, (int(width * factor), int(height * factor)),
                )
            frame_by_index[index] = frame
        for indices, target in batch:
            temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
            try:
                with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as output:
                    output.writestr("meta.json", json.dumps({
                        "format": "arr_spatial.ucs_causal_frame_packet.v1",
                        "indices": indices, "encoding": "jpeg_rgb_q90",
                    }))
                    for frame_index, source_index in enumerate(indices):
                        rgb = frame_by_index[source_index]
                        encoded, data = cv2.imencode(
                            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90],
                        )
                        if not encoded:
                            raise RuntimeError("UCS frame JPEG encoding failed")
                        output.writestr(f"frame_{frame_index:03d}.jpg", data.tobytes())
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            done += 1
    return {"video": relative, "packets": done, "cache_hits": hits}


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        raise ValueError("workers must be between 1 and 24")
    if not args.videos.is_dir() or not args.questions.is_file():
        raise FileNotFoundError("complete UCS inputs are required")
    rows = [json.loads(line) for line in args.questions.open() if line.strip()]
    if len(rows) != 8114:
        raise ValueError(f"UCS question coverage changed: {len(rows)}")
    groups: dict[str, set[float]] = defaultdict(set)
    for row in rows:
        video = str(row["video_path"])
        if Path(video).name != video:
            raise ValueError("UCS video path must be a flat filename")
        groups[video].add(max(float(value) for value in row["query_times"]))
    expected = sum(len(times) for times in groups.values())
    if len(groups) != 532 or expected != 7287:
        raise ValueError(f"UCS population changed: {len(groups)} videos, {expected} packets")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.cache_dir).free < 80_000_000_000:
        raise RuntimeError("insufficient local space for complete UCS JPEG cache")
    ready = args.cache_dir / "DATA_READY.json"
    if ready.exists():
        raise FileExistsError(ready)
    report_path = args.cache_dir / "PROGRESS.json"
    report = {
        "format": "arr_spatial.worldide_ucs_uniform128_cache.v1",
        "status": "running", "scientific_question_id": "SQ4",
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        "videos": len(groups), "expected_packets": expected,
        "completed_packets": 0, "completed_videos": 0, "cache_hits": 0,
        "failed_videos": [], "workers": args.workers,
        "frame_count": 128, "frame_size": 448,
        "cache_format": "jpeg90_zip", "jpeg_quality": 90,
        "sampling": "unique clipped integer linspace indices from zero to causal query time",
    }
    atomic_json(report_path, report)
    started = time.monotonic()
    jobs = [
        (video, sorted(times), str(args.videos), str(args.cache_dir))
        for video, times in sorted(groups.items())
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(cache_video, job): job[0] for job in jobs}
        for future in as_completed(futures):
            video = futures[future]
            try:
                result = future.result()
            except Exception as error:
                report["failed_videos"].append({"video": video, "error": repr(error)})
            else:
                report["completed_packets"] += int(result["packets"])
                report["cache_hits"] += int(result["cache_hits"])
            report["completed_videos"] += 1
            report["elapsed_seconds"] = round(time.monotonic() - started, 1)
            atomic_json(report_path, report)
    if report["failed_videos"] or report["completed_packets"] != expected:
        report["status"] = "failed"
        atomic_json(report_path, report)
        raise RuntimeError("UCS causal frame cache is incomplete")
    report["status"] = "DATA_READY"
    atomic_json(ready, report)
    atomic_json(report_path, report)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
