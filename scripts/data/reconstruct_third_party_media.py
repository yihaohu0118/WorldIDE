#!/usr/bin/env python3
"""Reconstruct third-party WorldIDE training media from official upstream datasets.

WorldIDE's 45,472 training records consist of:
  - 30,635 self-generated synthetic floorplan rows (707,977 images), directly
    provided in ``media_shards/synth_floorplan_000..004.tar``.
  - 14,837 third-party rows (302,279 images), mapped 1-to-1 in
    ``manifests/third_party_source_mapping.jsonl.gz``:
      1. 945 ARKitScenes camera-rotation rows (15,120 images, 680 videos)
      2. 1,600 VLM-3R / ScanNet camera-geometry rows (16,726 images, 781 scenes)
      3. 6,381 OST-Bench official train rows (206,433 images)
      4. 5,911 SIS-Motion-54K official train rows (64,000 images, 2,000 videos)

This script materializes any subset (or all) of those third-party sources into
the exact portable ``media/...`` directory layout referenced by
``worldide_train_annotations.parquet``.

Example:
  python scripts/data/reconstruct_third_party_media.py \
      --mapping manifests/third_party_source_mapping.jsonl.gz \
      --media-root ./worldide_media \
      --arkit-root /path/to/ARKitScenes/3dod/Training \
      --scannet-root /path/to/ScanNet/videos/train \
      --ost-img-train /path/to/OST-Bench/img_train \
      --sis-motion-root /path/to/SIS-Motion-54K-Dataset
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Dict, Iterable, List, Optional, Tuple


def load_mapping_rows(path: Path) -> List[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: List[dict] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resize_max_side(rgb_array, max_side: int):
    import cv2

    h, w = rgb_array.shape[:2]
    if max(h, w) <= max_side:
        return rgb_array
    scale = max_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb_array, (new_w, new_h), interpolation=cv2.INTER_AREA)


def save_rgb_jpeg(rgb_array, dest: Path, quality: int = 90) -> None:
    import cv2

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to JPEG-encode frame for {dest}")
    tmp.write_bytes(encoded.tobytes())
    tmp.replace(dest)


def decode_video_indices(video_path: Path, frame_indices: List[int]) -> Dict[int, object]:
    """Decode specific 0-based frame indices from an MP4 video via decord or OpenCV."""
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=2)
        n_frames = len(vr)
        clamped = sorted({min(max(int(i), 0), n_frames - 1) for i in frame_indices})
        batch = vr.get_batch(clamped).asnumpy()
        return {idx: arr for idx, arr in zip(clamped, batch)}
    except ImportError:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video: {video_path}")
        out: Dict[int, object] = {}
        try:
            for idx in sorted(set(frame_indices)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Failed to read frame {idx} from {video_path}")
                out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        return out


def uniform_128_source_indices(total_frames: int) -> List[int]:
    import numpy as np

    if total_frames <= 0:
        raise ValueError("Video has zero frames")
    return [int(x) for x in np.linspace(0, total_frames - 1, 128, dtype=int)]


def find_video_file(root: Path, candidates: Iterable[str]) -> Optional[Path]:
    for rel in candidates:
        p = root / rel
        if p.is_file():
            return p
    return None


def materialize_arkit(rows: List[dict], arkit_root: Path, media_root: Path, overwrite: bool) -> dict:
    import cv2

    by_video: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_video[str(r["source_video_id"])].append(r)

    written = skipped = missing_sources = 0
    for vid, vrows in sorted(by_video.items()):
        # Support either RGB frame folder (<arkit_root>/<vid>/<vid>_frames/lowres_wide/*.png)
        # or pre-encoded MP4 (<arkit_root>/<vid>.mp4).
        frame_dir = arkit_root / vid / f"{vid}_frames" / "lowres_wide"
        mp4 = find_video_file(arkit_root, [f"{vid}.mp4", f"Training/{vid}.mp4", f"{vid}/{vid}.mp4"])

        needed: Dict[int, List[Path]] = defaultdict(list)
        for r in vrows:
            for idx, rel in zip(r["ordered_frame_indices_0based"], r["relative_media_paths"]):
                dest = media_root / rel
                if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
                    skipped += 1
                    continue
                needed[int(idx)].append(dest)
        if not needed:
            continue

        if frame_dir.is_dir():
            all_frames = sorted(frame_dir.glob("*.png")) + sorted(frame_dir.glob("*.jpg"))
            if not all_frames:
                missing_sources += 1
                continue
            u128 = uniform_128_source_indices(len(all_frames))
            for u_idx, dests in needed.items():
                src_frame = all_frames[u128[u_idx]]
                bgr = cv2.imread(str(src_frame))
                rgb = resize_max_side(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 336)
                for dest in dests:
                    save_rgb_jpeg(rgb, dest)
                    written += 1
        elif mp4 is not None:
            cap = cv2.VideoCapture(str(mp4))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            u128 = uniform_128_source_indices(total)
            src_indices = [u128[u_idx] for u_idx in needed]
            decoded = decode_video_indices(mp4, src_indices)
            for u_idx, dests in needed.items():
                rgb = resize_max_side(decoded[u128[u_idx]], 336)
                for dest in dests:
                    save_rgb_jpeg(rgb, dest)
                    written += 1
        else:
            missing_sources += 1

    return {"videos": len(by_video), "written": written, "skipped": skipped, "missing_source_videos": missing_sources}


def materialize_scannet(rows: List[dict], scannet_root: Path, media_root: Path, overwrite: bool) -> dict:
    import cv2

    by_scene: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_scene[str(r["scannet_scene_name"])].append(r)

    written = skipped = missing_sources = 0
    for scene, srows in sorted(by_scene.items()):
        mp4 = find_video_file(
            scannet_root,
            [f"{scene}.mp4", f"train/{scene}.mp4", f"ScanNet/videos/train/{scene}.mp4", f"{scene}/{scene}.mp4"],
        )
        needed: Dict[int, List[Path]] = defaultdict(list)
        for r in srows:
            for u_idx, rel in zip(r["uniform128_frame_indices_0based"], r["relative_media_paths"]):
                dest = media_root / rel
                if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
                    skipped += 1
                    continue
                needed[int(u_idx)].append(dest)
        if not needed:
            continue
        if mp4 is None:
            missing_sources += 1
            continue
        cap = cv2.VideoCapture(str(mp4))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        u128 = uniform_128_source_indices(total)
        src_indices = [u128[u_idx] for u_idx in needed]
        decoded = decode_video_indices(mp4, src_indices)
        for u_idx, dests in needed.items():
            rgb = resize_max_side(decoded[u128[u_idx]], 336)
            for dest in dests:
                save_rgb_jpeg(rgb, dest)
                written += 1

    return {"scenes": len(by_scene), "written": written, "skipped": skipped, "missing_source_videos": missing_sources}


def materialize_ost(rows: List[dict], ost_img_train: Path, media_root: Path, symlink: bool, overwrite: bool) -> dict:
    target_img_train = media_root / "media/trajectory/ost_official_train/ost_train_v1/img_train"
    if symlink and not target_img_train.exists():
        target_img_train.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ost_img_train.resolve(), target_img_train)
        return {"mode": "symlink", "target": str(target_img_train), "source": str(ost_img_train.resolve())}

    copied = skipped = missing = 0
    seen: set[str] = set()
    prefix = "media/trajectory/ost_official_train/ost_train_v1/img_train/"
    for r in rows:
        for rel in r["relative_media_paths"]:
            if rel in seen:
                continue
            seen.add(rel)
            dest = media_root / rel
            if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
                skipped += 1
                continue
            sub = rel[len(prefix):] if rel.startswith(prefix) else rel
            src = ost_img_train / sub
            if not src.is_file():
                missing += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            copied += 1
    return {"mode": "copy", "unique_files": len(seen), "copied": copied, "skipped": skipped, "missing_sources": missing}


def materialize_sis_motion(rows: List[dict], sis_root: Path, media_root: Path, overwrite: bool) -> dict:
    by_video: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_video[str(r["source_video"])].append(r)

    written = skipped = missing_sources = 0
    for rel_video, vrows in sorted(by_video.items()):
        mp4 = find_video_file(sis_root, [rel_video, Path(rel_video).name])
        needed: Dict[int, List[Path]] = defaultdict(list)
        for r in vrows:
            for f_idx, rel in zip(r["frame_indices_0based"], r["relative_media_paths"]):
                dest = media_root / rel
                if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
                    skipped += 1
                    continue
                needed[int(f_idx)].append(dest)
        if not needed:
            continue
        if mp4 is None:
            missing_sources += 1
            continue
        decoded = decode_video_indices(mp4, list(needed.keys()))
        for f_idx, dests in needed.items():
            rgb = decoded[f_idx]
            for dest in dests:
                save_rgb_jpeg(rgb, dest)
                written += 1

    return {"videos": len(by_video), "written": written, "skipped": skipped, "missing_source_videos": missing_sources}


def materialize_arkit_diagnostics(diag_map_path: Path, arkit_root: Path, media_root: Path, overwrite: bool) -> dict:
    import cv2

    payload = json.loads(diag_map_path.read_text(encoding="utf-8"))
    written = skipped = missing_sources = 0
    for rec in payload["records"]:
        vid = str(rec["source_video_id"])
        frame_dir = arkit_root / vid / f"{vid}_frames" / "lowres_wide"
        mp4 = find_video_file(arkit_root, [f"{vid}.mp4", f"Training/{vid}.mp4", f"Validation/{vid}.mp4", f"{vid}/{vid}.mp4"])
        needed: Dict[int, Path] = {}
        for idx_str, meta in rec["frames"].items():
            dest = media_root / meta["relative_media_path"]
            if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
                skipped += 1
                continue
            needed[int(idx_str)] = dest
        if not needed:
            continue
        if frame_dir.is_dir():
            all_frames = sorted(frame_dir.glob("*.png")) + sorted(frame_dir.glob("*.jpg"))
            if not all_frames:
                missing_sources += 1
                continue
            u128 = uniform_128_source_indices(len(all_frames))
            for u_idx, dest in needed.items():
                bgr = cv2.imread(str(all_frames[u128[u_idx]]))
                rgb = resize_max_side(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 336)
                save_rgb_jpeg(rgb, dest)
                written += 1
        elif mp4 is not None:
            cap = cv2.VideoCapture(str(mp4))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            u128 = uniform_128_source_indices(total)
            decoded = decode_video_indices(mp4, [u128[u_idx] for u_idx in needed])
            for u_idx, dest in needed.items():
                rgb = resize_max_side(decoded[u128[u_idx]], 336)
                save_rgb_jpeg(rgb, dest)
                written += 1
        else:
            missing_sources += 1
    return {"videos": len(payload["records"]), "written": written, "skipped": skipped, "missing_source_videos": missing_sources}


def verify_all(rows: List[dict], media_root: Path) -> dict:
    by_dataset: Dict[str, Counter] = defaultdict(Counter)
    seen: set[Tuple[str, str]] = set()
    for r in rows:
        ds = str(r["source_dataset"])
        for rel in r["relative_media_paths"]:
            key = (ds, rel)
            if key in seen:
                continue
            seen.add(key)
            p = media_root / rel
            if p.is_file() and p.stat().st_size > 0:
                by_dataset[ds]["present"] += 1
            else:
                by_dataset[ds]["missing"] += 1
    return {ds: dict(cnt) for ds, cnt in sorted(by_dataset.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True, help="Path to manifests/third_party_source_mapping.jsonl.gz.")
    parser.add_argument("--media-root", type=Path, required=True, help="Target root directory where media/... will be populated.")
    parser.add_argument("--arkit-root", type=Path, default=None, help="Local ARKitScenes Training directory.")
    parser.add_argument("--scannet-root", type=Path, default=None, help="Local ScanNet train video directory.")
    parser.add_argument("--ost-img-train", type=Path, default=None, help="Local OST-Bench img_train directory.")
    parser.add_argument("--sis-motion-root", type=Path, default=None, help="Local SIS-Motion-54K-Dataset root containing AirScape_dataset/.")
    parser.add_argument("--diagnostics-mapping", type=Path, default=None, help="Optional diagnostics/arkit_diagnostic_frame_mapping.json to also reconstruct 130 ARKit diagnostic videos.")
    parser.add_argument("--symlink-ost", action="store_true", help="Symlink OST img_train instead of copying 206,433 PNGs.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Only verify presence of mapped files under --media-root.")
    args = parser.parse_args()

    rows = load_mapping_rows(args.mapping)
    if args.verify_only:
        print(json.dumps(verify_all(rows, args.media_root), indent=2))
        return

    grouped: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        grouped[str(r["source_dataset"])].append(r)

    summary = {}
    if args.arkit_root is not None:
        summary["ARKitScenes"] = materialize_arkit(grouped["ARKitScenes"], args.arkit_root, args.media_root, args.overwrite)
    if args.scannet_root is not None:
        summary["VLM-3R-DATA + ScanNet"] = materialize_scannet(grouped["VLM-3R-DATA + ScanNet"], args.scannet_root, args.media_root, args.overwrite)
    if args.ost_img_train is not None:
        summary["OST-Bench"] = materialize_ost(grouped["OST-Bench"], args.ost_img_train, args.media_root, args.symlink_ost, args.overwrite)
    if args.sis_motion_root is not None:
        summary["SIS-Motion-54K"] = materialize_sis_motion(grouped["SIS-Motion-54K"], args.sis_motion_root, args.media_root, args.overwrite)
    if args.diagnostics_mapping is not None and args.arkit_root is not None:
        summary["ARKitScenes_Diagnostics"] = materialize_arkit_diagnostics(args.diagnostics_mapping, args.arkit_root, args.media_root, args.overwrite)

    summary["verification"] = verify_all(rows, args.media_root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
