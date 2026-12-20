"""Decode author-released SIS training videos while downloads finish."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time


def atomic(path, value):
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def decode(job):
    import av
    import numpy as np
    from PIL import Image
    source, output, item, finished = job
    source, output = Path(source), Path(output)
    key = hashlib.sha256(item["path"].encode()).hexdigest()[:24]
    directory = output / "images" / key
    receipt = directory / "MEDIA.json"
    if receipt.exists(): return json.loads(receipt.read_text())
    path = source / item["path"]
    if not path.exists() or path.stat().st_size != item["bytes"]: return None
    try:
        with av.open(str(path)) as c:
            stream = c.streams.video[0]
            stream.thread_count = 1
            total = int(stream.frames or 0)
            fps = float(stream.average_rate or 0)
            if total <= 0:
                total = sum(1 for _ in c.decode(stream))
        assert total > 0 and fps > 0
        indices = np.linspace(0, total - 1, min(32, total), dtype=int).tolist()
        wanted = set(indices)
        selected, count = {}, 0
        with av.open(str(path)) as c:
            c.streams.video[0].thread_count = 1
            for index, frame in enumerate(c.decode(video=0)):
                count += 1
                if index in wanted:
                    image = frame.to_image().convert("RGB")
                    image.thumbnail((672, 672))
                    selected[index] = image
        assert count == total and set(selected) == wanted, (count, total)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for ordinal, index in enumerate(indices):
            target = directory / f"{ordinal:03d}.jpg"
            selected[index].save(target, "JPEG", quality=92)
            with Image.open(target) as check: check.load()
            paths.append(str(target.resolve()))
        result = {"status": "MEDIA_DECODE_READY", "source_video": item["path"], "source_sha256": item["sha256"],
                  "source_frames": total, "fps": fps, "selected_indices": indices, "images": paths}
        atomic(receipt, result)
        return result
    except Exception as error:
        if not finished: return None
        return {"status": "REJECTED_MEDIA", "source_video": item["path"], "error": type(error).__name__ + ": " + str(error)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--wait-seconds", type=int, default=21600)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((a.source / "SOURCE_PLAN.json").read_text())
    rows = [json.loads(x) for x in (a.source / "selected_rows.jsonl").read_text().splitlines() if x]
    assert plan["scientific_question_id"] == "SQ2" and len(rows) == plan["rows"]
    complete, rejected, deadline = {}, {}, time.time() + a.wait_seconds
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        while len(complete) + len(rejected) < len(plan["files"]):
            download_finished = (a.source / "DOWNLOAD_COMPLETE.json").exists()
            todo = [x for x in plan["files"] if x["path"] not in complete and x["path"] not in rejected]
            futures = [pool.submit(decode, (str(a.source), str(a.output), x, download_finished)) for x in todo]
            for future in as_completed(futures):
                value = future.result()
                if value is None: continue
                if value["status"] == "MEDIA_DECODE_READY": complete[value["source_video"]] = value
                else: rejected[value["source_video"]] = value
            atomic(a.output / "PROGRESS.json", {"decoded_videos": len(complete), "rejected_videos": len(rejected), "expected_videos": len(plan["files"]), "updated": time.time()})
            if time.time() > deadline: raise TimeoutError("SIS training media incomplete")
            if len(complete) + len(rejected) < len(plan["files"]): time.sleep(20)
    # The source downloader independently verifies every video SHA before this gate.
    while not (a.source / "DOWNLOAD_COMPLETE.json").exists():
        if time.time() > deadline: raise TimeoutError("Source hash verification incomplete")
        time.sleep(20)
    assert len(rejected) <= max(1, len(plan["files"]) // 100), "Source media failures exceed 1%"
    output_rows = []
    for row in rows:
        media = complete.get(row["video_path"])
        if media is None: continue
        question = row.get("question") or "Describe the camera motion in the observed video."
        if row["qa_type"] == "mc":
            options = "\n".join(f"{k}. {v}" for k, v in sorted(row["options"].items()))
            question = f"{question}\n{options}\nPlease select the correct answer."
        content = [{"type": "image", "image": path} for path in media["images"]]
        content.append({"type": "text", "text": question})
        output_rows.append({"uid": "sis-train-" + str(row["id"]), "source_uid": str(row["id"]),
              "component": "sis_author_mc" if row["qa_type"] == "mc" else "sis_author_motion_intention",
              "worldide_family": "sis_native", "semantic_source_sha256": media["source_sha256"],
              "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": [{"type": "text", "text": str(row["answer"])}]}],
              "num_images": len(media["images"]), "num_turns": 1, "sample_loss_weight": 1.0,
              "supervised_assistant_ordinals": [0], "data_certificate": json.dumps({"source": "SIS-Motion-54K official training split", "source_video": row["video_path"], "source_sha256": media["source_sha256"], "frame_indices": media["selected_indices"], "benchmark_examples_used": False}, sort_keys=True)})
    target = a.output / "train.jsonl"
    target.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in output_rows))
    assert len({x["uid"] for x in output_rows}) == len(output_rows)
    atomic(a.output / "MEDIA_DECODE_READY.json", {"status": "MEDIA_DECODE_READY", "scientific_question_id": "SQ2",
           "rows": len(output_rows), "videos": len(complete), "unique_images": sum(len(v["images"]) for v in complete.values()),
           "rejected_source_videos": list(rejected.values()), "train_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
           "source_plan_sha256": hashlib.sha256((a.source / "SOURCE_PLAN.json").read_bytes()).hexdigest(),
           "pending_gate": "mixture composition and effective supervised-token audit", "finished": time.time()})


if __name__ == "__main__": main()
