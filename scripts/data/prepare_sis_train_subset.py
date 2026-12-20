"""Fetch a deterministic video subset of the official SIS training split."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import hf_hub_download
from modelscope.hub.api import HubApi
from modelscope.hub.file_download import dataset_file_download


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--videos", type=int, default=2000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--verify-existing-only", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    annotation = Path(hf_hub_download("choucsan/SIS-Motion-54K", "SIS-Motion-54K.jsonl", repo_type="dataset",
                      revision="6f34a53c77d1709f7494c88833c0ce37e029913e", local_dir=a.output))
    raw = [json.loads(x) for x in annotation.read_text().splitlines() if x.strip()]
    assert len(raw) == 54298
    eligible = [r for r in raw if r["qa_type"] == "mc" or r["task_type"] == "motion_intention"]
    videos = sorted({r["video_path"] for r in eligible}, key=lambda v: hashlib.sha256(("worldide-sis-source-20261007:" + v).encode()).hexdigest())[:a.videos]
    selected = set(videos)
    rows = [r for r in eligible if r["video_path"] in selected]
    assert all("AirScape_Train_" in v and v.endswith(".mp4") for v in selected)
    assert len({r["id"] for r in rows}) == len(rows)
    (a.output / "selected_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    api, files = HubApi(), {}
    for page in range(1, 100):
        batch = api.get_dataset_files("choucisan/SIS-Motion-54K-Dataset", root_path="AirScape_dataset", page_size=1000, page_number=page, recursive=True)
        files.update({x["Path"]: x for x in batch if x.get("Path") in selected})
        if len(files) == len(selected) or len(batch) < 1000: break
    assert set(files) == selected, sorted(selected - set(files))[:10]
    plan = {"format": "worldide.sis.source_subset.v1", "scientific_question_id": "SQ2",
            "falsifiable_prediction": "Adding official source-disjoint UAV readout and motion supervision improves SIS while native ChronoReplay supervision preserves OST and UCS.",
            "controlled_intervention": "Keep official-base initialization, one epoch and optimization fixed; change the declared supervision mixture.",
            "selection": "deterministic source-video hash, independent of benchmark labels and predictions",
            "official_training_annotation_revision": "6f34a53c77d1709f7494c88833c0ce37e029913e",
            "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
            "rows": len(rows), "videos": len(videos), "task_counts": dict(Counter(r["task_type"] for r in rows)),
            "expected_bytes": sum(f["Size"] for f in files.values()),
            "source_split": "Author-declared AirScape training split; literal train video IDs only",
            "benchmark_rows_used_for_selection": False,
            "files": [{"path": v, "bytes": files[v]["Size"], "sha256": files[v]["Sha256"]} for v in videos]}
    write(a.output / "SOURCE_PLAN.json", plan)
    def fetch(v):
        local = a.output / v
        if local.is_file() and local.stat().st_size == files[v]["Size"]:
            if hashlib.sha256(local.read_bytes()).hexdigest() == files[v]["Sha256"]:
                return v
        if a.verify_existing_only:
            raise FileNotFoundError(f"missing or invalid existing source: {v}")
        path = Path(dataset_file_download("choucisan/SIS-Motion-54K-Dataset", v, local_dir=str(a.output)))
        assert path.stat().st_size == files[v]["Size"], v
        assert hashlib.sha256(path.read_bytes()).hexdigest() == files[v]["Sha256"], v
        return v
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(fetch, v) for v in videos]):
            f.result()
            done += 1
            if done % 20 == 0:
                write(a.output / "PROGRESS.json", {"downloaded_videos": done, "expected_videos": len(videos), "updated": time.time()})
    write(a.output / "DOWNLOAD_COMPLETE.json", {"status": "DOWNLOAD_COMPLETE_NOT_TRAINING_READY", "videos": done, "rows": len(rows), "requires": "CPU media decode and effective supervised-token audit", "finished": time.time()})


if __name__ == "__main__":
    main()
