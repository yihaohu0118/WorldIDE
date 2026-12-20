"""Launch useful disjoint SIS-Bench shards after complete CPU preparation."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from sis_bench import atomic


def gpu_state(gpus):
    system_env = {k: v for k, v in os.environ.items() if k not in {"LD_LIBRARY_PATH", "LD_PRELOAD"}}
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, env=system_env)
    devices = {int(r[0]): {"uuid": r[1].strip(), "memory_mib": int(r[2]), "utilization": int(r[3])} for r in csv.reader(raw.splitlines())}
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True, env=system_env)
    apps = []
    for r in csv.reader(raw.splitlines()):
        if len(r) == 2 and r[1].strip().isdigit():
            pid = int(r[1])
            info = subprocess.run(["ps", "-p", str(pid), "-o", "pid=,pgid=,user=,args="], capture_output=True, text=True, env=system_env)
            apps.append({"uuid": r[0].strip(), "pid": pid, "process": info.stdout.strip()})
    selected = {g: devices[g] for g in gpus}
    busy = any(a["uuid"] in {v["uuid"] for v in selected.values()} for a in apps)
    busy = busy or any(v["memory_mib"] > 100 for v in selected.values())
    return not busy, {"devices": selected, "apps": apps, "checked_at": time.time()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "cache", "code", "output", "python", "evaluator"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--wait-seconds", type=int, default=18000)
    p.add_argument("--allow-media-failure", action="store_true")
    p.add_argument("--allow-shared-gpus", action="store_true")
    a = p.parse_args()
    gpus = [int(x) for x in a.gpus.split(",")]
    assert len(set(gpus)) == len(gpus)
    a.output.mkdir(parents=True, exist_ok=True)
    assert not (a.output / "LAUNCH.json").exists(), "Evaluation already launched at this output"
    deadline = time.time() + a.wait_seconds
    def status(state, **extra):
        atomic(a.output / "STATUS.json", {"status": state, "pid": os.getpid(), "pgid": os.getpgrp(), "updated": time.time(), **extra})
    status("waiting_for_complete_cache")
    while not (a.cache / "DATA_READY.json").exists():
        if time.time() > deadline: raise TimeoutError("SIS cache not ready")
        time.sleep(15)
    ready = json.loads((a.cache / "DATA_READY.json").read_text())
    assert ready["official_questions"] == 4856 and ready["videos"] == len(ready["packets"]) and ready["status"] == "DATA_READY"
    assert ready["complete_media"] or a.allow_media_failure
    status("waiting_for_idle_gpus")
    if a.allow_shared_gpus:
        _, inventory = gpu_state(gpus)
    else:
        while True:
            idle, inventory = gpu_state(gpus)
            if idle: break
            if time.time() > deadline: raise TimeoutError("No idle SIS allocation")
            time.sleep(15)
    marker = next(
        (a.model / name for name in ("MATERIALIZATION_COMPLETE.json", "model.safetensors.index.json", "config.json")
         if (a.model / name).is_file()),
        None,
    )
    if marker is None:
        raise FileNotFoundError(f"No checkpoint identity file found in {a.model}")
    launch = {"format": "worldide.sis.launch.v1", "scientific_question_id": "SQ4",
              "falsifiable_prediction": "The trained checkpoint improves complete spatial QA over the base with identical visible inputs and readout.",
              "controlled_intervention": "Change only checkpoint weights; freeze all 4856 queries, official sampling, prompt, greedy generation and official scorer.",
              "promote_observation": "Complete matched improvement with preserved OST and UCS at the same checkpoint.",
              "reject_observation": "Incomplete coverage, inconsistent inputs, or no matched transfer improvement.",
              "model": str(a.model), "model_identity": hashlib.sha256(marker.read_bytes()).hexdigest(),
              "cache_receipt_sha256": hashlib.sha256((a.cache / "DATA_READY.json").read_bytes()).hexdigest(),
              "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "evaluator_sha256": hashlib.sha256(a.evaluator.read_bytes()).hexdigest(),
              "gpus": gpus, "batch_size": a.batch_size, "nvml_process_inventory": inventory,
              "complete_media": ready["complete_media"], "measured_questions": ready["questions"],
              "pid": os.getpid(), "pgid": os.getpgrp(), "created": time.time()}
    atomic(a.output / "LAUNCH.json", launch)
    env = {k: v for k, v in os.environ.items() if k not in {"LD_LIBRARY_PATH", "LD_PRELOAD"}}
    env.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    common = [str(a.python), str(a.evaluator), "evaluate", "--model", str(a.model), "--cache", str(a.cache),
              "--output", str(a.output), "--shards", str(len(gpus)), "--batch-size", str(a.batch_size)]
    if a.allow_media_failure: common.append("--allow-media-failure")
    status("smoke")
    with (a.output / "smoke.log").open("w") as log:
        subprocess.run(common + ["--shard", "0", "--limit", "2"], env=dict(env, CUDA_VISIBLE_DEVICES=str(gpus[0])), stdout=log, stderr=subprocess.STDOUT, check=True)
    processes, logs = [], []
    status("evaluating_complete_split")
    for shard, gpu in enumerate(gpus):
        if not a.allow_shared_gpus:
            idle, inventory = gpu_state([gpu])
            if not idle: raise RuntimeError(f"GPU {gpu} became busy before launch: {inventory}")
        log = (a.output / f"shard{shard}.log").open("w")
        logs.append(log)
        child = subprocess.Popen(common + ["--shard", str(shard)], env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log, stderr=subprocess.STDOUT)
        assert os.getpgid(child.pid) == os.getpgrp()
        processes.append(child)
    failed = [p.pid for p in processes if p.wait() != 0]
    for log in logs: log.close()
    if failed:
        status("failed", failed_pids=failed)
        raise RuntimeError(f"Failed workers: {failed}")
    with (a.output / "score.log").open("w") as log:
        subprocess.run([str(a.python), str(a.evaluator), "score", "--code", str(a.code), "--cache", str(a.cache), "--output", str(a.output)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    status("complete" if ready["complete_media"] else "complete_available_media_diagnostic")


if __name__ == "__main__":
    main()
