"""Compose ChronoReplay preservation with source-disjoint SIS supervision."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from worldide.supervision_contract import validate_supervision


TRAINER_SHA = "31eefd0fb9567ac806c054ba81b3d6137a1e71f4514504f7949e2c4705d1c9ef"
CHRONO_SHA = "887c25e576bc131cf4655394d9d64f1dc039447e628941c7ad6262840f869e44"


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chrono", type=Path, required=True)
    p.add_argument("--chrono-report", type=Path, required=True)
    p.add_argument("--chrono-processor-audit", type=Path, required=True)
    p.add_argument("--chrono-media-audit", type=Path, required=True)
    p.add_argument("--sis", type=Path, required=True)
    p.add_argument("--sis-media-ready", type=Path, required=True)
    p.add_argument("--sis-effective-audit", type=Path, required=True)
    p.add_argument("--trainer", type=Path, required=True)
    p.add_argument("--sis-mass", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists() and 0 < a.sis_mass < 1
    assert sha(a.chrono) == CHRONO_SHA and sha(a.trainer) == TRAINER_SHA
    chrono_report = json.loads(a.chrono_report.read_text())
    chrono_proc = json.loads(a.chrono_processor_audit.read_text())
    chrono_media = json.loads(a.chrono_media_audit.read_text())
    sis_media = json.loads(a.sis_media_ready.read_text())
    sis_audit = json.loads(a.sis_effective_audit.read_text())
    assert chrono_report["ok"] and chrono_report["rows"] == 39561 and chrono_report["scene_overlap_with_test"] == 0
    assert chrono_proc["ok"] and chrono_proc["source_rows"] == 39561 and chrono_proc["maximum_tokens"] < 32768
    assert chrono_media["status"] == "MEDIA_DECODE_READY" and chrono_media["bad_count"] == 0
    assert sis_media["status"] == "MEDIA_DECODE_READY" and sis_media["rows"] == 5911 and not sis_media["rejected_source_videos"]
    assert sis_audit["status"] == "PASS" and not sis_audit["failures"] and sis_audit["rows"] == 5911
    assert sis_audit["trainer_sha256"] == TRAINER_SHA
    chrono = pd.read_parquet(a.chrono)
    sis_rows = [json.loads(x) for x in a.sis.read_text().splitlines() if x.strip()]
    assert len(chrono) == 39561 and len(sis_rows) == 5911
    assert sum(validate_supervision(r) for r in sis_rows) == 5911
    sis = pd.DataFrame(sis_rows)
    if chrono.uid.nunique() != len(chrono) or sis.uid.nunique() != len(sis): raise ValueError("duplicate UID")
    if set(chrono.uid).intersection(sis.uid): raise ValueError("cross-source UID collision")
    total = len(chrono) + len(sis)
    chrono_mass, sis_mass = (1-a.sis_mass)*total, a.sis_mass*total
    chrono = chrono.copy(); sis = sis.copy()
    chrono["worldide_family"] = "chronoreplay_native"
    chrono.sample_loss_weight = chrono.sample_loss_weight.astype(float) * chrono_mass / float(chrono.sample_loss_weight.sum())
    sis.sample_loss_weight = sis_mass / len(sis)
    output = pd.concat([chrono, sis], ignore_index=True, sort=False)
    assert len(output) == 45472 and output.uid.nunique() == len(output)
    observed = output.groupby("worldide_family").sample_loss_weight.sum().to_dict()
    assert math.isclose(observed["sis_native"]/total, a.sis_mass, abs_tol=1e-10)
    assert math.isclose(observed["chronoreplay_native"]/total, 1-a.sis_mass, abs_tol=1e-10)
    assert math.isclose(output.sample_loss_weight.mean(), 1, abs_tol=1e-10)
    a.output.mkdir(parents=True)
    target = a.output / "train.parquet"
    output.to_parquet(target, index=False, compression="zstd", use_dictionary=False, write_statistics=False)
    train_sha = sha(target)
    arm = f"chrono_sis_mass{int(round(a.sis_mass*100)):02d}"
    report = {"format":"arr_spatial.chrono_sis_joint.v1","status":"DATA_READY","arm":arm,
              "scientific_question_id":"SQ2","rows":len(output),"train_sha256":train_sha,
              "rows_by_family":output.worldide_family.value_counts().to_dict(),
              "loss_mass_fraction_by_family":{k:v/total for k,v in observed.items()},
              "falsifiable_prediction":"Source-disjoint SIS state/readout supervision improves SIS while the unchanged ChronoReplay pool preserves OST >=63 and UCS >=54.",
              "controlled_intervention":"Start from the official base for one epoch; preserve every ChronoReplay row and its within-pool relative weight, then allocate the declared loss mass to deterministic source-disjoint SIS supervision.",
              "promote_observation":"One exact checkpoint reaches SIS Overall >=71.6, OST >=63 and UCS >=54 under complete matched evaluation.",
              "reject_observation":"Any endpoint misses its gate or the new supervision fails source/media/label audits.",
              "benchmark_examples_answers_predictions_scores_used":False,"initialization":"official base","epochs":1,
              "source_hashes":{"chrono_train":CHRONO_SHA,"sis_train":sis_media["train_sha256"],
                 "chrono_report":sha(a.chrono_report),"chrono_processor_audit":sha(a.chrono_processor_audit),
                 "chrono_media_audit":sha(a.chrono_media_audit),"sis_effective_audit":sha(a.sis_effective_audit)}}
    (a.output/"REPORT.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    audit = {"format":"arr_spatial.composed_effective_supervision_audit.v1","status":"PASS","scientific_question_id":"SQ2",
             "rows":len(output),"failures":[],"trainer_sha256":TRAINER_SHA,
             "files":{"train.parquet":{"sha256":train_sha,"rows":len(output)}},
             "reuse_contract":{"chronoreplay":"unchanged rows and messages; original max-length and complete-media gates reused",
                "sis":"complete effective-token and media gates reused"},"source_audit_sha256":report["source_hashes"]}
    (a.output/"EFFECTIVE_AUDIT.json").write_text(json.dumps(audit,indent=2,sort_keys=True)+"\n")
    media = {"status":"MEDIA_DECODE_READY","rows":len(output),"bad_count":0,
             "chrono_unique_media":chrono_media["unique_media"],"sis_unique_images":sis_media["unique_images"],
             "source_audits":[str(a.chrono_media_audit),str(a.sis_media_ready)]}
    (a.output/"MEDIA_DECODE_READY.json").write_text(json.dumps(media,indent=2)+"\n")
    (a.output/"DATA_READY").write_text("ChronoReplay plus SIS joint data ready.\n")


if __name__ == "__main__": main()
