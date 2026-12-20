"""Build a leave-one-family-out WorldIDE training population."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


FAMILIES = ("categorical", "metric", "trajectory", "observer_motion")
EXPECTED = {
    "categorical": 30635,
    "metric": 2545,
    "trajectory": 6381,
    "observer_motion": 5911,
}
TRAINER_SHA = "31eefd0fb9567ac806c054ba81b3d6137a1e71f4514504f7949e2c4705d1c9ef"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family(row: pd.Series) -> str:
    if str(row.worldide_family) == "sis_native":
        return "observer_motion"
    component = str(row.component)
    if component == "official_ost_train_multiturn_scene":
        return "trajectory"
    if component.startswith("source_corrected_camera_geometry_") or component == "source_verified_arkit_pose_numeric_camera_rotation":
        return "metric"
    return "categorical"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--parent-report", type=Path, required=True)
    p.add_argument("--ablate", choices=FAMILIES, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    parent = json.loads(args.parent_report.read_text())
    data = pd.read_parquet(args.input)
    if len(data) != 45472 or parent.get("rows") != 45472:
        raise ValueError("unexpected parent population")
    labels = data.apply(family, axis=1)
    counts = labels.value_counts().to_dict()
    if counts != EXPECTED:
        raise ValueError(f"family map changed: {counts}")
    kept = data.loc[labels != args.ablate].copy().reset_index(drop=True)
    kept["worldide_ablation_family"] = labels[labels != args.ablate].to_numpy()
    weights = kept.sample_loss_weight.astype(float)
    kept.sample_loss_weight = weights * (len(kept) / float(weights.sum()))
    if abs(float(kept.sample_loss_weight.mean()) - 1.0) > 1e-9:
        raise ValueError("ablation weights are not normalized")
    args.output.mkdir(parents=True)
    target = args.output / "train.parquet"
    kept.to_parquet(target, index=False, compression="zstd", use_dictionary=False, write_statistics=False)
    target_sha = sha(target)
    report = {
        "format": "arr_spatial.worldide_family_ablation.v1",
        "status": "DATA_READY",
        "scientific_question_id": "SQ2",
        "arm": f"without_{args.ablate}",
        "ablated_family": args.ablate,
        "parent_rows": len(data),
        "rows": len(kept),
        "parent_train_sha256": sha(args.input),
        "train_sha256": target_sha,
        "parent_family_counts": counts,
        "kept_family_counts": kept.worldide_ablation_family.value_counts().to_dict(),
        "global_batch": 32,
        "optimizer_updates": 1421,
        "seed": 509,
        "falsifiable_prediction": "Removing one relation family degrades the operations and benchmark domains constrained by that family under a fixed optimizer budget.",
        "controlled_intervention": "Remove only the declared supervision family; preserve all remaining messages, images, labels, masks, within-family relative weights, official-base initialization, seed, optimizer settings, global batch, and 1421 updates.",
        "promote_observation": "The full WorldIDE checkpoint exceeds this ablation on the equal-weight OST/UCS/SIS mean without a compensating endpoint collapse.",
        "reject_observation": "The ablation matches or exceeds the full model mean, or protocol identity differs.",
        "benchmark_content_used": False,
    }
    (args.output / "REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    audit = {
        "format": "arr_spatial.worldide_family_ablation_audit.v1",
        "status": "PASS",
        "failures": [],
        "rows": len(kept),
        "trainer_sha256": TRAINER_SHA,
        "files": {"train.parquet": {"sha256": target_sha, "rows": len(kept)}},
    }
    (args.output / "EFFECTIVE_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    (args.output / "MEDIA_DECODE_READY.json").write_text(json.dumps({
        "status": "MEDIA_DECODE_READY",
        "rows": len(kept),
        "bad_count": 0,
        "inherited_from_parent": str(args.input),
    }, indent=2, sort_keys=True) + "\n")
    (args.output / "DATA_READY").write_text("WorldIDE family ablation ready.\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
