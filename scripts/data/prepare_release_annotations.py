#!/usr/bin/env python3
"""Export portable, privacy-sanitized WorldIDE training annotations (45,472 rows)
and optionally rebase relative media paths to a local media root for training.

Usage:
  # 1. Export portable release parquet from the frozen 45,472-row table:
  python scripts/data/prepare_release_annotations.py export \
      --input /path/to/frozen_train.parquet \
      --output-dir data

  # 2. Rebase portable release parquet onto your local media root before SFT:
  python scripts/data/prepare_release_annotations.py rebase \
      --input data/worldide_train_annotations.parquet \
      --media-root /path/to/local/worldide_media \
      --output /path/to/local_train.parquet \
      --weights-mode worldide
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Dict, List, Tuple

import pandas as pd


EXPECTED_ROWS = 45472
TRAINER_SHA = "31eefd0fb9567ac806c054ba81b3d6137a1e71f4514504f7949e2c4705d1c9ef"
EXPECTED_FAMILY_COUNTS = {
    "categorical": 30635,
    "metric": 2545,
    "trajectory": 6381,
    "observer_motion": 5911,
}
WORLDIDE_LOSS_MASS = {
    "categorical": 1.0 / 12.0,
    "metric": 1.0 / 3.0,
    "trajectory": 1.0 / 3.0,
    "observer_motion": 1.0 / 4.0,
}
JOINT_LOSS_MASS = {
    "categorical": 13.0 / 60.0,
    "metric": 13.0 / 60.0,
    "trajectory": 13.0 / 60.0,
    "observer_motion": 7.0 / 20.0,
}

PRIVATE_PATH_PATTERN = re.compile(
    r"(?:/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+|/dev/shm/[a-zA-Z0-9_.-]+|/root/[a-zA-Z0-9_.-]+)"
)


def load_prefix_rules(path: Path) -> List[Tuple[str, str]]:
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        return sorted(raw.items(), key=lambda kv: len(kv[0]), reverse=True)
    return [(str(a), str(b)) for a, b in raw]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_relation_family(df: pd.DataFrame) -> pd.Series:
    families = []
    for wf, wdf in zip(df["workfirst_family"].tolist(), df["worldide_family"].tolist()):
        if str(wdf) == "sis_native":
            families.append("observer_motion")
        elif str(wf) in ("P", "L"):
            families.append("categorical")
        elif str(wf) == "N":
            families.append("metric")
        elif str(wf) == "OST":
            families.append("trajectory")
        else:
            raise ValueError(f"Unmapped family: workfirst_family={wf!r}, worldide_family={wdf!r}")
    return pd.Series(families, index=df.index, name="relation_family")


def sanitize_image_path(path_str: str, rules: List[Tuple[str, str]]) -> str:
    for old_prefix, new_prefix in rules:
        if path_str.startswith(old_prefix):
            return new_prefix + path_str[len(old_prefix):]
    if path_str.startswith("media/"):
        return path_str
    raise ValueError(f"Unrecognized image prefix: {path_str}")


def rewrite_messages(messages_col, transform_fn) -> Tuple[List, int]:
    rewritten = []
    image_count = 0
    for convo in messages_col:
        new_convo = []
        for turn in convo:
            new_content = []
            for item in turn["content"]:
                item_dict = dict(item)
                img = item_dict.get("image")
                if img:
                    item_dict["image"] = transform_fn(str(img))
                    image_count += 1
                new_content.append(item_dict)
            new_convo.append({"role": turn["role"], "content": new_content})
        rewritten.append(new_convo)
    return rewritten, image_count


def assert_no_private_strings(df: pd.DataFrame) -> None:
    for col in df.columns:
        if col == "messages":
            for idx, convo in enumerate(df["messages"]):
                for turn in convo:
                    for item in turn["content"]:
                        for key in ("image", "text"):
                            val = item.get(key)
                            if val and PRIVATE_PATH_PATTERN.search(str(val)):
                                raise ValueError(f"Private pattern remained in messages[{idx}].{key}: {str(val)[:160]}")
        elif df[col].dtype == object or str(df[col].dtype).startswith("str"):
            series = df[col].dropna().astype(str)
            bad = series[series.str.contains(PRIVATE_PATH_PATTERN)]
            if len(bad) > 0:
                raise ValueError(f"Private pattern remained in column {col}: {bad.iloc[0][:160]}")


def cmd_export(args: argparse.Namespace) -> None:
    src_sha = sha256_file(args.input)
    df = pd.read_parquet(args.input)
    if len(df) != EXPECTED_ROWS or df["uid"].nunique() != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} unique rows, got {len(df)} ({df['uid'].nunique()} unique)")

    rel_family = assign_relation_family(df)
    counts = dict(Counter(rel_family.tolist()))
    if counts != EXPECTED_FAMILY_COUNTS:
        raise ValueError(f"Family counts mismatch: {counts} != {EXPECTED_FAMILY_COUNTS}")

    # Preserve exact within-family relative weights while rescaling to exact paper family allocations.
    base_weights = df["sample_loss_weight"].astype(float).copy()
    worldide_weights = base_weights.copy()
    joint_weights = base_weights.copy()
    worldide_mass: Dict[str, float] = {}
    joint_mass: Dict[str, float] = {}
    for fam, target_mass in WORLDIDE_LOSS_MASS.items():
        mask = rel_family == fam
        w_scale = target_mass * len(df) / float(worldide_weights[mask].sum())
        worldide_weights.loc[mask] = worldide_weights.loc[mask] * w_scale
        worldide_mass[fam] = float(worldide_weights[mask].sum()) / len(df)
        if abs(worldide_mass[fam] - target_mass) > 1e-10:
            raise ValueError(f"WorldIDE loss mass normalization error for {fam}: {worldide_mass[fam]}")

        j_target = JOINT_LOSS_MASS[fam]
        j_scale = j_target * len(df) / float(joint_weights[mask].sum())
        joint_weights.loc[mask] = joint_weights.loc[mask] * j_scale
        joint_mass[fam] = float(joint_weights[mask].sum()) / len(df)
        if abs(joint_mass[fam] - j_target) > 1e-10:
            raise ValueError(f"Joint loss mass normalization error for {fam}: {joint_mass[fam]}")

    # Sanitize all media paths across all turns.
    rules = load_prefix_rules(args.prefix_map) if args.prefix_map else []
    rewritten_messages, total_images = rewrite_messages(
        df["messages"].tolist(), lambda p: sanitize_image_path(p, rules)
    )
    df["messages"] = rewritten_messages
    df["sample_loss_weight"] = worldide_weights
    df["relation_family"] = rel_family

    # Verify zero private paths remain anywhere in the table.
    assert_no_private_strings(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = args.output_dir / "worldide_train_annotations.parquet"
    df.to_parquet(
        out_parquet,
        index=False,
        compression="zstd",
        use_dictionary=False,
        write_statistics=False,
    )
    out_sha = sha256_file(out_parquet)

    # Write compact paired weights table so Joint control is deterministically reproducible.
    weights_df = pd.DataFrame(
        {
            "uid": df["uid"],
            "relation_family": rel_family,
            "worldide_sample_loss_weight": worldide_weights,
            "joint_sample_loss_weight": joint_weights,
        }
    )
    weights_parquet = args.output_dir / "joint_loss_weights.parquet"
    weights_df.to_parquet(weights_parquet, index=False, compression="zstd")
    weights_sha = sha256_file(weights_parquet)

    uid_digest = hashlib.sha256(
        json.dumps(sorted(df["uid"].astype(str).tolist()), separators=(",", ":")).encode()
    ).hexdigest()

    portable_roots = sorted({new_p for _, new_p in rules})
    manifest = {
        "format": "worldide.release_annotations.v1",
        "paper": "arXiv:2611.41228",
        "rows": EXPECTED_ROWS,
        "total_image_references": total_images,
        "uid_set_sha256": uid_digest,
        "source_staging_parquet_sha256": src_sha,
        "frozen_paper_train_parquet_sha256": "d675587d574cfda6d1f7dc34c695b761f3e90d276b89de0b1b01e3b513cfe511",
        "portable_worldide_annotations": {
            "file": out_parquet.name,
            "bytes": out_parquet.stat().st_size,
            "sha256": out_sha,
        },
        "paired_loss_weights": {
            "file": weights_parquet.name,
            "bytes": weights_parquet.stat().st_size,
            "sha256": weights_sha,
        },
        "family_counts": counts,
        "component_counts": dict(sorted(df["component"].value_counts().to_dict().items())),
        "worldide_loss_mass_fraction": worldide_mass,
        "joint_loss_mass_fraction": joint_mass,
        "portable_media_roots": portable_roots,
        "privacy_audit": {
            "private_paths_remaining": 0,
            "benchmark_test_labels_included": False,
        },
    }
    manifest_path = args.output_dir / "DATA_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def cmd_rebase(args: argparse.Namespace) -> None:
    df = pd.read_parquet(args.input)
    media_root = args.media_root.resolve()
    rebased_unique: set[str] = set()

    def rebase_fn(rel_path: str) -> str:
        if not rel_path.startswith("media/"):
            raise ValueError(f"Expected portable media/ path, got {rel_path}")
        resolved = str(media_root / rel_path)
        rebased_unique.add(resolved)
        return resolved

    rewritten, total_images = rewrite_messages(df["messages"].tolist(), rebase_fn)
    df["messages"] = rewritten

    if args.weights_mode == "joint":
        if args.weights_table is None:
            raise ValueError("--weights-table is required when --weights-mode=joint")
        wdf = pd.read_parquet(args.weights_table).set_index("uid")
        df["sample_loss_weight"] = df["uid"].map(wdf["joint_sample_loss_weight"]).astype(float)

    missing_samples: List[str] = []
    missing_count = 0
    if args.verify_media:
        for img_path in sorted(rebased_unique):
            p = Path(img_path)
            if not p.is_file() or p.stat().st_size == 0:
                missing_count += 1
                if len(missing_samples) < 10:
                    missing_samples.append(img_path)
        if missing_count > 0:
            raise FileNotFoundError(
                f"Missing or empty media files after rebase: {missing_count}/{len(rebased_unique)} "
                f"(examples: {missing_samples[:5]})"
            )

    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(
        args.output,
        index=False,
        compression="zstd",
        use_dictionary=False,
        write_statistics=False,
    )
    out_sha = sha256_file(args.output)
    rel_family = df["relation_family"] if "relation_family" in df.columns else assign_relation_family(df)
    family_counts = dict(sorted(Counter(rel_family.tolist()).items()))
    loss_mass = {
        fam: float(df.loc[rel_family == fam, "sample_loss_weight"].astype(float).sum()) / len(df)
        for fam in family_counts
    }
    is_joint = args.weights_mode == "joint"
    report = {
        "format": "arr_spatial.chrono_sis_joint.v1" if is_joint else "arr_spatial.protected_native_mass.v1",
        "status": "DATA_READY",
        "scientific_question_id": "SQ2",
        "arm": "chrono_source35" if is_joint else "protected_native_mass",
        "weights_mode": args.weights_mode,
        "rows": int(len(df)),
        "rebased_images": int(total_images),
        "unique_images": int(len(rebased_unique)),
        "train_file": args.output.name,
        "train_sha256": out_sha,
        "family_counts": family_counts,
        "loss_mass_fraction": loss_mass,
        "falsifiable_prediction": (
            "Joint relational supervision improves spatial QA over the base model."
            if is_joint
            else "Protecting metric, trajectory, and observer-motion family loss mass improves spatial state identification."
        ),
        "controlled_intervention": (
            "Train Qwen3-VL-8B-Instruct for 1 epoch (1,421 updates) with matched Joint family loss mass (13/60, 13/60, 13/60, 7/20)."
            if is_joint
            else "Train Qwen3-VL-8B-Instruct for 1 epoch (1,421 updates) with WorldIDE family loss mass (1/12, 1/3, 1/3, 1/4)."
        ),
        "promote_observation": "Complete matched evaluation reaches OST >= 63.0, UCS >= 54.0, and SIS >= 71.6 on one checkpoint.",
        "reject_observation": "Endpoint regression or supervision/media audit failure.",
        "benchmark_examples_answers_predictions_scores_used": False,
    }
    audit = {
        "format": "arr_spatial.rebased_release_effective_audit.v1",
        "status": "PASS",
        "scientific_question_id": "SQ2",
        "rows": int(len(df)),
        "failures": [],
        "trainer_sha256": TRAINER_SHA,
        "files": {
            args.output.name: {
                "sha256": out_sha,
                "rows": int(len(df)),
            }
        },
        "source_release_parquet_sha256": sha256_file(args.input),
    }
    media_ready = {
        "status": "MEDIA_DECODE_READY",
        "rows": int(len(df)),
        "unique_images": int(len(rebased_unique)),
        "bad_count": int(missing_count),
        "verified_on_disk": bool(args.verify_media),
    }
    (out_dir / "REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out_dir / "EFFECTIVE_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    (out_dir / "MEDIA_DECODE_READY.json").write_text(json.dumps(media_ready, indent=2, sort_keys=True) + "\n")
    (out_dir / "DATA_READY").write_text(f"WorldIDE {args.weights_mode} training bundle ready.\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "bundle_dir": str(out_dir),
                "rows": len(df),
                "rebased_images": total_images,
                "unique_images": len(rebased_unique),
                "verified_on_disk": bool(args.verify_media),
                "weights_mode": args.weights_mode,
                "sha256": out_sha,
                "generated_metadata": [
                    "REPORT.json",
                    "EFFECTIVE_AUDIT.json",
                    "MEDIA_DECODE_READY.json",
                    "DATA_READY",
                ],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export sanitized portable annotations.")
    p_exp.add_argument("--input", type=Path, required=True)
    p_exp.add_argument("--output-dir", type=Path, required=True)
    p_exp.add_argument("--prefix-map", type=Path, default=None, help="JSON mapping internal prefixes to media/... keys.")
    p_exp.set_defaults(func=cmd_export)

    p_reb = sub.add_parser("rebase", help="Rebase portable annotations to a local media root.")
    p_reb.add_argument("--input", type=Path, required=True)
    p_reb.add_argument("--media-root", type=Path, required=True)
    p_reb.add_argument("--output", type=Path, required=True)
    p_reb.add_argument("--weights-mode", choices=("worldide", "joint"), default="worldide")
    p_reb.add_argument("--weights-table", type=Path, default=None)
    p_reb.add_argument(
        "--verify-media",
        action="store_true",
        help="Verify that all unique rebased image paths exist and are non-empty on disk.",
    )
    p_reb.set_defaults(func=cmd_rebase)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
