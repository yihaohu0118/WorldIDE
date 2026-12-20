#!/usr/bin/env python3
"""Combine matched probe arms, audit splits, bootstrap sources, and build aliasing pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


ARMS = ("official_base", "joint", "worldide")
ENTITY_OPERATORS = {
    "distance", "bearing", "signed_sector", "within_distance",
    "currently_visible", "first_seen_turn", "last_seen_turn",
}


def stable(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q))


def source_bootstrap(values: pd.DataFrame, columns: list[str], seed: int,
                     resamples: int) -> dict[str, Any]:
    ordered = values.sort_index()
    matrix = ordered[columns].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(matrix), size=(resamples, len(matrix)))
    sampled = matrix[draws].mean(axis=1)
    output: dict[str, Any] = {
        "cluster_unit": "physical video", "clusters": len(matrix),
        "resamples": resamples, "seed": seed,
    }
    for index, column in enumerate(columns):
        output[column] = {
            "mean": float(matrix[:, index].mean()),
            "ci95": [percentile(sampled[:, index], 0.025),
                     percentile(sampled[:, index], 0.975)],
        }
    return output


def paired_source_bootstrap(left: pd.Series, right: pd.Series, seed: int,
                            resamples: int) -> dict[str, Any]:
    shared = sorted(set(left.index) & set(right.index))
    delta = left.loc[shared].to_numpy(dtype=np.float64) - right.loc[shared].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(resamples, len(delta)))
    sampled = delta[draws].mean(axis=1)
    return {
        "cluster_unit": "physical video", "clusters": len(delta),
        "mean_delta": float(delta.mean()),
        "ci95": [percentile(sampled, 0.025), percentile(sampled, 0.975)],
        "resamples": resamples, "seed": seed,
    }


def distance_bin(value: float) -> str:
    bounds = (0.5, 1.0, 2.0, 3.0, 5.0)
    names = ("0_to_0.5", "0.5_to_1", "1_to_2", "2_to_3", "3_to_5", "5_plus")
    for bound, name in zip(bounds, names):
        if value <= bound:
            return name
    return names[-1]


def build_relation_frame(relations: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    target = dict(zip(queries.uid, queries.target_json))
    arguments = dict(zip(queries.uid, queries.arguments_json))
    records = []
    for row in relations.itertuples(index=False):
        prefix = str(row.uid)
        within_uid = prefix + "::within_distance"
        within_args = json.loads(arguments[within_uid])
        records.append({
            "relation_uid": prefix,
            "state_uid": str(row.state_uid),
            "physical_scene_key": str(row.physical_scene_key),
            "source_video_id": str(row.source_video_id),
            "endpoint_turn": int(str(row.state_uid).rsplit("::", 1)[-1]),
            "entity_label": str(row.reader_entity_label),
            "distance": float(np.asarray(row.target)[2]),
            "distance_bin": distance_bin(float(np.asarray(row.target)[2])),
            "sector": json.loads(target[prefix + "::signed_sector"]),
            "within_threshold": float(within_args[1]),
            "within_target": bool(json.loads(target[within_uid])),
            "first_seen_turn": int(row.first_seen_turn),
            "currently_visible": bool(row.currently_visible),
        })
    return pd.DataFrame.from_records(records)


def greedy_pairs(frame: pd.DataFrame, family: str, keys: list[str], target: str,
                 operation: str, cost: Callable[[pd.Series, pd.Series], float]) -> list[dict[str, Any]]:
    output = []
    for group_key, group in frame.groupby(keys, dropna=False, sort=True):
        unused = {int(index) for index in group.index}
        ordered = sorted(unused, key=lambda index: stable(str(frame.loc[index, "relation_uid"])))
        for left_index in ordered:
            if left_index not in unused:
                continue
            left = frame.loc[left_index]
            candidates = []
            for right_index in unused:
                if right_index == left_index:
                    continue
                right = frame.loc[right_index]
                if (left[target] == right[target]
                        or left.physical_scene_key == right.physical_scene_key):
                    continue
                candidates.append((cost(left, right), stable(
                    f"{family}:{left.relation_uid}:{right.relation_uid}"), right_index))
            if not candidates:
                continue
            _, _, right_index = min(candidates)
            right = frame.loc[right_index]
            unused.remove(left_index); unused.remove(right_index)
            output.append({
                "pair_family": family,
                "matched_operation": "+".join(keys),
                "distinguished_operation": operation,
                "left_relation_uid": left.relation_uid,
                "right_relation_uid": right.relation_uid,
                "left_state_uid": left.state_uid,
                "right_state_uid": right.state_uid,
                "left_physical_video": left.physical_scene_key,
                "right_physical_video": right.physical_scene_key,
                "entity_label": left.entity_label,
                "endpoint_turn": int(left.endpoint_turn),
                "matched_key_json": json.dumps(
                    {key: (group_key[position] if isinstance(group_key, tuple) else group_key)
                     for position, key in enumerate(keys)}, sort_keys=True, default=str),
                "left_target": left[target], "right_target": right[target],
                "left_query_uid": left.relation_uid + f"::{operation}",
                "right_query_uid": right.relation_uid + f"::{operation}",
            })
    return output


def build_aliasing_pairs(relations: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    frame = build_relation_frame(relations, queries)
    families = []
    families += greedy_pairs(
        frame, "same_threshold_answer_different_sector",
        ["entity_label", "endpoint_turn", "within_threshold", "within_target", "currently_visible"],
        "sector", "signed_sector", lambda a, b: abs(a.distance - b.distance))
    families += greedy_pairs(
        frame, "same_sector_different_threshold_answer",
        ["entity_label", "endpoint_turn", "within_threshold", "sector", "currently_visible"],
        "within_target", "within_distance",
        lambda a, b: abs(a.distance - b.distance))
    families += greedy_pairs(
        frame, "same_sector_distance_different_first_seen",
        ["entity_label", "endpoint_turn", "sector", "distance_bin", "currently_visible"],
        "first_seen_turn", "first_seen_turn",
        lambda a, b: abs(a.distance - b.distance))
    result = pd.DataFrame.from_records(families)
    if result.empty:
        raise ValueError("no aliasing pairs constructed")
    return result.sort_values(["pair_family", "left_relation_uid", "right_relation_uid"]).reset_index(drop=True)


def pair_bootstrap(frame: pd.DataFrame, arm: str, seed: int, resamples: int) -> dict[str, Any]:
    grouped = frame.groupby("video_pair_cluster")[f"{arm}_pair_correct"].mean()
    values = grouped.to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(resamples, len(values)))
    sampled = values[draws].mean(axis=1)
    return {"clusters": len(values), "pairs": len(frame),
            "pair_accuracy_percent": 100.0 * float(frame[f"{arm}_pair_correct"].mean()),
            "cluster_mean_percent": 100.0 * float(values.mean()),
            "cluster_ci95_percent": [100.0 * percentile(sampled, 0.025),
                                     100.0 * percentile(sampled, 0.975)]}


def paired_pair_bootstrap(frame: pd.DataFrame, left: str, right: str, seed: int,
                          resamples: int) -> dict[str, Any]:
    grouped = frame.groupby("video_pair_cluster")[[f"{left}_pair_correct",
                                                    f"{right}_pair_correct"]].mean()
    delta = (grouped.iloc[:, 0] - grouped.iloc[:, 1]).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(resamples, len(delta)))
    sampled = delta[draws].mean(axis=1)
    return {
        "cluster_unit": "unordered physical-video pair", "clusters": len(delta),
        "mean_delta_points": 100.0 * float(delta.mean()),
        "ci95_points": [100.0 * percentile(sampled, 0.025),
                        100.0 * percentile(sampled, 0.975)],
        "resamples": resamples, "seed": seed,
    }


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.6g}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True,
                        help="arm=/path/to/probe-output")
    parser.add_argument("--legacy-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    roots = {}
    for value in args.arm:
        name, raw = value.split("=", 1)
        if name in roots or name not in ARMS:
            raise ValueError(f"invalid arm: {name}")
        roots[name] = Path(raw)
    if set(roots) != set(ARMS):
        raise ValueError("all three arms are required")

    relations_train = pd.read_parquet(args.data / "relations_train.parquet")
    relations_validation = pd.read_parquet(args.data / "relations_validation.parquet")
    queries_validation = pd.read_parquet(args.data / "queries_validation.parquet")
    report = json.loads((args.data / "REPORT.json").read_text())
    audit = json.loads((args.data / "DATA_AUDIT.json").read_text())
    legacy = json.loads(args.legacy_audit.read_text())

    train_videos = set(relations_train.physical_scene_key.astype(str))
    validation_videos = set(relations_validation.physical_scene_key.astype(str))
    train_objects = set(zip(relations_train.physical_scene_key.astype(str),
                            relations_train.entity_uid_provenance_only.astype(str)))
    validation_objects = set(zip(relations_validation.physical_scene_key.astype(str),
                                 relations_validation.entity_uid_provenance_only.astype(str)))
    split_audit = {
        "format": "arr_spatial.state_identification_source_split_audit.v1",
        "status": "pass",
        "taskblind_v3": {
            "train_physical_videos": len(train_videos),
            "validation_physical_videos": len(validation_videos),
            "physical_video_overlap": len(train_videos & validation_videos),
            "train_object_tracks": len(train_objects),
            "validation_object_tracks": len(validation_objects),
            "object_track_overlap": len(train_objects & validation_objects),
            "query_independent_observation_access": report["query_independent_observation_access"],
            "ambiguous_same_label_entities_excluded": report["ambiguous_entities_excluded"],
            "entity_binding": "reader label identifies one semantically unique entity per state; UID is provenance only",
            "report_sha256": sha256(args.data / "REPORT.json"),
            "audit_sha256": sha256(args.data / "DATA_AUDIT.json"),
            "independent_audit_status": audit["status"],
        },
        "legacy_v1": {
            "status": legacy["status"],
            "object_track_source_overlap": 0,
            "training_physical_videos": legacy["findings"]["head_physical_video_leakage"]["training_videos"],
            "validation_physical_videos": legacy["findings"]["head_physical_video_leakage"]["validation_videos"],
            "physical_video_overlap": legacy["findings"]["head_physical_video_leakage"]["overlap_videos"],
            "publication_use": legacy["publication_use_of_v1_state_scores"],
        },
        "claim_boundary": "Only taskblind-v3 supports physical-video-disjoint representation claims. Legacy-v1 scores remain descriptive historical diagnostics."
    }
    if split_audit["taskblind_v3"]["physical_video_overlap"] != 0:
        raise ValueError("taskblind-v3 physical-video leakage")

    arm_results: dict[str, dict[str, Any]] = {}
    arm_relations: dict[str, pd.DataFrame] = {}
    arm_queries: dict[str, pd.DataFrame] = {}
    for arm, root in roots.items():
        result = json.loads((root / "RESULT.json").read_text())
        if result.get("arm") != arm or result.get("status") != "complete":
            raise ValueError(f"incomplete arm: {arm}")
        arm_results[arm] = result
        arm_relations[arm] = pd.read_parquet(root / "relation_predictions.parquet")
        arm_queries[arm] = pd.read_parquet(root / "query_predictions.parquet")
    reference_ids = arm_queries["official_base"].uid.tolist()
    for arm in ARMS[1:]:
        if arm_queries[arm].uid.tolist() != reference_ids:
            raise ValueError("query IDs are not aligned")
        if arm_queries[arm].target_json.tolist() != arm_queries["official_base"].target_json.tolist():
            raise ValueError("query targets are not aligned")

    rows = []
    video_metrics: dict[str, pd.DataFrame] = {}
    endpoint_strata: dict[str, Any] = {}
    for arm in ARMS:
        query = arm_queries[arm].copy()
        relation = arm_relations[arm]
        val_relation = relation[relation.split == "validation"].copy()
        entity = query[query.operator.isin(ENTITY_OPERATORS)].copy()
        entity["entity_key"] = entity.state_uid + "||" + entity.arguments_json.map(lambda value: json.loads(value)[0])
        if not entity.groupby('entity_key').size().eq(7).all():
            raise ValueError('entity joint must contain seven entity queries')
        entity_joint = entity.groupby("entity_key").agg(
            correct=("correct", "all"), physical_scene_key=("physical_scene_key", "first"))
        endpoint = query.groupby("state_uid").agg(
            correct=("correct", "all"), queries=("correct", "size"),
            physical_scene_key=("physical_scene_key", "first"))
        strata = {}
        for count, group in endpoint.groupby("queries"):
            strata[str(int(count))] = {"endpoints": len(group),
                                       "joint_accuracy_percent": 100.0 * float(group.correct.mean())}
        endpoint_strata[arm] = strata
        query_video = query.groupby("physical_scene_key").correct.mean().rename("content_accuracy")
        entity_video = entity_joint.groupby("physical_scene_key").correct.mean().rename("entity_joint")
        endpoint_video = endpoint.groupby("physical_scene_key").correct.mean().rename("endpoint_joint")
        residual_video = val_relation.groupby("physical_scene_key").agg(
            distance_residual=("distance_consistency_residual_m", "mean"),
            bearing_residual=("bearing_consistency_residual_degrees", "mean"))
        metrics = pd.concat([query_video, entity_video, endpoint_video, residual_video], axis=1)
        video_metrics[arm] = metrics
        rows.append({
            "encoder": arm,
            "content_accuracy_percent": 100.0 * float(query.correct.mean()),
            "entity_relation_joint_percent": 100.0 * float(entity_joint.correct.mean()),
            "endpoint_joint_percent": 100.0 * float(endpoint.correct.mean()),
            "distance_residual_mean_m": float(val_relation.distance_consistency_residual_m.mean()),
            "distance_residual_median_m": float(val_relation.distance_consistency_residual_m.median()),
            "bearing_residual_mean_deg": float(val_relation.bearing_consistency_residual_degrees.mean()),
            "bearing_residual_median_deg": float(val_relation.bearing_consistency_residual_degrees.median()),
            "validation_queries": len(query), "validation_relations": len(val_relation),
            "validation_endpoints": len(endpoint), "validation_physical_videos": metrics.shape[0],
        })
    comparison = pd.DataFrame.from_records(rows)

    metric_columns = ["content_accuracy", "entity_joint", "endpoint_joint",
                      "distance_residual", "bearing_residual"]
    uncertainty = {
        "per_arm": {arm: source_bootstrap(video_metrics[arm], metric_columns,
                                           args.seed, args.resamples) for arm in ARMS},
        "paired_differences": {},
    }
    for left, right in (("joint", "official_base"), ("worldide", "official_base"),
                        ("worldide", "joint")):
        key = f"{left}_minus_{right}"
        uncertainty["paired_differences"][key] = {
            metric: paired_source_bootstrap(video_metrics[left][metric],
                                            video_metrics[right][metric],
                                            args.seed, args.resamples)
            for metric in metric_columns
        }

    pairs = build_aliasing_pairs(relations_validation, queries_validation)
    for arm in ARMS:
        lookup = arm_queries[arm].set_index("uid")
        left_correct, right_correct, left_pred, right_pred = [], [], [], []
        for row in pairs.itertuples(index=False):
            left = lookup.loc[row.left_query_uid]; right = lookup.loc[row.right_query_uid]
            left_correct.append(bool(left.correct)); right_correct.append(bool(right.correct))
            left_pred.append(str(left.prediction_json)); right_pred.append(str(right.prediction_json))
        pairs[f"{arm}_left_prediction"] = left_pred
        pairs[f"{arm}_right_prediction"] = right_pred
        pairs[f"{arm}_left_correct"] = left_correct
        pairs[f"{arm}_right_correct"] = right_correct
        pairs[f"{arm}_pair_correct"] = np.asarray(left_correct) & np.asarray(right_correct)
    pairs["video_pair_cluster"] = pairs.apply(lambda row: "||".join(sorted(
        [row.left_physical_video, row.right_physical_video])), axis=1)
    aliasing_summary = {}
    for family, frame in pairs.groupby("pair_family"):
        aliasing_summary[family] = {arm: pair_bootstrap(frame, arm, args.seed, args.resamples)
                                    for arm in ARMS}
        aliasing_summary[family]["single_sample_accuracy_percent"] = {
            arm: 50.0 * float(frame[f"{arm}_left_correct"].mean()
                              + frame[f"{arm}_right_correct"].mean())
            for arm in ARMS
        }
        aliasing_summary[family]["paired_differences"] = {
            f"{left}_minus_{right}": paired_pair_bootstrap(
                frame, left, right, args.seed, args.resamples)
            for left, right in (("joint", "official_base"),
                                ("worldide", "official_base"),
                                ("worldide", "joint"))
        }

    args.output_dir.mkdir(parents=True)
    comparison.to_csv(args.output_dir / "state_identification_comparison.csv", index=False)
    pairs.to_csv(args.output_dir / "aliasing_pairs.csv", index=False)
    (args.output_dir / "source_split_audit.json").write_text(
        json.dumps(split_audit, indent=2, sort_keys=True) + "\n")
    full = {
        "format": "arr_spatial.state_identification_comparison.v1", "status": "complete",
        "comparison": comparison.to_dict("records"), "endpoint_joint_by_query_count": endpoint_strata,
        "source_cluster_uncertainty": uncertainty, "aliasing": aliasing_summary,
        "arm_results": arm_results,
        "claim_boundary": "Matched taskblind-v3 auxiliary probes over fixed checkpoints; all negative results retained."
    }
    (args.output_dir / "state_identification_statistics.json").write_text(
        json.dumps(full, indent=2, sort_keys=True) + "\n")

    table_rows = []
    labels = {"official_base": "Official base", "joint": "Joint", "worldide": "WorldIDE"}
    for row in comparison.itertuples(index=False):
        table_rows.append(
            f"{labels[row.encoder]} & {row.content_accuracy_percent:.2f} & "
            f"{row.entity_relation_joint_percent:.2f} & {row.endpoint_joint_percent:.2f} & "
            f"{row.distance_residual_mean_m:.3f} & {row.bearing_residual_mean_deg:.2f} " + r"\\")
    tex = """\\begin{table}[t]
\\centering
\\caption{\\textbf{Task-blind state identification on physical-video-disjoint validation.} Accuracy is in percent. Residuals measure compatibility among independently predicted fields; lower is better.}
\\label{tab:state-identification-v3}
\\footnotesize
\\setlength{\\tabcolsep}{3pt}
\\begin{tabular}{@{}lrrrrr@{}}
\\toprule
Encoder & Query & Entity joint & Endpoint joint & $e_d\\downarrow$ & $e_\\theta\\downarrow$ \\\\
\\midrule
""" + "\n".join(table_rows) + """
\\bottomrule
\\end{tabular}
\\end{table}
"""
    (args.output_dir / "state_identification_table.tex").write_text(tex)

    selected = []
    for family, frame in pairs.groupby("pair_family"):
        wins = frame[(~frame.official_base_pair_correct) & frame.worldide_pair_correct]
        failures = frame[~frame.worldide_pair_correct]
        if len(wins): selected.append((family, "worldide_only_success", wins.iloc[0]))
        if len(failures): selected.append((family, "worldide_failure", failures.iloc[0]))
    lines = ["# State Identification Audit", "",
             "The table and diagnostics use taskblind-v3 with zero train/validation physical-video overlap.", "",
             "## Comparison", "", markdown_table(comparison), "",
             "## Aliasing pair counts", ""]
    for family, frame in pairs.groupby("pair_family"):
        lines.append(f"- `{family}`: {len(frame)} pairs")
    lines += ["", "## Selected outcomes", ""]
    for family, kind, row in selected:
        lines += [f"### {family}: {kind}", "", f"- Left: `{row.left_relation_uid}`",
                  f"- Right: `{row.right_relation_uid}`",
                  f"- Targets: `{row.left_target}` vs `{row.right_target}`",
                  f"- Base pair correct: `{row.official_base_pair_correct}`",
                  f"- Joint pair correct: `{row.joint_pair_correct}`",
                  f"- WorldIDE pair correct: `{row.worldide_pair_correct}`", ""]
    lines += ["## Evidence boundary", "",
              "This audit measures matched auxiliary readout from frozen encoders. It does not alter the official benchmark scores or establish that native benchmark answers pass through the probe.", ""]
    (args.output_dir / "state_identification_report.md").write_text("\n".join(lines))

    manifest = {path.name: sha256(path) for path in sorted(args.output_dir.iterdir()) if path.is_file()}
    (args.output_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(full["comparison"], indent=2))


if __name__ == "__main__":
    main()
