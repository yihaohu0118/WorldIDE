#!/usr/bin/env python3
"""Score native same-answer/different-relation readout with paired source bootstrap."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


ARMS = ("official_base", "joint", "worldide")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(operator: str, response: str) -> Any | None:
    text = response.casefold().strip()
    if operator == "signed_sector":
        match = re.search(r"\b(ahead|right|behind|left)\b", text)
        return match.group(1) if match else None
    if operator == "within_distance":
        match = re.search(r"\b(yes|no)\b", text)
        return (match.group(1) == "yes") if match else None
    if operator == "first_seen_turn":
        match = re.search(r"(?<!\d)([1-4])(?!\d)", text)
        return int(match.group(1)) if match else None
    raise ValueError(operator)


def bootstrap(frame: pd.DataFrame, column: str, seed: int, resamples: int) -> dict[str, Any]:
    grouped = frame.groupby("video_pair_cluster")[column].mean().to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(grouped), size=(resamples, len(grouped)))
    values = grouped[draws].mean(axis=1)
    return {"clusters": len(grouped), "mean_percent": 100.0 * float(grouped.mean()),
            "ci95_percent": [100.0 * float(np.quantile(values, 0.025)),
                             100.0 * float(np.quantile(values, 0.975))]}


def paired_bootstrap(frame: pd.DataFrame, left: str, right: str, seed: int,
                     resamples: int) -> dict[str, Any]:
    grouped = frame.groupby("video_pair_cluster")[[f"{left}_pair_correct",
                                                    f"{right}_pair_correct"]].mean()
    delta = (grouped.iloc[:, 0] - grouped.iloc[:, 1]).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(resamples, len(delta)))
    values = delta[draws].mean(axis=1)
    return {"clusters": len(delta), "mean_delta_points": 100.0 * float(delta.mean()),
            "ci95_points": [100.0 * float(np.quantile(values, 0.025)),
                            100.0 * float(np.quantile(values, 0.975))]}


def load_arm(root: Path, arm: str) -> pd.DataFrame:
    files = sorted((root / "predictions").glob("shard*.jsonl"),
                   key=lambda p: int(p.stem.removeprefix("shard")))
    if len(files) != 8:
        raise ValueError(f"{arm} lacks eight prediction shards")
    rows = [json.loads(line) for path in files for line in path.read_text().splitlines() if line]
    frame = pd.DataFrame.from_records(rows)
    if len(frame) != 1252 or frame.case_id.nunique() != 1252 or set(frame.arm) != {arm}:
        raise ValueError(f"{arm} coverage mismatch")
    frame["parsed_prediction"] = [parse(op, response) for op, response in
                                  zip(frame.operator, frame.response)]
    frame["valid"] = frame.parsed_prediction.notna()
    frame["correct"] = [pred == target for pred, target in
                        zip(frame.parsed_prediction, frame.target)]
    return frame.sort_values("case_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    roots = {}
    for raw in args.arm:
        name, path = raw.split("=", 1)
        roots[name] = Path(path)
    if set(roots) != set(ARMS):
        raise ValueError("three arms required")
    pairs = pd.read_csv(args.pairs)
    if len(pairs) != 626:
        raise ValueError("pair coverage changed")
    pairs["video_pair_cluster"] = pairs.apply(
        lambda row: "||".join(sorted([row.left_physical_video, row.right_physical_video])), axis=1)
    frames = {arm: load_arm(root, arm) for arm, root in roots.items()}
    ids = frames["official_base"].case_id.tolist()
    for arm in ARMS[1:]:
        if frames[arm].case_id.tolist() != ids or frames[arm].target.tolist() != frames["official_base"].target.tolist():
            raise ValueError("arm cases or targets differ")
    for arm in ARMS:
        lookup = frames[arm].set_index("case_id")
        for side in ("left", "right"):
            selected = lookup.loc[pairs[f"{side}_query_uid"]]
            pairs[f"{arm}_{side}_response"] = selected.response.to_numpy()
            pairs[f"{arm}_{side}_prediction"] = selected.parsed_prediction.to_numpy()
            pairs[f"{arm}_{side}_valid"] = selected.valid.to_numpy()
            pairs[f"{arm}_{side}_correct"] = selected.correct.to_numpy()
        pairs[f"{arm}_pair_correct"] = (pairs[f"{arm}_left_correct"]
                                         & pairs[f"{arm}_right_correct"])

    statistics: dict[str, Any] = {
        "format": "arr_spatial.native_aliasing_result.v1", "status": "complete",
        "pair_definitions_sha256": sha256(args.pairs), "families": {},
    }
    summary_rows = []
    for family, group in pairs.groupby("pair_family"):
        family_result: dict[str, Any] = {"pairs": len(group), "arms": {}, "paired_differences": {}}
        for arm in ARMS:
            pair_result = bootstrap(group, f"{arm}_pair_correct", args.seed, args.resamples)
            single = 50.0 * float(group[f"{arm}_left_correct"].mean()
                                  + group[f"{arm}_right_correct"].mean())
            valid = 50.0 * float(group[f"{arm}_left_valid"].mean()
                                 + group[f"{arm}_right_valid"].mean())
            pair_result.update({"pair_accuracy_percent": 100.0 * float(group[f"{arm}_pair_correct"].mean()),
                                "single_accuracy_percent": single,
                                "valid_output_percent": valid})
            family_result["arms"][arm] = pair_result
            summary_rows.append({"pair_family": family, "encoder": arm, "pairs": len(group),
                                 "single_accuracy_percent": single,
                                 "pair_accuracy_percent": pair_result["pair_accuracy_percent"],
                                 "valid_output_percent": valid})
        for left, right in (("joint", "official_base"), ("worldide", "official_base"),
                            ("worldide", "joint")):
            family_result["paired_differences"][f"{left}_minus_{right}"] = paired_bootstrap(
                group, left, right, args.seed, args.resamples)
        statistics["families"][family] = family_result
    statistics["pooled"] = {}
    for arm in ARMS:
        statistics["pooled"][arm] = {
            **bootstrap(pairs, f"{arm}_pair_correct", args.seed, args.resamples),
            "pair_accuracy_percent": 100.0 * float(pairs[f"{arm}_pair_correct"].mean()),
            "single_accuracy_percent": 50.0 * float(
                pairs[f"{arm}_left_correct"].mean() + pairs[f"{arm}_right_correct"].mean()),
        }
    statistics["pooled"]["paired_differences"] = {
        f"{left}_minus_{right}": paired_bootstrap(pairs, left, right, args.seed, args.resamples)
        for left, right in (("joint", "official_base"), ("worldide", "official_base"),
                            ("worldide", "joint"))
    }
    statistics["claim_boundary"] = (
        "Native operation-conditioned diagnostic on frozen source-only pairs; official benchmark "
        "scores and checkpoint selection are unchanged."
    )

    args.output_dir.mkdir(parents=True)
    summary = pd.DataFrame.from_records(summary_rows)
    summary.to_csv(args.output_dir / "native_aliasing_summary.csv", index=False)
    pairs.to_csv(args.output_dir / "native_aliasing_pairs.csv", index=False)
    case_rows = []
    for arm in ARMS:
        value = frames[arm].copy(); value["encoder"] = arm; case_rows.append(value)
    pd.concat(case_rows, ignore_index=True).to_csv(args.output_dir / "native_aliasing_cases_scored.csv", index=False)
    (args.output_dir / "native_aliasing_statistics.json").write_text(
        json.dumps(statistics, indent=2, sort_keys=True) + "\n")
    labels = {"official_base": "Official base", "joint": "Joint", "worldide": "WorldIDE"}
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{\textbf{Native same-answer/different-relation distinguishability} (\%). Pair accuracy requires both histories to receive the correct target-operation answer.}",
             r"\label{tab:native-aliasing}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
             r"Pair family & Encoder & Single & Pair \\", r"\midrule"]
    short = {"same_threshold_answer_different_sector": "Distance $=$, sector $\\ne$",
             "same_sector_different_threshold_answer": "Sector $=$, threshold $\\ne$",
             "same_sector_distance_different_first_seen": "Layout $=$, first-seen $\\ne$"}
    for family in sorted(statistics["families"]):
        for arm in ARMS:
            value = statistics["families"][family]["arms"][arm]
            lines.append(f"{short[family]} & {labels[arm]} & {value['single_accuracy_percent']:.2f} & {value['pair_accuracy_percent']:.2f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (args.output_dir / "native_aliasing_table.tex").write_text("\n".join(lines))
    manifest = {path.name: sha256(path) for path in sorted(args.output_dir.iterdir()) if path.is_file()}
    (args.output_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(statistics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
