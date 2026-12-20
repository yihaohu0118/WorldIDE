"""Verify literal source-video isolation for the selected SIS supervision."""

import argparse
import json
from pathlib import Path

import pandas as pd


def normalized(path: str) -> str:
    parts = Path(path).parts
    if parts and parts[0] == "UAVideo":
        parts = parts[1:]
    return "/".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    train = pd.read_parquet(args.train, columns=["worldide_family", "data_certificate"])
    sis = train.loc[train.worldide_family == "sis_native", "data_certificate"]
    train_videos = {normalized(json.loads(value)["source_video"]) for value in sis}
    rows = [json.loads(line) for line in args.test.read_text().splitlines() if line.strip()]
    test_videos = {normalized(row["video_path"]) for row in rows}
    overlap = sorted(train_videos & test_videos)
    result = {
        "format": "arr_spatial.sis_train_test_video_isolation.v1",
        "status": "PASS" if not overlap else "FAIL",
        "train_rows": len(sis),
        "train_videos": len(train_videos),
        "test_questions": len(rows),
        "test_videos": len(test_videos),
        "literal_video_overlap": len(overlap),
        "overlapping_videos": overlap,
        "scope": "normalized literal video paths; author-declared source split",
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    assert len(sis) == 5911 and len(rows) == 4856
    assert not overlap, overlap[:5]


if __name__ == "__main__":
    main()
