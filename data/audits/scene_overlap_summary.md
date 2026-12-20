# Scene & Source Overlap Audit Summary (Frozen 45,472-Row Training Set)

Audit date: 2026-11-25. Scope: Deterministic census across all `45,472` rows of the frozen WorldIDE training table (physical SHA-256 `d675587d574cfda6d1f7dc34c695b761f3e90d276b89de0b1b01e3b513cfe511`, UID-set SHA-256 `3aa431b0bf4d6fe00c437bdb22f641ef00a209a1ee6922f33342e368143962e7`) against complete held-out test source lists for OST-Bench, UCS-Bench, SIS-Bench, and the diagnostic State Plane / PairAcc probes.

## 1. Exact Source ID Overlap (Scan / Capture / Video ID)

| Training Family | OST Test (1,386 sources) | UCS Test (532 videos) | SIS Test (1,601 videos) |
|---|---:|---:|---:|
| Categorical (30,635 rows) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Metric — ScanNet + ARKit (2,545 rows) | **148 (10.68%)** | 0 (0.00%) | 0 (0.00%) |
| Trajectory — OST Train (6,381 rows) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Observer Motion — SIS Train (5,911 rows) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

## 2. Physical-Space Reconciliation (Same Room / Visit, Different Capture)

- **Metric (ScanNet) → OST Test:** `148` exact ScanNet scan IDs (`296` metric rows, `1,131` OST turns). Grouping by ScanNet physical space (`sceneXXXX`) covers `89` physical spaces and **`209 / 1,386` OST test scans** (`15.08%`, `1,573` turns), including `61` test scans with distinct scan IDs in training-seen rooms.
- **Trajectory (OST Train) → OST Test:** `0` exact capture ID overlap; official ARKit `visit_id` mapping identifies `1` shared visit (`visit_id=381879`), involving `2` test captures (`20` turns). `8` training ARKit captures lack an official visit entry and are tracked as unresolved rather than certified disjoint.
- **Combined OST Known Exposure:** **`211 / 1,386` test captures/regions (`15.22%`, `90` known spaces/visits, `1,593` turns)**. The remaining `1,175` OST sources have no known overlap. Exact per-source membership is provided in `ost_overlap_membership.csv` and `overlapping_sources.csv`.
- **UCS-Bench:** All `60` ScanNet-mapped UCS test videos (including `scene0715_00`) have **0 overlap** with the `781` training ScanNet scans / `443` spaces. The remaining `472` non-ScanNet UCS videos lack physical-space metadata in the audit bundle.
- **SIS-Bench:** `0 / 1,601` literal normalized video-path overlap. Geographic/flight-session disjointness is not externally annotated in the upstream UAV release.
- **Diagnostic Probes (130 captures / 119 visits / 626 PairAcc pairs):** Held out from probe-head fitting (`559` train / `130` validation captures), but `130 / 130` captures (`119 / 119` visits; both sides of all `626` pairs) appear in the encoder SFT training sources (OST train + ARKit rotation). Accordingly, probe and PairAcc diagnostics measure behavior on encoder-seen sources rather than unseen physical environments.

> Note: Upstream scene overlap does **not** imply benchmark test question or answer leakage—zero test questions, options, answers, predictions, or scores enter training.
