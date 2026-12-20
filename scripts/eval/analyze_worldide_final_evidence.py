#!/usr/bin/env python3
"""Exploratory analysis of frozen WorldIDE native pairs and matched state probes."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_native_aliasing import parse
from analyze_state_identification_v3 import build_relation_frame

ARMS = ("official_base", "joint", "worldide")
ENTITY_OPS = ("distance", "bearing", "signed_sector", "within_distance",
              "currently_visible", "first_seen_turn", "last_seen_turn")
COMBOS = (("distance", "bearing"), ("distance", "signed_sector"),
          ("first_seen_turn", "last_seen_turn"), ("distance", "first_seen_turn"),
          ("bearing", "first_seen_turn"))
STATUS = "exploratory post-hoc analysis"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clean(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [clean(x) for x in v]
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [clean(x) for x in v]
    return v


def ci(draws):
    return [float(x) for x in np.quantile(draws, [.025, .975])]


class Bootstrap:
    def __init__(self, sources, mapping, seed, repeats):
        self.sources = np.asarray([str(v) for v in sources])
        self.mapping = mapping
        self.repeats = repeats
        self.seed = seed
        self.cache = {}

    def weights(self, units, level):
        labels = np.asarray([self.mapping[v] if level == "visit" else v for v in units])
        clusters, inv = np.unique(labels, return_inverse=True)
        key = tuple(clusters)
        if key not in self.cache:
            self.cache[key] = np.random.default_rng(self.seed).multinomial(
                len(clusters), np.ones(len(clusters)) / len(clusters), size=self.repeats)
        return self.cache[key], inv, len(clusters)

    def means(self, values, sources, scale=1., level="visit"):
        values = np.asarray(values, float)
        if values.ndim == 1:
            values = values[:, None]
        w, inv, n = self.weights(sources, level)
        totals = np.zeros((n, values.shape[1]))
        np.add.at(totals, inv, values)
        counts = np.bincount(inv, minlength=n)
        return (scale * values.mean(axis=0),
                scale * (w @ totals) / (w @ counts)[:, None], n)

    def pair_weights(self, left, right, level):
        w, inv, n = self.weights(list(left) + list(right), level)
        li, ri = np.split(inv, 2)
        lw, rw = w[:, li], w[:, ri]
        # Two captures from the same visit belong to one resampled cluster.
        pw = np.where(li[None, :] == ri[None, :], lw, lw * rw)
        return pw, lw, rw, n


def paired_rows(points, draws, names, common):
    out = []
    contrasts = [("joint", "official_base"), ("worldide", "official_base"), ("worldide", "joint")]
    contrasts += [("worldide", n) for n in names if n.startswith("without_")]
    for a, b in contrasts:
        if a not in names or b not in names:
            continue
        i, j = names.index(a), names.index(b)
        lo, hi = ci(draws[:, i] - draws[:, j])
        out.append({**common, "model_a": a, "model_b": b,
                    "difference_a_minus_b": float(points[i] - points[j]),
                    "ci95_low": lo, "ci95_high": hi})
    return out


def load_predictions(root, arm, cases, expected_sha):
    files = sorted((root / "predictions").glob("shard*.jsonl"))
    if not files:
        return None, {"status": "missing", "present": 0, "required": len(cases)}
    rows = []
    identities = set()
    for f in files:
        marker = json.loads(f.with_suffix(".json").read_text())
        assert marker["status"] == "complete" and marker["cases_sha256"] == expected_sha
        assert marker["output_sha256"] == digest(f)
        identities.add(marker["model_marker_sha256"])
        rows.extend(json.loads(x) for x in f.read_text().splitlines() if x)
    assert len(identities) == 1, (arm, identities)
    data = pd.DataFrame(rows)
    assert not data.case_id.duplicated().any(), arm
    assert set(data.case_id) <= set(cases), arm
    data = data.set_index("case_id")
    for uid, row in data.iterrows():
        src = cases[uid]
        for key in ("state_uid", "operator", "physical_scene_key", "target", "arguments"):
            assert row[key] == src[key], (arm, uid, key)
    data["parsed"] = [parse(op, r) for op, r in zip(data.operator, data.response)]
    data["valid"] = data.parsed.map(lambda v: v is not None and not (isinstance(v, float) and np.isnan(v)))
    data["correct"] = [bool(v) and p == t for v, p, t in zip(data.valid, data.parsed, data.target)]
    return data, {"status": "complete" if len(data) == len(cases) else "incomplete",
                  "present": len(data), "required": len(cases),
                  "model_marker_sha256": next(iter(identities)),
                  "prediction_files": [str(f) for f in files]}


def native(a, boot, mapping):
    manifest = a.native / "aliasing_pair_definitions.csv"
    pairs = pd.read_csv(manifest)
    assert len(pairs) == 626
    assert digest(manifest) == "988a775ddadc9437c8aaae1350680fe324911c57c21e5c369945490716f15556"
    case_file = a.native / "native_aliasing_cases.jsonl"
    expected_sha = digest(case_file)
    assert expected_sha == "b9f9c45425209ceb57216990604769a9f955047ad3a7b8538eaf5396d3bb450a"
    case_rows = [json.loads(s) for s in case_file.read_text().splitlines() if s]
    cases = {r["case_id"]: r for r in case_rows}
    assert len(cases) == len(case_rows) == 1252
    assert set(pairs.left_query_uid) | set(pairs.right_query_uid) == set(cases)
    rel = pd.read_parquet(a.data / "relations_validation.parquet")
    q = pd.read_parquet(a.data / "queries_validation.parquet")
    rf = build_relation_frame(rel, q).set_index("relation_uid")
    audit = pairs.copy()
    audit.insert(0, "pair_id", [hashlib.sha256(f"{r.pair_family}:{r.left_query_uid}:{r.right_query_uid}".encode()).hexdigest()[:24]
                                for r in pairs.itertuples()])
    def scaffold(case):
        return [(m['role'], [(v['type'], v.get('text') if v['type']=='text' else '<image>')
                             for v in m['content']]) for m in case['messages']]
    audit['identical_text_scaffold'] = [scaffold(cases[l])==scaffold(cases[r])
        for l,r in zip(audit.left_query_uid,audit.right_query_uid)]
    assert audit.identical_text_scaffold.all(), 'frozen pair text mismatch: report before interpretation'
    for r in pairs.itertuples():
        left, right = rf.loc[r.left_relation_uid], rf.loc[r.right_relation_uid]
        for k, v in json.loads(r.matched_key_json).items():
            assert left[k] == right[k] == v, (r.Index, k)
        assert cases[r.left_query_uid]["target"] != cases[r.right_query_uid]["target"]
        assert left.physical_scene_key != right.physical_scene_key
    for side in ("left", "right"):
        audit[side + "_visit_id"] = audit[side + "_physical_video"].map(mapping)
        audit[side + "_source_distance_m"] = [rf.loc[u, "distance"] for u in audit[side + "_relation_uid"]]
    audit["analysis_status"] = STATUS
    roots = {arm: a.native / "arms" / arm for arm in ARMS}
    for raw in a.arm:
        name, path = raw.split("=", 1)
        roots[name] = Path(path)
    availability, frames = {}, {}
    for arm, root in roots.items():
        f, meta = load_predictions(root, arm, cases, expected_sha)
        availability[arm] = meta
        for side in ("left", "right"):
            ids = audit[side + "_query_uid"]
            audit[f"{arm}_{side}_present"] = ids.isin([] if f is None else f.index)
            for col in ("response", "parsed", "valid", "correct"):
                audit[f"{arm}_{side}_{col}"] = None if f is None else ids.map(f[col])
            audit[f"{arm}_{side}_future_turn"] = [
                bool(op == "first_seen_turn" and valid and float(pred) > turn)
                if pd.notna(valid) else None
                for op, valid, pred, turn in zip(audit.distinguished_operation,
                    audit[f"{arm}_{side}_valid"], audit[f"{arm}_{side}_parsed"], audit.endpoint_turn)]
        if meta["status"] == "complete":
            frames[arm] = f
            audit[f"{arm}_pair_correct"] = (audit[f"{arm}_left_correct"] & audit[f"{arm}_right_correct"])
        else:
            audit[f"{arm}_pair_correct"] = None
    assert all(availability[x]["status"] == "complete" for x in ARMS)
    arms = list(frames)
    expected = {"official_base": 49, "joint": 88, "worldide": 86}
    for arm, count in expected.items():
        assert audit[f"{arm}_pair_correct"].sum() == count
    groups = ["pooled", *sorted(audit.pair_family.unique())]
    summaries, statistics, failures, examples = [], [], [], []
    draws_by_group = {}
    for level in ("visit", "capture"):
        pw, lw, rw, resampling_pool = boot.pair_weights(audit.left_physical_video, audit.right_physical_video, level)
        for group in groups:
            mask = np.ones(len(audit), bool) if group == "pooled" else (audit.pair_family == group).to_numpy()
            g = audit.loc[mask]
            sources = set(g.left_physical_video) | set(g.right_physical_video)
            ncl = len({mapping[v] if level == "visit" else v for v in sources})
            vals = g[[f"{n}_pair_correct" for n in arms]].to_numpy(float)
            left = g[[f"{n}_left_correct" for n in arms]].to_numpy(float)
            right = g[[f"{n}_right_correct" for n in arms]].to_numpy(float)
            pair_den = pw[:, mask].sum(1)
            single_den = (lw[:, mask] + rw[:, mask]).sum(1)
            assert (pair_den > 0).all() and (single_den > 0).all()
            point = vals.mean(0) * 100
            draws = (pw[:, mask] @ vals) / pair_den[:, None] * 100
            single_point = (left + right).mean(0) * 50
            single_draws = (lw[:, mask] @ left + rw[:, mask] @ right) / single_den[:, None] * 100
            common = {"relation_group": group, "pairs": len(g), "captures": len(sources),
                      "clusters": ncl, "cluster_unit": level, "resamples": a.resamples,
                      "resampling_pool_clusters": resampling_pool,
                      "seed": a.seed, "analysis_status": STATUS, "units": "percentage points"}
            statistics += paired_rows(point, draws, arms, {**common, "metric": "pair_accuracy"})
            statistics += paired_rows(single_point, single_draws, arms, {**common, "metric": "single_history_accuracy"})
            draws_by_group[level, group] = (point, draws)
            if level != "visit":
                continue
            for i, arm in enumerate(arms):
                valid = g[[f"{arm}_left_valid", f"{arm}_right_valid"]].to_numpy(bool)
                summaries.append({**common, "model": arm, "unique_histories": len(set(g.left_state_uid) | set(g.right_state_uid)),
                                  "answers": 2 * len(g), "correct_pairs": int(vals[:, i].sum()),
                                  "single_history_accuracy": single_point[i], "pair_accuracy": point[i],
                                  "pair_ci95_low": ci(draws[:, i])[0], "pair_ci95_high": ci(draws[:, i])[1],
                                  "single_ci95_low": ci(single_draws[:, i])[0], "single_ci95_high": ci(single_draws[:, i])[1],
                                  "valid_answer_percent": 100 * valid.mean(),
                                  "future_turn_answer_percent": 100 * g[[f"{arm}_left_future_turn",f"{arm}_right_future_turn"]].to_numpy(bool).mean()})
                if group == "pooled":
                    continue
                for idx, row in g.iterrows():
                    if row[f"{arm}_pair_correct"]:
                        kind = "both_correct"
                    elif not row[f"{arm}_left_valid"] or not row[f"{arm}_right_valid"]:
                        kind = "invalid_output"
                    elif row[f"{arm}_left_parsed"] == row[f"{arm}_right_parsed"]:
                        kind = "same_prediction_for_different_targets"
                    elif row[f"{arm}_left_correct"] or row[f"{arm}_right_correct"]:
                        kind = "one_correct_distinct_predictions"
                    else:
                        kind = "both_wrong_distinct_predictions"
                    failures.append({"model": arm, "relation_group": group, "pair_id": row.pair_id, "failure_type": kind})
    # Direct interaction contrasts; the same source draws are used for both groups.
    temporal = "same_sector_distance_different_first_seen"
    directional = "same_threshold_answer_different_sector"
    for level in ("visit", "capture"):
        p1, d1 = draws_by_group[level, temporal]
        p2, d2 = draws_by_group[level, directional]
        union = audit[audit.pair_family.isin([temporal, directional])]
        union_sources = set(union.left_physical_video) | set(union.right_physical_video)
        statistics += paired_rows(p1-p2, d1-d2, arms, {
            "relation_group": "first_seen_minus_signed_sector", "metric": "interaction_pair_accuracy",
            "pairs": 520, "captures": len(union_sources),
            "clusters": len({mapping[x] if level == "visit" else x for x in union_sources}),
            "cluster_unit": level, "resamples": a.resamples, "seed": a.seed,
            "analysis_status": STATUS, "units": "percentage points"})
    failure_frame = pd.DataFrame(failures)
    failure_counts = failure_frame.groupby(["model", "relation_group", "failure_type"]).size().rename("pairs").reset_index()
    for _, g in failure_frame.groupby(["model", "relation_group", "failure_type"]):
        pick = g.sort_values("pair_id").iloc[0]
        row = audit.set_index("pair_id").loc[pick.pair_id].to_dict()
        examples.append({**pick.to_dict(), **row, "selection": "lexicographically first pair ID per model/relation/outcome; illustrative"})
    audit.to_csv(a.output / "pairacc_audit.csv", index=False)
    pd.DataFrame(summaries).to_csv(a.output / "pairacc_by_relation.csv", index=False)
    pd.DataFrame(statistics).to_csv(a.output / "pairacc_paired_statistics.csv", index=False)
    failure_counts.to_csv(a.output / "pairacc_failure_types.csv", index=False)
    pd.DataFrame(examples).to_csv(a.output / "pairacc_examples.csv", index=False)
    return availability, audit


def state(a, boot, mapping):
    queries, relations, pivots = {}, {}, {}
    source_geometry = pd.read_parquet(a.data / "relations_validation.parquet").set_index("uid")
    for arm in ARMS:
        q = pd.read_parquet(a.receipts / f"probe_query_predictions_{arm}.parquet").sort_values("uid").reset_index(drop=True)
        r = pd.read_parquet(a.receipts / f"probe_relation_predictions_{arm}.parquet")
        r = r[r.split == "validation"].sort_values("uid").reset_index(drop=True)
        assert len(q) == 14435 and len(r) == 1445
        assert r.reference_frame.eq("camera_at_endpoint").all()
        gt = source_geometry.loc[r.uid]
        assert all(list(x) == ["right_m", "forward_m", "distance_m", "bearing_sin", "bearing_cos"] for x in r.target_names)
        assert np.allclose(np.stack(r.target), np.stack(gt.target), rtol=0, atol=1e-12)
        for column in ("state_uid", "reader_entity_label", "first_seen_turn", "last_seen_turn", "currently_visible"):
            assert r[column].tolist() == gt[column].tolist(), column
        if queries:
            for col in ("uid", "state_uid", "physical_scene_key", "operator", "arguments_json", "target_json"):
                assert q[col].tolist() == queries[ARMS[0]][col].tolist(), col
            for col in ("uid", "state_uid", "physical_scene_key", "reader_entity_label"):
                assert r[col].tolist() == relations[ARMS[0]][col].tolist(), col
        targets = np.stack(r.target.to_numpy())
        ed = np.abs(r.pred_distance_m - np.hypot(r.pred_right_m, r.pred_forward_m))
        eb = np.abs((r.pred_bearing_degrees - np.degrees(np.arctan2(r.pred_right_m, r.pred_forward_m)) + 180) % 360 - 180)
        r["distance_error"] = np.abs(r.pred_distance_m - targets[:, 2])
        r["bearing_error"] = np.abs((r.pred_bearing_degrees-r.signed_bearing_degrees+180) % 360-180)
        r["displacement_error"] = np.hypot(r.pred_right_m-targets[:, 0], r.pred_forward_m-targets[:, 1])
        assert np.allclose(ed, r.distance_consistency_residual_m, atol=1e-6)
        assert np.allclose(eb, r.bearing_consistency_residual_degrees, atol=1e-4)
        assert np.allclose(r.distance_error, r.distance_target_error_m, atol=1e-6)
        r["internally_close_but_distance_wrong"] = (ed <= .25) & (r.distance_error > .25)
        r["angularly_close_but_bearing_wrong"] = (eb <= 15) & (r.bearing_error > 15)
        e = q[q.operator.isin(ENTITY_OPS)].copy()
        e["entity"] = e.arguments_json.map(lambda s: json.loads(s)[0])
        e["entity_key"] = e.state_uid + "::" + e.entity
        assert e.groupby("entity_key").operator.nunique().eq(7).all()
        pivot = e.pivot(index="entity_key", columns="operator", values="correct").sort_index()
        pivot["source"] = e.groupby("entity_key").physical_scene_key.first()
        pivot["state_uid"] = e.groupby("entity_key").state_uid.first()
        queries[arm], relations[arm], pivots[arm] = q, r, pivot
    rows = []

    def report(name, values, sources, unit, scale, details=None):
        values = np.stack(values, axis=1)
        for level in ("visit", "capture"):
            points, draws, ncl = boot.means(values, sources, scale, level)
            common = {"diagnostic": name, "sample_unit": unit, "n": len(values),
                      "captures": len(set(sources)), "clusters": ncl, "cluster_unit": level,
                      "units": "percent / percentage points" if scale == 100 else unit.split(";")[-1],
                      "analysis_status": STATUS, "resamples": a.resamples, "seed": a.seed}
            for i, arm in enumerate(ARMS):
                lo, hi = ci(draws[:, i])
                rows.append({**common, "row_type": "estimate", "model_a": arm, "model_b": "",
                             "estimate_or_difference": points[i], "ci95_low": lo, "ci95_high": hi,
                             **({} if details is None else details[arm])})
            for item in paired_rows(points, draws, list(ARMS), common):
                item["estimate_or_difference"] = item.pop("difference_a_minus_b")
                rows.append({**item, "row_type": "paired_difference"})

    report("all_content_query_accuracy", [queries[m].correct for m in ARMS], queries[ARMS[0]].physical_scene_key, "query", 100)
    ep = {m: queries[m].groupby("state_uid").agg(joint=("correct", "all"), marginal=("correct", "mean"),
                    source=("physical_scene_key", "first"), count=("correct", "size")).sort_index() for m in ARMS}
    assert [int(ep[m].joint.sum()) for m in ARMS] == [1, 0, 2]
    report("full_endpoint_joint", [ep[m].joint for m in ARMS], ep[ARMS[0]].source, "endpoint", 100)
    report("full_entity_joint", [pivots[m][list(ENTITY_OPS)].all(axis=1) for m in ARMS], pivots[ARMS[0]].source, "entity", 100)
    for count in sorted(ep[ARMS[0]]["count"].unique()):
        mask = ep[ARMS[0]]["count"] == count
        report(f"endpoint_joint_query_count_{count}", [ep[m].loc[mask, "joint"] for m in ARMS], ep[ARMS[0]].loc[mask,"source"], "endpoint", 100)
    for combo in COMBOS:
        detail = {m: {"operation_a": combo[0], "operation_b": combo[1],
                      "marginal_a_percent": 100*pivots[m][combo[0]].mean(),
                      "marginal_b_percent": 100*pivots[m][combo[1]].mean()} for m in ARMS}
        report("+".join(combo), [pivots[m][list(combo)].all(axis=1) for m in ARMS], pivots[ARMS[0]].source, "entity", 100, detail)
    source = relations[ARMS[0]].physical_scene_key
    for name, col, unit, scale in (
        ("distance_consistency_residual", "distance_consistency_residual_m", "entity;meters", 1),
        ("bearing_consistency_residual", "bearing_consistency_residual_degrees", "entity;degrees", 1),
        ("source_distance_absolute_error", "distance_error", "entity;meters", 1),
        ("source_bearing_circular_error", "bearing_error", "entity;degrees", 1),
        ("source_displacement_l2_error", "displacement_error", "entity;meters", 1),
        ("internally_close_but_distance_wrong", "internally_close_but_distance_wrong", "entity", 100),
        ("angularly_close_but_bearing_wrong", "angularly_close_but_bearing_wrong", "entity", 100),
    ):
        report(name, [relations[m][col] for m in ARMS], source, unit, scale)
    for op in ENTITY_OPS:
        report("operator_"+op, [pivots[m][op] for m in ARMS], pivots[ARMS[0]].source, "entity", 100)
    events = []
    for left, right in (("worldide", "official_base"), ("worldide", "joint")):
        l, r = relations[left], relations[right]
        reduced = l.distance_consistency_residual_m < r.distance_consistency_residual_m
        better = l.distance_error < r.distance_error
        for i in range(len(l)):
            events.append({"relation_uid": l.uid[i], "source": l.physical_scene_key[i],
                "visit": mapping[l.physical_scene_key[i]], "model_a": left, "model_b": right,
                "residual_reduced": bool(reduced[i]), "source_distance_error_reduced": bool(better[i]),
                "residual_a": l.distance_consistency_residual_m[i], "residual_b": r.distance_consistency_residual_m[i],
                "source_error_a": l.distance_error[i], "source_error_b": r.distance_error[i],
                "predicted_distance_a": l.pred_distance_m[i], "predicted_displacement_norm_a": float(np.hypot(l.pred_right_m[i], l.pred_forward_m[i])),
                "source_distance": float(np.asarray(l.target[i])[2])})
    pd.DataFrame(rows).to_csv(a.output / "joint_state_diagnostics.csv", index=False)
    pd.DataFrame(events).to_csv(a.output / "geometry_change_records.csv", index=False)
    # Examples are selected by stable ID, never used to define an evaluated subset.
    examples = []
    for m, r in relations.items():
        sub = r[r.internally_close_but_distance_wrong].sort_values("uid").head(3)
        for row in sub.itertuples():
            examples.append({"model": m, "relation_uid": row.uid, "state_uid": row.state_uid,
                             "entity_label": row.reader_entity_label, "source": row.physical_scene_key,
                             "predicted_distance": row.pred_distance_m,
                             "predicted_displacement_norm": float(np.hypot(row.pred_right_m,row.pred_forward_m)),
                             "source_distance": float(row.target[2]), "internal_residual": row.distance_consistency_residual_m,
                             "source_error": row.distance_error, "selection": "first stable relation IDs among internally close but source-incorrect records"})
    pd.DataFrame(examples).to_csv(a.output / "geometry_examples.csv", index=False)

    # The same 626 pair IDs can also be scored through the existing auxiliary heads.
    # This compares readout protocols, not identical encodings or equal training budgets.
    pairs = pd.read_csv(a.native / "aliasing_pair_definitions.csv")
    interface_rows = []
    pw, _, _, _ = boot.pair_weights(pairs.left_physical_video, pairs.right_physical_video, "visit")
    for group in ["pooled", *sorted(pairs.pair_family.unique())]:
        mask = np.ones(len(pairs), bool) if group == "pooled" else (pairs.pair_family == group).to_numpy()
        g = pairs.loc[mask]
        vals = []
        marginals = []
        for arm in ARMS:
            q = queries[arm].set_index("uid")
            lc = q.loc[g.left_query_uid, "correct"].to_numpy(bool)
            rc = q.loc[g.right_query_uid, "correct"].to_numpy(bool)
            vals.append(lc & rc)
            marginals.append(50 * (lc.mean() + rc.mean()))
        values = np.stack(vals, axis=1).astype(float)
        points = 100 * values.mean(0)
        draws = 100 * (pw[:, mask] @ values) / pw[:, mask].sum(1)[:, None]
        for i, arm in enumerate(ARMS):
            lo, hi = ci(draws[:, i])
            interface_rows.append({"interface": "separately_fitted_taskblind_probe", "model": arm,
                "relation_group": group, "pairs": len(g), "single_history_accuracy": marginals[i],
                "pair_accuracy": points[i], "ci95_low": lo, "ci95_high": hi,
                "cluster_unit": "visit", "analysis_status": STATUS})
        for row in paired_rows(points, draws, list(ARMS), {"interface": "separately_fitted_taskblind_probe",
                "relation_group": group, "pairs": len(g), "cluster_unit": "visit", "analysis_status": STATUS}):
            interface_rows.append(row)
    pd.DataFrame(interface_rows).to_csv(a.output / "pairacc_auxiliary_readout.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, default=Path("experiments/state_identification_audit_20261011/native_aliasing"))
    p.add_argument("--data", type=Path, default=Path("experiments/state_identification_audit_20261011/data"))
    p.add_argument("--receipts", type=Path, default=Path("research/receipts/state_identification_20261011"))
    p.add_argument("--visits", type=Path, default=Path("research/worldide_joint_visit_scope_manifest_20261002.json"))
    p.add_argument("--output", type=Path, default=Path("research/receipts/worldide_final_evidence_20261012"))
    p.add_argument("--arm", action="append", default=[])
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261012)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    visits = json.loads(a.visits.read_text())["visit_by_capture"]
    mapping = {"arkit:"+str(k): str(v) for k,v in visits.items()}
    boot = Bootstrap([], mapping, a.seed, a.resamples)
    availability, audit = native(a, boot, mapping)
    state(a, boot, mapping)
    result = {"status": "complete_for_available_arms", "scientific_question_id": "SQ4",
        "analysis_status": STATUS, "main_benchmark_results_changed": False, "new_main_model_training": False,
        "pairs": len(audit), "availability": availability, "primary_cluster": "official ARKit visit_id",
        "captures": len(set(audit.left_physical_video)|set(audit.right_physical_video)),
        "visits": len(set(audit.left_visit_id)|set(audit.right_visit_id)),
        "same_visit_pairs_retained": int(audit.left_visit_id.eq(audit.right_visit_id).sum()),
        "pair_manifest_sha256": digest(a.native/'aliasing_pair_definitions.csv'), "visit_map_sha256": digest(a.visits),
        "script_sha256": digest(__file__), "resamples": a.resamples, "seed": a.seed}
    (a.output / "analysis_receipt.json").write_text(json.dumps(clean(result), indent=2)+"\n")
    print(json.dumps({"pairs": len(audit), "models": list(availability), "visits": result["visits"]}))


if __name__ == "__main__":
    main()
