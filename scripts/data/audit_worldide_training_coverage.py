#!/usr/bin/env python3
"""Audit supervised causal prefixes and whether an ordinary-QA conversion is nontrivial."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_SHA = 'd675587d574cfda6d1f7dc34c695b761f3e90d276b89de0b1b01e3b513cfe511'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def cert(row, key):
    value = row.get(key)
    return json.loads(value) if isinstance(value, str) and value else {}


def media_reference(value):
    # Remove only deployment roots. Preserve dataset, capture, frame and view paths.
    value = str(value).split('/mirror/', 1)[-1]
    value = re.sub(r'^/?(?:home|dev/shm)/[^/]+/', '', value)
    return value


def request_text(value):
    if 'The question for this turn is:' in value:
        value = value.split('The question for this turn is:', 1)[1]
    elif 'Question:' in value:
        value = value.split('Question:', 1)[1]
    for delimiter in ('\n\nOptions:', '\nOptions:', '\nA.', '\n\nInstructions:',
                      'To answer this question,', 'Please select the correct answer.'):
        value = value.split(delimiter, 1)[0]
    return re.sub(r'\s+', ' ', value).strip()


def family(row):
    if row.get('worldide_family') == 'sis_native':
        return 'observer_motion_pool'
    return {'P': 'categorical', 'L': 'categorical', 'N': 'metric',
            'OST': 'trajectory_pool'}[row['workfirst_family']]


def aggregate(frame, key):
    grouped = frame.groupby(key, sort=True)
    out = grouped.agg(supervised_targets=('uid', 'size'), records=('uid', 'nunique'),
                      distinct_requests=('request_sha256', 'nunique'),
                      families=('family', 'nunique'),
                      prior_dialogue_contexts=('prior_dialogue_sha256', 'nunique'))
    out['family_names'] = grouped.family.agg(lambda v: '|'.join(sorted(set(v))))
    out['annotated_operation_kinds'] = grouped.annotated_operation.agg(
        lambda v: len({x for x in v if x}))
    return out.reset_index()


def summary(frame):
    return {'endpoints': len(frame), 'multi_request_endpoints': int((frame.distinct_requests > 1).sum()),
            'multi_request_percent': 100 * float((frame.distinct_requests > 1).mean()),
            'multi_family_endpoints': int((frame.families > 1).sum()),
            'multi_family_percent': 100 * float((frame.families > 1).mean()),
            'request_count_distribution': {str(k): int(v) for k, v in frame.distinct_requests.value_counts().sort_index().items()},
            'family_count_distribution': {str(k): int(v) for k, v in frame.families.value_counts().sort_index().items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--probe-relations', type=Path)
    a = p.parse_args()
    sha = hashlib.sha256(a.train.read_bytes()).hexdigest()
    assert sha == EXPECTED_SHA, sha
    data = pd.read_parquet(a.train)
    assert len(data) == 45472 and data.uid.nunique() == 45472
    records, row_formats, components, missing_questions = [], Counter(), {}, []
    for row in data.to_dict('records'):
        fam = family(row)
        groups, pending_images, pending_text, prior_dialogue = [], [], [], []
        ordinals = [int(x) for x in row['supervised_assistant_ordinals']]
        assistant_count = sum(m['role'] == 'assistant' for m in row['messages'])
        assert len(set(ordinals)) == len(ordinals) and all(0 <= x < assistant_count for x in ordinals), row['uid']
        assert math.isfinite(float(row['sample_loss_weight'])) and row['sample_loss_weight'] > 0
        ordinal = 0
        observed_types = set()
        for message in row['messages']:
            role = message['role']
            texts = [str(v['text']) for v in message['content'] if v.get('type') == 'text' and v.get('text')]
            if role == 'user':
                pending_text.extend(texts)
                pending_images.extend(media_reference(v['image']) for v in message['content']
                                      if v.get('image') and v.get('image_role') != 'option')
                continue
            if role != 'assistant':
                continue
            if pending_images:
                groups.append(pending_images)
            raw = '\n'.join(pending_text)
            req = request_text(raw)
            target = '\n'.join(texts)
            if ordinal in ordinals:
                assert req and target and groups, row['uid']
                if '?' in raw:
                    kind = 'natural_language_question'
                elif re.search(r'\b(describe|analyze)\b', raw, re.I):
                    kind = 'natural_language_instruction'
                else:
                    kind = 'unclassified'; missing_questions.append(row['uid'])
                observed_types.add(kind)
                annotated_op = (cert(row, 'streaming_state_certificate').get('proof_operation')
                                or cert(row, 'camera_geometry_numeric_certificate').get('source_capability')
                                or cert(row, 'pose_numeric_certificate').get('quantity') or '')
                # n(h) is measured at each actually supervised answer, including cumulative images.
                records.append({'uid': row['uid'], 'assistant_ordinal': ordinal,
                    'component': row['component'], 'family': fam,
                    'endpoint_sha256': digest(groups),
                    'ordered_frames_sha256': digest([v for g in groups for v in g]),
                    'request_sha256': digest(req), 'annotated_operation': annotated_op,
                    'request_text': req, 'target': target,
                    'prior_dialogue_sha256': digest(prior_dialogue),
                    'visual_turns': len(groups), 'observation_images': sum(map(len, groups)),
                    'request_form': kind})
            prior_dialogue.append([raw, target])
            pending_images, pending_text = [], []
            ordinal += 1
        row_formats['+'.join(sorted(observed_types))] += 1
    events = pd.DataFrame(records)
    endpoints = aggregate(events, 'endpoint_sha256')
    flat = aggregate(events, 'ordered_frames_sha256')
    per_family = []
    for fam, group in events.groupby('family'):
        stats = summary(aggregate(group, 'endpoint_sha256'))
        per_family.append({'family': fam, 'rows': group.uid.nunique(), 'supervised_targets': len(group), **stats})
    for component, group in events.groupby('component'):
        components[component] = {'rows': int(group.uid.nunique()), 'supervised_targets': len(group),
                                **summary(aggregate(group, 'endpoint_sha256'))}
    report = {'format': 'worldide.training_coverage_audit.v1', 'status': 'complete',
        'train_sha256': sha, 'rows': len(data), 'supervised_answer_events': len(events),
        'definition': 'Ordered observation-media references accumulated through each supervised assistant endpoint, preserving chunk boundaries and excluding option images; request text removes known boilerplate/options.',
        'coverage': summary(endpoints), 'flattened_frame_sensitivity': summary(flat),
        'per_family': per_family, 'components': components,
        'endpoint_unit_boundary': 'Exact manifest-reference identity, not byte/pixel-equivalence or all latent histories from the same scene. Different sampling packets are separate histories. No image-content deduplication is claimed.',
        'operation_count_boundary': 'distinct_requests counts normalized grounded requests, not a validated semantic operator ontology. Surface paraphrases may remain. Annotated operation kinds are reported only when source certificates declare them.',
        'row_request_formats': dict(row_formats), 'unclassified_requests': missing_questions,
        'ordinary_qa_control': {
            'input_is_already_natural_language': not missing_questions,
            'structured_operation_serialization_found': 0 if not missing_questions else None,
            'identity_conversion_changes': {'messages': 0, 'targets': 0, 'visual_inputs': 0, 'supervised_token_masks': 0, 'token_budget': 0},
            'decision': 'do_not_launch_identity_control',
            'reason': 'Converting the current requests to ordinary natural-language spatial QA is an identity transformation. A paraphrase comparison tests wording; changed masks or grouping test a different intervention.',
            'budget_reserved': 'one new SFT; no CUDA training launched by this audit'},
        'source_benchmark_relationship': [
            {'family': 'categorical', 'rows': 30635, 'source': 'synthetic source-grounded spatial QA'},
            {'family': 'metric', 'rows': 2545, 'source': '1600 corrected ScanNet camera geometry and 945 ARKit camera rotation'},
            {'family': 'trajectory_pool', 'rows': 6381, 'source': 'official OST training scenes; multi-turn mixed spatial QA, not solely moving-object trajectories'},
            {'family': 'observer_motion_pool', 'rows': 5911, 'source': 'SIS-Motion training split; 3911 mixed MCQ plus 2000 motion-intention records, not solely ego-motion targets'}],
        'inference': 'Complementarity must be described at the resolution established by the coverage audit; request format alone is not a novel optimization mechanism.'}
    if a.probe_relations:
        probe = pd.read_parquet(a.probe_relations)
        held = set(probe.source_video_id.astype(str))
        exposures = []
        for row in data.to_dict('records'):
            for field,key in (('ost_official_train_certificate','scan_id'),
                              ('pose_numeric_certificate','source_video_id')):
                source = cert(row,field).get(key)
                if source is not None and str(source).removeprefix('Training_') in held:
                    exposures.append({'probe_video_id':str(source).removeprefix('Training_'),
                                      'training_uid':row['uid'], 'component':row['component'],
                                      'certificate_field':field})
        exposed = pd.DataFrame(exposures)
        report['main_encoder_training_exposure'] = {
            'probe_validation_captures':len(held),
            'overlapping_main_training_captures':int(exposed.probe_video_id.nunique()),
            'by_component':{c:{'training_rows':len(g),'overlapping_captures':g.probe_video_id.nunique()}
                            for c,g in exposed.groupby('component')},
            'identity_rule':'OST scan_id with Training_ removed and ARKit source_video_id match official ARKit capture IDs',
            'boundary':'Probe-fitting train/validation videos are disjoint; validation sources are not held out from main encoder SFT. Capture IDs do not identify distinct visits/rooms.',
            'probe_relations_sha256':hashlib.sha256(a.probe_relations.read_bytes()).hexdigest()}
    a.output.mkdir(parents=True, exist_ok=True)
    if a.probe_relations:
        exposed.to_csv(a.output/'probe_main_training_source_overlap.csv',index=False)
    events.to_parquet(a.output/'supervised_endpoint_records.parquet', index=False)
    endpoints.to_csv(a.output/'endpoint_coverage.csv', index=False)
    pd.DataFrame(per_family).drop(columns=['request_count_distribution', 'family_count_distribution']).to_csv(a.output/'coverage_by_family.csv', index=False)
    (a.output/'training_coverage_audit.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    (a.output/'ordinary_qa_control_feasibility.json').write_text(json.dumps(report['ordinary_qa_control'], indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('rows', 'supervised_answer_events', 'coverage', 'row_request_formats', 'per_family', 'ordinary_qa_control')}, indent=2))


if __name__ == '__main__':
    main()
