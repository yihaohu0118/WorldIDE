"""Matched-data SQ2 control protecting numeric and trajectory loss mass."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); assert not a.output.exists()
    audit=json.loads((a.parent/'EFFECTIVE_AUDIT.json').read_text())
    media=json.loads((a.parent/'MEDIA_DECODE_READY.json').read_text())
    assert audit['status']=='PASS' and not audit['failures']
    assert media['status']=='MEDIA_DECODE_READY' and media['bad_count']==0
    f=a.parent/'train.parquet'; parent_sha=hashlib.sha256(f.read_bytes()).hexdigest()
    assert parent_sha==audit['files']['train.parquet']['sha256']
    d=pd.read_parquet(f); assert len(d)==45472 and d.uid.nunique()==45472
    masks={
        'categorical':d.workfirst_family.isin(['P','L']),
        'numerical':d.workfirst_family.eq('N'),
        'trajectory':d.workfirst_family.eq('OST'),
        'source_motion':d.worldide_family.eq('sis_native'),
    }
    counts={k:int(m.sum()) for k,m in masks.items()}
    assert counts=={'categorical':30635,'numerical':2545,'trajectory':6381,'source_motion':5911}
    assert all(sum(int(m.iloc[i]) for m in masks.values())==1 for i in range(len(d)))
    mass={'categorical':1/12,'numerical':1/3,'trajectory':1/3,'source_motion':1/4}
    observed={}
    for k,m in masks.items():
        scale=mass[k]*len(d)/float(d.loc[m,'sample_loss_weight'].sum())
        d.loc[m,'sample_loss_weight']=d.loc[m,'sample_loss_weight']*scale
        observed[k]=float(d.loc[m,'sample_loss_weight'].sum())/len(d)
        assert abs(observed[k]-mass[k])<1e-10
    a.output.mkdir(parents=True)
    target=a.output/'train.parquet'
    d.to_parquet(target,index=False,compression='zstd',use_dictionary=False,write_statistics=False)
    sha=hashlib.sha256(target.read_bytes()).hexdigest()
    report={
        'format':'arr_spatial.protected_native_mass.v1','status':'DATA_READY','rows':len(d),
        'arm':'protected_numeric_trajectory_mass',
        'scientific_question_id':'SQ2','train_sha256':sha,'parent_train_sha256':parent_sha,
        'counts':counts,'loss_mass_fraction':observed,
        'falsifiable_prediction':'Restoring numeric and trajectory loss mass improves native retention while preserving categorical spatial transfer.',
        'controlled_intervention':'Change only four family loss masses. Preserve every message, image, supervised-turn mask, row, within-family relative weight, official-base initialization, seed, one epoch and optimizer budget.',
        'promote_observation':'One exact checkpoint completes OST >=63, UCS >=54 and official circular VGenST task macro >=80.',
        'reject_observation':'Any endpoint fails its gate or restoration causes compensating categorical collapse.',
        'benchmark_labels_or_scores_used':False,'epochs':1,'global_batch':32,
        'nominal_optimizer_updates':1421,
    }
    (a.output/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    audit.update(format='arr_spatial.reused_effective_supervision_audit.v1',
        scientific_question_id='SQ2',source_audit=str(a.parent/'EFFECTIVE_AUDIT.json'),
        files={'train.parquet':{'sha256':sha,'rows':len(d)}},
        reuse_contract='Only scalar loss weights changed; message/media/mask and effective-token audits are unchanged.')
    (a.output/'EFFECTIVE_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    media.update(source_audit=str(a.parent/'MEDIA_DECODE_READY.json'))
    (a.output/'MEDIA_DECODE_READY.json').write_text(json.dumps(media,indent=2)+'\n')
    (a.output/'DATA_READY').write_text('Matched-data protected native mass control.\n')
    print(json.dumps({'rows':len(d),'mass':observed,'train_sha256':sha}))


if __name__=='__main__':main()
