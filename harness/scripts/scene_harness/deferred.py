"""Retain the same world when a bounded geometry update cannot be supported."""
from pathlib import Path
from world_harness.core import read,write,sha,fingerprint
from .store import SceneStore


def retain(root,number,reason):
    root=Path(root);folder=root/'rounds'/f't{number:03d}';store=SceneStore(root/'scene')
    parent,record=store.current()
    if record['round']!=number-1:raise ValueError('Deferred update has an unexpected world head')
    video=read(root/'config.json')['videos'][number-1]
    if sha(video['path'])!=video['sha256']:raise ValueError('Deferred video changed')
    receipt=folder/'deferred_update.json';write(receipt,dict(reason=reason,world_unchanged=True,
        geometry_update_accepted=False,video_resampled=False,
        continuation_policy="retain_world_retry_update_next_segment_v1",
        next_segment_update_required=True))
    plan=dict(operations=[],reason='Keep the persistent world; geometry update deferred: '+str(reason))
    validation=dict(accepted=True,parent_revision=parent,candidate_sha256=fingerprint(record['world']),
        plan_sha256=fingerprint(plan),world_unchanged=True,
        major_region_coverage=record.get('validation',{}).get('major_region_coverage',{}))
    review=root/f't{number:03d}/memory_commit.json'
    evidence=[dict(path=str(p),sha256=sha(p)) for p in (Path(video['path']),receipt,review)]
    revision=store.publish(parent,record['world'],number,evidence,plan,validation)
    write(folder/'complete.json',dict(revision=revision,parent=parent,round=number,action='keep',operations=0,
        video_sha256=video['sha256'],world_update_skipped=True,skip_reason='unsupported_geometry_update',
        world_sha256=fingerprint(record['world']),new_video_calls=0,geometry_update_deferred=True,
        causal_closed_loop_generation=video.get('generation',{}).get('provider')=='scene_harness.live',general_method_validated=False))
    return revision
