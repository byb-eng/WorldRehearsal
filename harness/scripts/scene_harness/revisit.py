"""Reuse the persistent world on a fully revisited fixed-reference camera path."""
from pathlib import Path
import numpy as np
from world_harness.core import read,write,sha,fingerprint
from world_harness.append_only_space import rigid


def covered_path(cameras,history,angle_degrees=.5,position_tolerance=1e-5):
    current=np.asarray([rigid(c) for c in cameras])
    old=np.asarray([rigid(c) for path in history for c in path])
    if not len(current) or not len(old):return dict(skip_update=False,reason='no_visited_path')
    # Compare complete poses, not a left/right label or only the segment endpoint.
    traces=np.einsum('aij,bij->ab',current[:,:3,:3],old[:,:3,:3])
    angles=np.degrees(np.arccos(np.clip((traces-1)/2,-1,1)))
    distances=np.linalg.norm(current[:,None,:3,3]-old[None,:,:3,3],axis=-1)
    matches=(angles<=angle_degrees)&(distances<=position_tolerance)
    covered=matches.any(axis=1)
    return dict(skip_update=bool(covered.all()),reason='visited_reference_path' if covered.all() else 'new_reference_views',
        covered_frames=int(covered.sum()),frames=len(current),angle_tolerance_degrees=angle_degrees,
        position_tolerance=position_tolerance,matching_history_indices=np.where(covered,matches.argmax(axis=1),-1).tolist())


def assess(root,number):
    root=Path(root)
    if number<2:return dict(skip_update=False,reason='initial_observation')
    current=root/f't{number:03d}/plan.json'
    if not current.exists():return dict(skip_update=False,reason='no_fixed_reference_plan')
    plan=read(current);paths=[];sources=[]
    first=root/'t001/historical_camera.npz'
    first_receipt=root/'rounds/t001/complete.json'
    if first_receipt.exists() and not read(first_receipt).get('world_update_skipped'):
        with np.load(first) as data:paths.append(data['c2w'])
        sources.extend(dict(path=str(q.resolve()),sha256=sha(q)) for q in (first,first_receipt))
    for n in range(2,number):
        receipt=root/'rounds'/f't{n:03d}'/'complete.json'
        if not receipt.exists() or read(receipt).get('world_update_skipped'):continue
        sources.append(dict(path=str(receipt.resolve()),sha256=sha(receipt)))
        p=root/f't{n:03d}/plan.json';old=read(p)
        if old['reference_intrinsic']!=plan['reference_intrinsic']:raise ValueError('Revisit lens differs')
        paths.append(old['cameras']);sources.append(dict(path=str(p.resolve()),sha256=sha(p)))
    return dict(covered_path(plan['cameras'],paths),current_plan_sha256=sha(current),
        sources=[dict(path=str(current.resolve()),sha256=sha(current))]+sources,
        geometry_inference_used=False,scope='Planned camera revisit; not proof of generated-camera adherence.')


def retain(root,number,config,store,parent,record,decision):
    root=Path(root);folder=root/'rounds'/f't{number:03d}'
    video=config['videos'][number-1]
    if sha(video['path'])!=video['sha256']:raise ValueError('Return video changed')
    path=folder/'revisit.json';write(path,decision)
    plan=dict(operations=[],reason='Reuse the persistent world on the visited reference path')
    check=dict(accepted=True,parent_revision=parent,candidate_sha256=fingerprint(record['world']),
        plan_sha256=fingerprint(plan),world_unchanged=True,perception_skipped=True,
        major_region_coverage=record.get('validation',{}).get('major_region_coverage',{}))
    evidence=decision['sources']+[dict(path=str(path.resolve()),sha256=sha(path)),dict(path=video['path'],sha256=video['sha256'])]
    revision=store.publish(parent,record['world'],number,evidence,plan,check)
    receipt=dict(revision=revision,parent=parent,round=number,action='keep',operations=0,
        video_sha256=video['sha256'],world_update_skipped=True,skip_reason='visited_reference_path',
        world_sha256=fingerprint(record['world']),new_video_calls=0,new_vggt_calls=0,new_sam_calls=0,new_agent_calls=0,
        causal_closed_loop_generation=video.get('generation',{}).get('provider')=='scene_harness.live',general_method_validated=False)
    from .conditioning import enabled
    if enabled(root):
        receipt.pop('new_agent_calls')
        receipt.update(new_geometry_agent_calls=0,output_review_sha256=sha(root/f't{number:03d}/memory_commit.json'),
            conditioning_pipeline='memory/prompt/output agents run independently of the geometry skip')
    write(folder/'complete.json',receipt)
    return revision
