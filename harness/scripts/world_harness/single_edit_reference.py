"""One agent edit plan, followed by execution, not another visual approval."""
from pathlib import Path
import re
import numpy as np
from .core import read,write,sha,fingerprint

POLICY='single_agent_reference_edit_v1'
RUNTIME_INSTRUCTIONS='''\nThe coarse reference has already undergone its construction-stage agent edit.
Do not open a second geometry approval/rejection loop. Your job here is to write
the task- and view-consistent prompt and select relevant memory. Record coarse
geometry limitations without changing the camera path or claiming missing objects
are modeled. Preserve current plausible actor activity and follow reference camera
motion. Remove unsupported memory claims yourself instead of rejecting geometry.
The program checks input integrity separately. Prompt/memory integrity still matters.
'''
INSTRUCTIONS='''This is the ONE reference editing review. Inspect the original photo,
the local VLM draft, candidate masks and commanded tasks. Return the final object
selection and concrete geometry edits in the schema, not a request for another
review. Keep a few major stationary objects that convey positions and depth order.
Preserve usable objects. Exclude moving background actors and plain floor fill.
Coarse surfaces, incomplete unseen sides and missing tiny details are acceptable.
Do not require detailed reconstruction, readable text or photorealism. Preserve
the existing grid, shading, intrinsics, original depth and all commanded cameras.
For an absent essential mask, specify a short SAM query and its original-image
anchor box. The executor will match new masks to that box. Cite already available
selected candidates as fallbacks in that anchor's coverage row when appropriate;
if no fallback exists, explicitly record the uncovered limitation. Do not select
a wrong object just to fill a quota. Keep at least one useful available object.
Geometry choices are executable: depth_surface, observed_surface, or fitted_plane
for an individually planar rigid surface only. ready=false means execute your
missing-mask queries before rendering, NOT stop or ask for another approval.
After executing this plan only programmatic checks run. Be complete in this call.
'''


def vlm_anchors(report):
    anchors=[]
    for i,row in enumerate(report['result']['objects']):
        if row['importance']!='major' or row['motion'] not in ('structural','stationary_now'):continue
        from .static_structure import plain_ground
        if plain_ground(row['label']) or re.fullmatch(r'people|person|human',row['query'],re.I):continue
        anchors.append(dict(id=f'vlm_{i}',label=row['label'],query=row['query'],
            bbox_normalized=[v/1000 for v in row['bbox_1000']],importance='essential',
            distinguishing_feature=row['evidence'],static_basis=row['motion']))
    return anchors


def match_candidates(anchors,candidates,masks):
    """Bind explicit image locations to existing masks; no invented geometry."""
    from .major_reference import words
    matches={}
    for anchor in anchors:
        terms=words(anchor['query']+' '+anchor['label']); ranked=[]
        for row,mask in zip(candidates,masks):
            if not terms & words(row['label']):continue
            h,w=mask.shape; x0,y0,x1,y1=anchor['bbox_normalized']
            a,b,c,d=int(x0*w),int(y0*h),int(np.ceil(x1*w)),int(np.ceil(y1*h))
            overlap=int(mask[b:d,a:c].sum()); area=int(mask.sum())
            iou=overlap/max(1,area+(c-a)*(d-b)-overlap)
            if overlap and iou>=.08:ranked.append((iou+.03*row['candidate']['score'],row['id']))
        matches[anchor['id']]=[max(ranked)[1]] if ranked else []
    return matches


def draft_decision(anchors,candidates,masks):
    from copy import deepcopy
    anchors=deepcopy(anchors)
    matches=match_candidates(anchors,candidates,masks); decisions={};coverage=[];missing=[]
    for a in anchors:
        ids=matches[a['id']]
        for key in ids:
            decisions[key]=dict(candidate_id=key,include=True,reason='Local VLM object and matching observed mask',
                geometry_mode='depth_surface',geometry_reason='Original VGGT depth; draft only',
                motion_state='stationary_now' if a['static_basis']=='stationary_now' else 'structural')
        coverage.append(dict(anchor_id=a['id'],status='represented' if ids else 'needs_repair',candidate_ids=ids,
            reason='Local VLM box matched to cached SAM mask' if ids else 'No matching cached mask'))
        if not ids:
            missing.append(a['query']);a['importance']='supporting'
    return dict(ready=bool(decisions),decisions=list(decisions.values()),anchors=anchors,
        missing_static_queries=list(dict.fromkeys(missing)),limitations=['Provisional local VLM draft; agent has not edited it'],
        moving_candidate_ids=[],anchor_coverage=coverage)


def execute_missing(plan,candidates,masks):
    """Resolve the agent's requested masks without another semantic review."""
    from copy import deepcopy
    result=deepcopy(plan); by_id={r['id']:r for r in candidates}
    chosen={d['candidate_id']:d for d in result['decisions']}
    anchors={a['id']:a for a in result['anchors']}
    matches=match_candidates(result['anchors'],candidates,masks)
    changes=[]
    for row in result['anchor_coverage']:
        if row['status']=='represented':continue
        a=anchors[row['anchor_id']]; ids=matches[a['id']]
        if ids:
            for key in ids:
                if key not in chosen:
                    chosen[key]=dict(candidate_id=key,include=True,reason='Executed agent SAM query at specified image box',
                        geometry_mode='depth_surface',geometry_reason='Original VGGT depth for agent requested object',
                        motion_state='stationary_now' if any(s in a['static_basis'].lower() for s in ('park','furniture','stationary_now')) else 'structural')
            row.update(status='represented',candidate_ids=ids,reason='Agent query executed and mask matched to specified box')
            changes.append(dict(anchor=a['id'],selected=ids))
        elif row['candidate_ids']:
            row.update(status='represented',reason='Agent nominated existing fallback retained; additional SAM mask unavailable')
            result['limitations'].append('Additional mask unavailable; retained agent fallback for '+a['label'])
        else:
            a['importance']='supporting'
            result['limitations'].append('Uncovered object after executing query: '+a['label']+'; not represented, no geometry invented')
    if not chosen or not set(chosen)<=set(by_id):raise ValueError('Executable plan lacks valid selected observed masks')
    result.update(ready=True,decisions=list(chosen.values()),missing_static_queries=[])
    return result,dict(policy=POLICY,changes=changes,limitations=result['limitations'],second_visual_review=False)


def bind_runtime(config,segment):
    """Technical binding only; does not fabricate a second visual approval."""
    from .core import freeze_copy
    segment=Path(segment);ready_path=Path(config['prepared_case_approval']);ready=read(ready_path)
    if sha(ready_path)!=config['prepared_case_approval_sha256'] or ready['status']!='ready':
        raise ValueError('Prepared reference readiness binding changed')
    if sha(config['base_world_local'])!=ready['world_sha256']:
        raise ValueError('Prepared world changed')
    render=read(segment/'reference/render_receipt.json')
    if render['reference_sha256']!=sha(segment/'input/reference.mp4'):
        raise ValueError('Rendered reference checksum mismatch')
    from .scene import validate_bundle
    validate_bundle(read(segment/'reference/planned_world.json'))
    freeze_copy(ready_path,segment/'prepared_reference_ready.json')
    record=dict(policy=POLICY,check='technical_input_binding',second_visual_review=False,
        reference_sha256=sha(segment/'input/reference.mp4'),
        prepared_ready_sha256=sha(segment/'prepared_reference_ready.json'),
        base_world_sha256=ready['world_sha256'],planned_world_sha256=sha(segment/'reference/planned_world.json'),
        plan_sha256=sha(segment/'plan.json'),render_receipt_sha256=sha(segment/'reference/render_receipt.json'),
        preparation_policy=ready['policy'])
    write(segment/'reference_execution.json',record)
    return record


def verify_runtime(segment,payload):
    segment=Path(segment)
    if payload['reference_execution_policy']!=POLICY:raise ValueError('Unknown reference execution policy')
    record=read(segment/'reference_execution.json')
    if sha(segment/'reference_execution.json')!=payload['reference_execution_sha256']:
        raise ValueError('Reference execution receipt changed')
    if record['policy']!=POLICY or record['reference_sha256']!=payload['input_sha256']['reference.mp4']:
        raise ValueError('Reference execution binding mismatch')
    ready=read(segment/'prepared_reference_ready.json')
    if sha(segment/'prepared_reference_ready.json')!=record['prepared_ready_sha256'] or ready['status']!='ready':
        raise ValueError('Prepared readiness record changed')
    for name,key in [('plan.json','plan_sha256'),('reference/planned_world.json','planned_world_sha256'),
                     ('reference/render_receipt.json','render_receipt_sha256')]:
        if sha(segment/name)!=record[key]:raise ValueError('Executed reference input changed: '+name)
    if record['base_world_sha256']!=ready['world_sha256']:raise ValueError('Wrong prepared world')
    return record
