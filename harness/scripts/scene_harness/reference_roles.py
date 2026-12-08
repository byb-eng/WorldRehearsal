"""Reuse task-relative reference roles before geometry, never a post-build judge."""
from pathlib import Path
from copy import deepcopy
from world_harness.core import read,write,sha
from world_harness.integrated import obj,STRING,REFERENCE_POLICY,REFERENCE_SELECTION_INSTRUCTIONS
from .visual_tools import call
from .mask_first import sheet,verify_catalog

POLICY='task_relative_mask_roles_v1'
INSTRUCTIONS=REFERENCE_SELECTION_INSTRUCTIONS+'''
Apply these existing roles to the supplied actual SAM mask IDs. The full RGB and
mask overlays are evidence. Select persistent main spatial references. A road vehicle
paused in one frame is not evidence of being a fixed landmark: incidental traffic,
including temporarily stopped traffic and its parts, is background_dynamic. Retain
an explicitly task-relevant vehicle/actor when its spatial interaction is required.
Do not force a visibly parked car to drive. Give plausible local_activity from current
RGB, without inventing speed or paths. The role applies equally to an actor's parts.
Return exactly one decision per supplied candidate_id. role uncertain keeps geometry.
This is selection before building, not approval of a constructed scene.
'''


def select(catalog,folder,config,task_instruction):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    rows=catalog['selected'];decisions={};receipts=[]
    for view in sorted({r['view'] for r in rows}):
        current=[r for r in rows if r['view']==view]
        for start in range(0,len(current),6):
            batch=current[start:start+6];page=folder/f'view_{view:02d}_page_{start//6:03d}';page.mkdir(exist_ok=True)
            image=Path(batch[0]['source_image']);sheet(image,batch,page/'masks.jpg')
            item=obj(dict(candidate_id=dict(type='string',enum=[r['candidate_id'] for r in batch]),
                reference_role=dict(type='string',enum=['layout','landmark','task_actor','background_dynamic','uncertain']),
                local_activity=STRING,reference_reason=STRING))
            schema=obj(dict(objects=dict(type='array',items=item,minItems=len(batch),maxItems=len(batch))))
            response=call(page,[('current RGB',image),('actual masks',page/'masks.jpg')],
                dict(task_instruction=task_instruction,candidates=[{k:r[k] for k in ('candidate_id','label','bbox')} for r in batch]),
                schema,INSTRUCTIONS,config)
            answers=response['result']['objects'];lookup={v['candidate_id']:v for v in answers}
            if len(lookup)!=len(batch) or set(lookup)!={r['candidate_id'] for r in batch}:raise ValueError('Role decisions missing or repeated IDs')
            for key,value in lookup.items():
                omitted=value['reference_role']=='background_dynamic'
                decisions[key]=dict(value,reference_geometry='omit_secondary_dynamic' if omitted else 'include',
                    identity_memory=not omitted,state_tracking=not omitted,policy=REFERENCE_POLICY)
            receipts.append(dict(path=str((page/'response.json').resolve()),sha256=sha(page/'response.json')))
    result=deepcopy(catalog)
    result['selected']=[dict(r,**{k:v for k,v in decisions[r['candidate_id']].items() if k!='candidate_id'}) for r in rows if decisions[r['candidate_id']]['reference_geometry']=='include']
    result['secondary_dynamic']=[dict(r,**{k:v for k,v in decisions[r['candidate_id']].items() if k!='candidate_id'}) for r in rows if decisions[r['candidate_id']]['reference_geometry']=='omit_secondary_dynamic']
    result['reference_role_policy']=POLICY;result['role_receipts']=receipts
    write(folder/'catalog.json',result)
    return result


def dynamics(catalog):
    return [dict(object_id=r['candidate_id'],label=r['label'],reference_role=r['reference_role'],
        reference_geometry=r['reference_geometry'],local_activity=r['local_activity'],
        identity_memory=False,state_tracking=False,source_image_sha256=r['source_image_sha256'])
        for r in catalog.get('secondary_dynamic',[])]
