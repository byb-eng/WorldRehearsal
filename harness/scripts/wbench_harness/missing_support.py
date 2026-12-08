"""One bounded, evidence-bound SAM repair of missing initial foreground support."""
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import cv2
from PIL import Image

def repair(case,world,image,depth_path,control,output,feedback):
    from world_harness.core import read,write,sha
    from run_harness_memory_ablation import agent
    from world_harness.integrated import obj,STRING,STRINGS
    from append_only_v2.segment_observation import segment
    from scene_harness.mask_first import candidate_rows,sheet
    from world_harness.scene import mesh
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    query_schema=obj(dict(queries=dict(type='array',items=STRING,maxItems=4),reason=STRING))
    def query_check(v,r):
        if not v['queries']:raise ValueError('No visible missing part identified')
        return v
    q=agent(output/'query_agent',dict(character=case.get('character_prompt'),perspective=case.get('perspective_prompt'),failure=feedback),
        [('current',Path(image))],query_schema,'Identify only visible foreground body/equipment parts missing from the supplied world inventory. Give short SAM noun queries. No background requests, invented parts or official masks.',query_check)['result']
    sam=output/'sam'
    segment(SimpleNamespace(image=Path(image),output=sam,query=q['queries'],host=control['sam_host'],ssh_config=Path(control['ssh_config']),vlm_config=Path(control['vlm_config']),cache_namespace=str(output.resolve()),origin='initial_motion_role_missing_support'))
    rows=candidate_rows(sam,0);sheet(image,rows,output/'candidates.jpg')
    schema=obj(dict(selected_ids=STRINGS,reason=STRING))
    def validate(v,r):
        if not v['selected_ids'] or len(set(v['selected_ids']))!=len(v['selected_ids']) or set(v['selected_ids'])-{x['candidate_id'] for x in rows}:raise ValueError('Missing/invalid selected mask IDs')
        return v
    choice=agent(output/'mask_agent',dict(candidates=rows,queries=q['queries'],character=case.get('character_prompt')),
        [('current',Path(image)),('masks',output/'candidates.jpg')],schema,
        'Select clean measured masks for the missing foreground only. Avoid overlapping duplicate masks and masks containing substantial scenery. Do not approve an unusable mask to finish the task.',validate)['result']
    with np.load(depth_path) as d:
        z=d['depth'];transform=d['initial_to_processed'];k=d['processed_intrinsic']
    result=deepcopy(world)
    for row in rows:
        if row['candidate_id'] not in choice['selected_ids']:continue
        mask_path=Path(row['mask_path']);mask=np.asarray(Image.open(mask_path))>0
        support=cv2.warpPerspective(mask.astype('uint8'),transform,z.shape[::-1],flags=cv2.INTER_NEAREST)>0
        xyz,faces=mesh(support,z,k)
        if not len(faces):raise ValueError('Selected foreground has no renderable surface')
        key='motion_support_'+sha(mask_path)[:16];path=output/(key+'.npz');np.savez_compressed(path,xyz=xyz,faces=faces)
        result['objects'][key]=dict(id=key,label=row.get('label',row['query']),geometry=dict(path=str(path.resolve()),sha256=sha(path),gray=176),
            initial_mask=dict(path=str(mask_path.resolve()),sha256=sha(mask_path)),transform=np.eye(4).tolist(),visible=True,state_version=0,
            evidence_origin='initial_observation',observed_mobility='unclassified',centroid=np.median(xyz,axis=0).tolist(),initial_bbox=row['bbox'],
            role_repair_evidence=str((output/'mask_agent/response.json').resolve()))
    write(output/'world.json',result);return result
