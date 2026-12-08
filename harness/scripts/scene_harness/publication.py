"""Mandatory same-camera visual review before activating a world edit."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from world_harness.core import read,write,sha,fingerprint
from world_harness.integrated import obj,STRING
from world_harness.spatial_reference import layers_at
from append_only_v2.primary_review import review
from .render import sized_renderer,reference_frame

SCHEMA=obj(dict(decision=dict(type='string',enum=['accept','reject']),reason=STRING))


def inspect(parent,before,after,plan,out,destination,*,publication_standard='strict_reconstruction',placement_policy=None):
    from .placement import cameras
    destination=Path(destination);cams=cameras(out,placement_policy or {})
    images=read(Path(out)/'views.json')['images'];selected=sorted(set([0,1,len(cams)-2 if len(cams)>6 else len(cams)-1,5]))
    from .expansion import enabled, REVIEW
    expansion=enabled(placement_policy or {})
    if expansion:
        selected=sorted(set(selected)|{s['view'] for op in plan['operations'] for s in op['support']})
    renderers=[sized_renderer(w,destination/f'cache_{i}',448,256) for i,w in enumerate((before,after))]
    sheet=Image.new('RGB',(1344,280*len(selected)),'white');draw=ImageDraw.Draw(sheet);changes=[]
    for row,i in enumerate(selected):
        panels=[Image.open(images[i]['path']).convert('RGB').resize((448,256))];arrays=[]
        for renderer in renderers:
            layers_at(renderer,0);array=reference_frame(renderer,cams[i]);arrays.append(array);panels.append(Image.fromarray(array))
        changes.append(dict(view=i,changed_fraction=float((np.abs(arrays[0].astype(int)-arrays[1].astype(int))>10).mean())))
        for col,(panel,label) in enumerate(zip(panels,['observation','persistent world before','candidate update'])):
            sheet.paste(panel,(col*448,row*280+24));draw.text((col*448+5,row*280+5),f'view {i}: {label}',fill='black')
    destination.mkdir(parents=True,exist_ok=True);sheet.save(destination/'comparison.jpg',quality=94)
    context=dict(publication_standard=publication_standard,parent_revision=parent,candidate_sha256=fingerprint(after),plan_sha256=fingerprint(plan),
        fixed_intrinsic=before['intrinsics'],same_camera_before_after=True,changes=changes)
    if placement_policy and placement_policy.get('_placement'):
        context['construction_placement']=placement_policy['_placement']
    if expansion:
        context['entity_update_policy']=(placement_policy or {})['entity_update_policy']
        context['entities']=[dict(region_id=op['region_id'],description=op['description'],
            support_views=[s['view'] for s in op['support']]) for op in plan['operations']]
    instructions='''
Review an update to ONE persistent world. Inspect all supplied views before accepting.
Reject duplicated known regions, moved old structures, detached seams, fragmented surfaces,
or unexplained changes at the repeated anchor. New observed space may be added, but require
consistent placement. Do not approve only because numerical coverage improved. If the
candidate is visibly better but inconsistent across views, reject and retain the old world.
'''
    if publication_standard=='coarse_reference':
        instructions='''Review a coarse reference scene update in the SAME persistent world.
Inspect all views for sensible placement, scale, object identity and preserved old geometry.
Minor surface gaps, incomplete thin parts, silhouette or depth error are quality notes,
not automatic rejection. Accept a useful recognizable new proxy with reasonable placement.
Reject gross misplacement, duplicate known objects, moved old structures or major floating fragments.
This does not certify a complete or physically accurate reconstruction.
'''
    if expansion and publication_standard=='coarse_reference':instructions=REVIEW
    response=review(destination/'agent',context,[destination/'comparison.jpg'],schema=SCHEMA,instructions=instructions)
    record=dict(accepted=response['result']['decision']=='accept',reason=response['result']['reason'],
                parent_revision=parent,candidate_sha256=fingerprint(after),plan_sha256=fingerprint(plan),
                review_response_sha256=sha(destination/'agent/response.json'),comparison_sha256=sha(destination/'comparison.jpg'))
    write(destination/'decision.json',record)
    return dict(path=str((destination/'decision.json').resolve()),sha256=sha(destination/'decision.json')),record
