"""Explicit fresh-run fixes; no edits to frozen historical source or answers."""
from pathlib import Path
import numpy as np
from world_harness.core import read,write,sha

def eligible(context,object_id):
 known=object_id in context.get('original_id_image_scope',[])
 projection=next((o for o in context.get('view_projection',{}).get('objects',[]) if o['object_id']==object_id),{})
 plan=next((o for o in context.get('object_plan',{}).get('objects',[]) if o['object_id']==object_id),{})
 # phase=uncertain is set by the projector only on near-plane crossing. The
 # representative sample list can omit that crossing; do not forge visibility.
 possible=projection.get('first_visible_frame') is not None or projection.get('phase')=='uncertain'
 return known and projection.get('rendered_in_reference') is True and possible and plan.get('identity_memory') is True

def install():
 import harness_conditional_identity as ci
 from world_harness import view_memory as vm
 from scene_harness import conditioning
 ci.eligible=eligible
 vm.SCOPE_INSTRUCTIONS+='\nNear-plane clarification: phase=uncertain already indicates a near-plane crossing somewhere on the full path, even if representative samples omit it. Such a known, identity-requested object may use conditional_identity with supported historical appearance; do not claim a current match, entry time, or actual visibility. Fully outside_segment objects remain ineligible.'
 original=conditioning.agent
 def agent(folder,context,images,schema,instructions,validator,**kwargs):
  context=dict(context,near_plane_conditional_identity_fix='v2',unmodeled_regions_are_unknown_not_white=True)
  instructions+='\nUnmodeled/white parts of a coarse reference mean UNKNOWN geometry, not white surfaces or an empty real scene. Camera turns and translations may reveal coherent new regions of the actual environment. Do not require all new views to be present in old meshes. Preserve actual RGB style and exact task; never paint the view blank or copy proxy materials. For model prose, describe a naturally detailed continuous environment throughout the motion. A missing proxy does not authorize inventing specific historical identities. Do not confuse lack of geometry with a camera-pose conflict; if you find a conflict, identify visible or numerical evidence. Actual mismatched poses or collapsed source RGB remain reportable failures.'
  return original(folder,context,images,schema,instructions,validator,**kwargs)
 conditioning.agent=agent

def initial_feedback():
 from scene_harness import semantic_stage
 from scene_harness.initial_contract import retained
 old=semantic_stage.agent
 def agent(folder,context,images,schema,instructions,validator,**kwargs):
  folder=Path(folder)
  if folder.name=='selection':
   root=folder.parent;catalog=read(root/'mask_first/catalog.json');rows=catalog['selected']
   # The builder uses the selected observed surface on its actual depth grid.
   import cv2
   from PIL import Image
   from world_harness.scene import mesh
   with np.load(root/'perception/depth.npz') as d:depth=d['depth'].copy();k=d['processed_intrinsic'].copy()
   depth*=3/float(np.median(depth));counts={}
   for r in rows:
    mask=np.asarray(Image.open(Path(r['mask_path'])))>0
    small=cv2.resize(mask.astype('uint8'),(depth.shape[1],depth.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    _,faces=mesh(small&np.isfinite(depth)&(depth>0),depth,k);counts[r['candidate_id']]=len(faces)
   context=dict(context,observed_surface_renderable_faces=counts)
   instructions+='\nThe program supplies observed_surface_renderable_faces for each mask on the actual cached depth grid. A zero-face mask cannot become a spatial proxy at this resolution. Omit that mask from geometric selection, retaining its supported appearance in scene description/limitations when relevant. Do not invent geometry or delete its source evidence; other masks of the same visible object may provide usable support. This is a sampling limitation, not proof that the object is absent. Select useful supported landmarks as usual.'
   original_validator=validator
   def validate(v,r):
    original_validator(v,r)
    selected=retained(v);bad=[i for i in selected if counts.get(i)==0]
    if bad:raise ValueError('Selected masks have zero renderable triangles; select supported masks and record omitted sampling-limited identities: '+str(bad))
    return v
   validator=validate;write(root/'initial_sampling_evidence.json',dict(counts=counts,source_depth_sha256=sha(root/'perception/depth.npz'),changes_to_depth=False))
  return old(folder,context,images,schema,instructions,validator,**kwargs)
 semantic_stage.agent=agent
