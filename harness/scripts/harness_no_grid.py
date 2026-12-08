"""Explicit no-scaffold renderer policy for fresh runs of any model backend."""
from pathlib import Path
import hashlib
import numpy as np
POLICY='shared_no_scaffold_grid_v1'
def install():
 from scene_harness import live
 from world_harness.core import read,write
 if getattr(live.reference_frame,'no_grid_policy',None)==POLICY:return
 original_frame=live.reference_frame;original_prepare=live.prepare
 def frame(renderer,pose,output_size=None):
  # Apply at the last shared rendering boundary, after actor/model adapters may
  # have set Scene.grid. Object meshes and their structural edges are untouched.
  previous=renderer.grid
  def empty(camera):
   import interactive_reference as ir
   return np.zeros((ir.H,ir.W),np.uint8)
  renderer.grid=empty
  try:return original_frame(renderer,pose,output_size)
  finally:renderer.grid=previous
 def prepare(root,task_case,number):
  folder=Path(root)/f't{number:03d}';p=folder/'shared_no_grid_policy.json'
  record=dict(policy=POLICY,enabled=False,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='background scaffold only; object surfaces and structural edges preserved')
  if p.exists():
   if read(p)!=record:raise ValueError('Frozen no-grid policy changed')
  elif (folder/'reference/render.json').exists() or (folder/'input/manifest.json').exists():raise ValueError('No-grid policy requires fresh input namespace')
  else:write(p,record)
  return original_prepare(root,task_case,number)
 frame.no_grid_policy=POLICY;live.reference_frame=frame;live.prepare=prepare
