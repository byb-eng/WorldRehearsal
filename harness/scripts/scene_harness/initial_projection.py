"""Verify SAM -> mesh -> initial-camera placement in original pixel units.

Semantic authority is the recorded VLM mask review and agent selection. This
checks the executor, not depth accuracy, unseen shape or semantic recognition.
"""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from world_harness.core import sha,fingerprint,write


def verify(world,perception,selected_ids,first_camera,output):
    from world_harness.scene import validate_bundle
    base,_=validate_bundle(world,False);perception=Path(perception)
    if not np.allclose(first_camera,np.eye(4),rtol=0,atol=1e-8):
        raise ValueError('Initial image defines the identity camera; first reference pose differs')
    if set(world['objects'])!=set(selected_ids):
        raise ValueError('Selected masks disappeared during initial geometry construction: '+
            str(sorted(set(selected_ids)-set(world['objects']))))
    with np.load(perception/'depth.npz') as data:
        depth=data['depth'].copy();source_k=data['intrinsic'].copy()
        transform=data['initial_to_processed'].copy()
    if not np.allclose(world['intrinsics'],source_k,rtol=0,atol=1e-8):
        raise ValueError('Initial reference intrinsics differ from source geometry')
    h,w=depth.shape;rows=[]
    for key,o in world['objects'].items():
        if not o['visible']:raise ValueError('Selected initial object is hidden: '+key)
        mask=np.asarray(Image.open(base/o['initial_mask']['path']))>0
        small=cv2.resize(mask.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0
        expected=small&np.isfinite(depth)&(depth>0)
        y,x=np.nonzero(expected)
        with np.load(base/o['geometry']['path']) as asset:
            xyz=asset['xyz'].copy();faces=asset['faces'].copy()
        if not len(faces) or len(xyz)!=len(x):raise ValueError('Incomplete initial observed geometry: '+key)
        tr=np.asarray(o['transform']);points=xyz@tr[:3,:3].T+tr[:3,3]
        if not np.isfinite(points).all() or np.any(points[:,2]<=0):raise ValueError('Invalid initial coordinates: '+key)
        projected=points@source_k.T;projected=projected[:,:2]/projected[:,2:]
        original=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(transform).T
        original=original[:,:2]/original[:,2:]
        error=float(np.linalg.norm(projected-original,axis=1).max())
        if error>1e-4:raise ValueError(f'Initial placement changed for {key}: {error:.3f} source pixels')
        rows.append(dict(mask_id=key,max_reprojection_error_pixels=error,vertices=len(xyz),faces=len(faces)))
    result=dict(decision='approve',authority='programmatic_initial_projection_with_prior_visual_mask_selection',
        world_sha256=fingerprint(world),depth_sha256=sha(perception/'depth.npz'),objects=rows,
        coordinate_units='original RGB pixels',max_reprojection_error_pixels=max(r['max_reprojection_error_pixels'] for r in rows),
        limitations=['Checks selected observed surfaces only; it cannot find objects omitted by perception.',
            'Exact initial projection does not establish correct depth, unseen shape, or later-view quality.'])
    write(output,result);return result
