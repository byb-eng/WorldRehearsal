"""Audit actual tail/reference input agreement without changing world or inputs.

Observation poses are estimates, not ground truth. Mask scores compare visible
proxy pixels against existing SAM evidence; they are diagnostic, not publication
thresholds or an independent reconstruction validation.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from world_harness.core import read, write, sha
from world_harness.visible_geometry import SurfaceRaster


def mask_metrics(rendered, observed, transform):
    union=int((rendered|observed).sum())
    result=dict(iou=float((rendered&observed).sum()/max(union,1)),
        rendered_pixels=int(rendered.sum()), observed_pixels=int(observed.sum()))
    if rendered.any() and observed.any():
        centers=[]
        for mask in (rendered,observed):
            y,x=np.where(mask);uv=np.linalg.inv(transform)@np.array([x.mean(),y.mean(),1.])
            centers.append((uv[:2]/uv[2]).tolist())
        result.update(rendered_centroid=centers[0],observed_centroid=centers[1],
            centroid_distance_pixels=float(np.linalg.norm(np.subtract(*centers))))
    return result


def run(root,number,output):
    from .surface_masks import load
    root=Path(root).resolve();output=Path(output).resolve()
    if (output/'report.json').exists():raise ValueError('Use a fresh audit destination')
    segment=root/f't{number:03d}';receipt=read(root/f'rounds/t{number-1:03d}/complete.json')
    evidence=receipt.get('observation_path')
    if not evidence:raise ValueError('No measured observation geometry for this seam')
    evidence=Path(evidence);views=read(evidence/'views.json')['images']
    tail=np.asarray(Image.open(segment/'input/initial.png').convert('RGB'))
    indices=[i for i,v in enumerate(views) if np.array_equal(tail,np.asarray(Image.open(v['path']).convert('RGB')))]
    if not indices:raise ValueError('Actual input tail is absent from the evidence window')
    view=indices[-1];alignment=read(evidence/'alignment.json');plan=read(segment/'plan.json')
    observed=np.asarray(alignment['cameras'][view]);planned=np.asarray(plan['cameras'][0])
    world=read(segment/'world_before.json');data=np.load(evidence/'joint_geometry.npz')
    transform=data['source_to_processed'];shape=data['depth'].shape[1:]
    k=transform@np.asarray(plan['reference_intrinsic'])
    raster=SurfaceRaster(output/'raster_cache');owners=[]
    for camera in (planned,observed):
        _,owner,ids=raster.world(world,k,shape,camera);owners.append(owner)
    effective=read(Path(receipt['execution']).parent.parent/'effective_plan.json')
    rows=[]
    for op in effective['operations']:
        if op['representation']!='depth_surface' or op['region_id'] not in ids:continue
        masks=load(op,evidence,data)
        if view not in masks:continue
        index=ids.index(op['region_id']);mask=masks[view]
        rows.append(dict(region_id=op['region_id'],
            planned_camera=mask_metrics(owners[0]==index,mask,transform),
            estimated_observation_camera=mask_metrics(owners[1]==index,mask,transform)))
    files=[segment/'input/initial.png',segment/'input/reference.mp4',segment/'plan.json',
        segment/'world_before.json',evidence/'alignment.json',evidence/'joint_geometry.npz']
    report=dict(next_segment=number,tail_view=view,trusted_observation_pose=view in alignment['trusted_views'],
        estimated_pose_angle_difference_degrees=float(np.degrees(Rotation.from_matrix(observed[:3,:3].T@planned[:3,:3]).magnitude())),
        estimated_pose_translation_world_units=float(np.linalg.norm(observed[:3,3]-planned[:3,3])),
        estimated_pose_translation_scene_depth_fraction=float(np.linalg.norm(observed[:3,3]-planned[:3,3])/alignment['scene_depth']),
        same_projection_intrinsic=bool(np.allclose(k,data['intrinsic'][view])),objects=rows,
        scope=__doc__,inputs_unchanged=True,source_sha256={str(p):sha(p) for p in files})
    write(output/'report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--round',type=int,required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    r=run(a.root,a.round,a.output)
    print({k:r[k] for k in ('next_segment','estimated_pose_angle_difference_degrees','objects')})
