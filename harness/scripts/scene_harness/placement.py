"""Build coarse hypotheses on fixed reference rays, keeping measured poses separate.

This mode addresses small observation/plan disagreement only. Large motion errors
are explicitly excluded; no video regeneration or historical geometry edit occurs.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from world_harness.core import read,write,sha

MODE='fixed_reference_projection_v1'


def prepare(root,number,out,world,policy):
    if policy.get('placement_mode')=='observed_shared_world_v1':
        from .observed_update import placement
        return placement(root,number,out,world,policy)
    if policy.get('placement_mode')!=MODE:return policy
    root=Path(root);out=Path(out);alignment=read(out/'alignment.json')
    if number==1:
        source=root/'t001/historical_camera.npz'
        with np.load(source) as data:
            trajectory=data['c2w'];k=data['intrinsic']
            if k.ndim==3:
                if not np.allclose(k,k[0]):raise ValueError('Variable historical lens unsupported')
                k=k[0]
    else:
        source=root/f't{number:03d}/plan.json';plan=read(source)
        trajectory=np.asarray(plan['cameras']);k=np.asarray(plan['reference_intrinsic'])
    if not np.allclose(k,world['intrinsics']):raise ValueError('Placement reference lens changed')
    cameras=np.asarray(alignment['cameras']).copy();rows=[];eligible=[]
    with np.load(out/'joint_geometry.npz') as data:
        processed_k=data['source_to_processed']@k
        for view,frame in enumerate(policy['frames'],1):
            fixed=trajectory[frame];observed=cameras[view].copy()
            angle=float(np.degrees(Rotation.from_matrix(observed[:3,:3].T@fixed[:3,:3]).magnitude()))
            distance=float(np.linalg.norm(observed[:3,3]-fixed[:3,3])/alignment['scene_depth'])
            accepted=(view in alignment.get('current_trusted_views',alignment.get('trusted_views',[]))
                and angle<=policy.get('placement_max_angle_degrees',5.)
                and distance<=policy.get('placement_max_translation_depth_fraction',.05))
            if accepted and not np.allclose(data['intrinsic'][view],processed_k):
                raise ValueError('Measured and fixed projection intrinsics differ')
            cameras[view]=fixed
            if accepted:eligible.append(view)
            rows.append(dict(view=view,frame=frame,eligible=accepted,angle_degrees=angle,translation_depth_fraction=distance))
    contract=dict(mode=MODE,cameras=cameras.tolist(),eligible_views=eligible,views=rows,
        reference_source=dict(path=str(source.resolve()),sha256=sha(source)),
        observation_alignment=dict(path=str((out/'alignment.json').resolve()),sha256=sha(out/'alignment.json')),
        original_observation_poses_preserved=True,reference_poses_changed=False,
        scope='Depth initializes geometry on fixed reference rays. Small-disagreement coarse hypotheses, not metric truth.')
    path=root/'rounds'/f't{number:03d}'/'placement.json'
    if path.exists() and read(path)!=contract:raise ValueError('Frozen placement contract changed')
    write(path,contract)
    return dict(policy,_placement=dict(contract,path=str(path.resolve()),sha256=sha(path)))


def cameras(out,policy):
    contract=policy.get('_placement')
    if policy.get('placement_mode')==MODE and contract is None:
        raise ValueError('Fixed-reference placement requires a bound reference trajectory')
    if contract:
        for item in (contract['reference_source'],contract['observation_alignment']):
            if sha(item['path'])!=item['sha256']:raise ValueError('Placement source changed')
        if sha(contract['path'])!=contract['sha256']:raise ValueError('Placement contract changed')
        return np.asarray(contract['cameras'])
    return np.asarray(read(Path(out)/'alignment.json')['cameras'])


def masks_for_fit(masks,policy):
    if not policy.get('_placement'):return masks
    result={i:m for i,m in masks.items() if i in policy['_placement']['eligible_views']}
    if not result:raise ValueError('No small-disagreement fixed-reference support; motion error is outside placement scope')
    return result


def primary_view(masks,policy):
    if policy.get('_placement') and len(policy['frames']) in masks:return len(policy['frames'])
    return min(masks,key=lambda i:(-int(masks[i].sum()),i))


def visible_depth(views,primary,world,policy,cache):
    """Fit a small depth-scale slack to the anchor's observed visibility.

    Pixels selected by SAM are visible target pixels. Small depth ambiguity may
    put them just behind an existing coarse surface. Adjust only the new main
    surface's depth along the same rays; never move protected geometry. A large
    depth conflict cannot be silently solved by pulling an object to the camera.
    """
    from .surfaces import SurfaceRaster
    view=next(v for v in views if v['view']==primary)
    old,_,_=SurfaceRaster(cache).world(world,view['intrinsic'],view['depth'].shape,view['camera'])
    depth=view['depth'];valid=view['mask']&np.isfinite(old)&np.isfinite(depth)&(depth>0)
    margin=policy.get('placement_visibility_depth_margin',.001)
    scale=min(1.,float(np.min(old[valid]/depth[valid]))*(1-margin)) if valid.any() else 1.
    minimum=1-policy.get('placement_depth_scale_slack',.03)
    if scale<minimum:
        return views,dict(applied=False,required_scale=scale,minimum_scale=minimum,
            reason='depth conflict exceeds small-placement scope; unchanged depth must pass visibility checks')
    result=[dict(v,depth=v['depth']*scale) if v['view']==primary else v for v in views]
    return result,dict(applied=scale<1.,primary_view=primary,depth_scale=scale,minimum_scale=minimum,
        fixed_rays_preserved=True,old_geometry_changed=False)
