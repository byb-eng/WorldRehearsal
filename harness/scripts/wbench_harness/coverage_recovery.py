"""Causal blank-reference recovery; never edit observed camera evidence.

Only fresh runs explicitly installing this module are affected. A planned-pose
patch is a hypothesis, not a measured registration or completed path coverage.
"""
from pathlib import Path
from copy import deepcopy
import numpy as np

POLICY='blank_background_tail_recovery_v1'

def coverage(frame, foreground=None):
    a=np.asarray(frame)
    if a.ndim==3:a=a[...,:3].mean(-1)
    support=a<245
    if foreground is not None:support &= ~np.asarray(foreground,dtype=bool)
    value=float(support.mean())
    return dict(fraction=value,blank=value<.001,threshold=.001)

def relocate_contract(contract, target, last):
    result=deepcopy(contract)
    observed=np.asarray(contract['cameras'],float)
    target=np.asarray(target,float)
    if target.shape!=(4,4) or not np.isfinite(target).all() or not np.allclose(target[3],[0,0,0,1]):
        raise ValueError('Invalid planned endpoint')
    if not np.allclose(target[:3,:3].T@target[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(target[:3,:3]),1):
        raise ValueError('Planned endpoint is not rigid')
    if last not in contract['eligible_views']:raise ValueError('No usable observed tail depth')
    result['observed_cameras']=observed.tolist()
    result['cameras'][last]=target.tolist()
    result['eligible_views']=[last]
    result.update(recovery_policy=POLICY,geometry_status='planned_pose_hypothesis',
        scope='Generated tail depth placed at commanded endpoint to recover reference support; not verified world localization',
        original_observation_poses_preserved=True,reference_poses_changed=False)
    return result

def install(excluded_ids=()):
    from world_harness.core import read,write,sha
    from scene_harness import revisit,observed_update
    if getattr(revisit.assess,'coverage_recovery',False):return
    old_assess=revisit.assess
    def tail(root,number):
        # Written by the role-aware renderer BEFORE attached foreground is added.
        p=Path(root)/f't{number:03d}'/'background_coverage.json'
        if not p.exists():raise ValueError('Missing background coverage; run role-aware renderer')
        return read(p)['samples'][-1]
    def assess(root,number):
        result=old_assess(root,number)
        if tail(root,number)['blank']:
            result=dict(result,skip_update=False,reason='blank_reference_tail_requires_observation',prior_path_decision=result)
        return result
    assess.coverage_recovery=True;revisit.assess=assess
    old_place=observed_update.placement
    def placement(root,number,out,world,policy):
        if not tail(root,number)['blank']:return old_place(root,number,out,world,policy)
        # Compute the ordinary contract in a separate evidence namespace, not by
        # writing then rewriting a frozen placement receipt.
        root=Path(root);out=Path(out);a=read(out/'alignment.json')
        if not a.get('accepted') or a.get('admission_policy')!=observed_update.MODE:
            raise ValueError('Tail recovery needs numerically usable observed depth')
        source=root/f't{number:03d}/plan.json';plan=read(source)
        if not np.allclose(plan['reference_intrinsic'],world['intrinsics']):raise ValueError('Recovery lens mismatch')
        last=len(policy['frames'])
        with np.load(out/'joint_geometry.npz') as d:
            z=d['depth'][last]
            if not np.any(np.isfinite(z)&(z>0)):raise ValueError('No valid tail depth')
        base=dict(mode=observed_update.MODE,cameras=a['cameras'],eligible_views=[last],
            reference_source=dict(path=str(source.resolve()),sha256=sha(source)),
            observation_alignment=dict(path=str((out/'alignment.json').resolve()),sha256=sha(out/'alignment.json')))
        contract=relocate_contract(base,plan['cameras'][-1],last)
        path=root/'rounds'/f't{number:03d}'/'placement.json'
        if path.exists() and read(path)!=contract:raise ValueError('Frozen recovery placement changed')
        write(path,contract)
        return dict(policy,_placement=dict(contract,path=str(path.resolve()),sha256=sha(path)))
    observed_update.placement=placement
    # Bind hypothesis provenance to added objects; historical assets are untouched.
    from scene_harness import high_coverage_live
    old_build=high_coverage_live.build
    def build(world,data,policy,evidence,catalog,draft):
        geometry_world=deepcopy(world)
        for oid in excluded_ids:
            if oid in geometry_world['objects']:geometry_world['objects'][oid]['visible']=False
        candidate=old_build(geometry_world,data,policy,evidence,catalog,draft)
        # Attachment evidence remains immutable in the store, but it must not
        # occlude world-support admission at its obsolete initial-world location.
        for oid in world['objects']:candidate['objects'][oid]=deepcopy(world['objects'][oid])
        if policy.get('_placement',{}).get('recovery_policy')==POLICY:
            for oid,obj in candidate['objects'].items():
                if oid not in world['objects']:
                    obj['geometry_status']='planned_pose_hypothesis'
                    obj['recovery_placement']=policy['_placement']['path']
            from scene_harness.render import sized_renderer,reference_frame
            from world_harness.core import fingerprint
            rendered_world=deepcopy(candidate)
            for oid in excluded_ids:
                if oid in rendered_world['objects']:rendered_world['objects'][oid]['visible']=False
            renderer=sized_renderer(rendered_world,Path(draft)/'recovery_validation_cache',336,192)
            renderer.grid=lambda pose:np.zeros((768,1344),np.uint8)
            last=policy['_placement']['eligible_views'][-1]
            image=reference_frame(renderer,np.asarray(policy['_placement']['cameras'][last]),(336,192))
            check=coverage(image)
            write(Path(draft)/'recovery_coverage.json',dict(check,world_sha256=fingerprint(candidate),placement_sha256=policy['_placement']['sha256']))
            if check['blank']:raise ValueError('Tail recovery still has no renderable background; do not report recovery success')
        return candidate
    high_coverage_live.build=build
