"""LTX user-selected policy: hide scaffold for translation, show for rotation.

Adapter only; frozen harness world maintenance and geometry are unchanged.
"""
from pathlib import Path
import numpy as np

VERSION = 'ltx_translation_no_grid_rotation_grid_v1'
ACTIVE_POLICY = VERSION

def classify(cameras):
    poses=np.asarray(cameras,float)
    if poses.ndim!=3 or poses.shape[1:]!=(4,4) or not np.isfinite(poses).all():
        raise ValueError('Invalid camera trajectory')
    rotations=poses[:,:3,:3] @ poses[0,:3,:3].T
    angles=np.degrees(np.arccos(np.clip((np.trace(rotations,axis1=1,axis2=2)-1)/2,-1,1)))
    return dict(policy=ACTIVE_POLICY,grid_enabled=bool(angles.max()>1e-3 and ACTIVE_POLICY==VERSION),
                max_rotation_degrees=float(angles.max()),threshold_degrees=1e-3)

def install(policy=VERSION):
    global ACTIVE_POLICY
    if policy not in (VERSION, 'ltx_all_no_grid_v1'):raise ValueError('Unknown grid policy')
    ACTIVE_POLICY=policy
    from scene_harness import live
    import interactive_reference as legacy
    from world_harness.core import read,write
    if getattr(live.prepare,'motion_grid_policy',None)==ACTIVE_POLICY:return
    original_prepare=live.prepare;original_grid=legacy.Scene.grid
    state={'enabled':True}
    def grid(self,pose):
        if state['enabled']:return original_grid(self,pose)
        return np.zeros((legacy.H,legacy.W),np.uint8)
    legacy.Scene.grid=grid
    def prepare(root,task_case,number):
        task=read(Path(task_case)/'config.json')['segments'][number-1]
        decision=classify(task['cameras']);folder=Path(root)/f't{number:03d}'
        receipt=folder/'ltx_grid_policy.json'
        if (folder/'reference/render.json').exists() and not receipt.exists():
            raise ValueError('Use a fresh run for the new grid policy')
        if receipt.exists() and read(receipt)!=decision:raise ValueError('Frozen grid policy changed')
        write(receipt,decision)
        old=state['enabled'];state['enabled']=decision['grid_enabled']
        try:return original_prepare(root,task_case,number)
        finally:state['enabled']=old
    prepare.motion_grid_policy=ACTIVE_POLICY
    live.prepare=prepare
