"""Deterministic upright navigation, separate from semantic actor selection.

Angles/distances are reference policy, NOT official numeric benchmark targets.
A whole-sequence pitch budget avoids flipping at poles and preserves inverse paths.
"""
import numpy as np
from scipy.spatial.transform import Rotation

POLICY='upright_navigation_v1'

def compile_first_person(actions, frames=124, turn_degrees=72., pitch_limit=85., step=1.2):
    if frames<2 or not 0<pitch_limit<90 or not 0<turn_degrees<=180 or step<0:
        raise ValueError('Invalid camera policy')
    keys=[set(x.split('+')) for x in actions]
    if any(k-set(['W','S','A','D','left','right','up','down']) for k in keys):
        raise ValueError('Unsupported navigation action')
    increments=[int('up' in k)-int('down' in k) for k in keys]
    cumulative=np.cumsum([0]+increments)*turn_degrees
    scale=min(1.,pitch_limit/max(float(np.max(np.abs(cumulative))),1e-12))
    yaw=pitch=0.;position=np.zeros(3);tracks=[]
    for k,di in zip(keys,increments):
        dy=(int('right' in k)-int('left' in k))*turn_degrees
        dp=di*turn_degrees*scale
        t=np.linspace(0,1,frames)
        rotations=np.array([Rotation.from_euler('y',yaw+dy*s,degrees=True).as_matrix()@
                            Rotation.from_euler('x',pitch+dp*s,degrees=True).as_matrix() for s in t])
        # Keep the prior explicit start-heading translation policy, rather than
        # silently turning combined forward+turn instructions into curved paths.
        delta=step*((int('W' in k)-int('S' in k))*rotations[0,:,2]+
                    (int('D' in k)-int('A' in k))*rotations[0,:,0])
        poses=np.repeat(np.eye(4)[None],frames,axis=0)
        poses[:,:3,:3]=rotations;poses[:,:3,3]=position+t[:,None]*delta
        tracks.append(poses);position=poses[-1,:3,3].copy();yaw+=dy;pitch+=dp
    report=dict(policy=POLICY,world_vertical='initial camera +Y (down), not independently estimated gravity',
                yaw_degrees_per_action=turn_degrees,pitch_degrees_per_action=turn_degrees*scale,
                requested_pitch_degrees=turn_degrees,pitch_scale=scale,pitch_limit=pitch_limit,
                magnitude_source='explicit harness reference policy; official text has no angle',
                translation='straight along segment-start viewing/right direction',
                pitch_budget_changed=scale<1.,frames=frames)
    return tracks,report
