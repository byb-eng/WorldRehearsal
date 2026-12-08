"""Free SE(3) camera paths and coarse references, without claiming observed pose.

Unknown geometry is permitted. Coverage is diagnostic metadata, not a new H3
conditioning channel. Existing scene rendering and its black grid are reused.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import subprocess
import time
import numpy as np
from .core import read, write, sha, fingerprint
from h3_camera_trajectory import validate_poses


def pose(rotation_xyz_deg=(0., 0., 0.), translation=(0., 0., 0.)):
    from scipy.spatial.transform import Rotation
    p = np.eye(4)
    p[:3, :3] = Rotation.from_euler('xyz', rotation_xyz_deg, degrees=True).as_matrix()
    p[:3, 3] = translation
    validate_poses(np.stack([p, p]))
    return p


def trajectory(keyframes, frames):
    """Piecewise shortest-arc SLERP; extra keys express rotations over 180 deg."""
    from scipy.spatial.transform import Rotation, Slerp
    if type(frames) is not int or frames < 2:
        raise ValueError('At least two frames required')
    cameras = validate_poses(keyframes)
    knots = np.linspace(0, 1, len(cameras))
    times = np.linspace(0, 1, frames)
    out = np.repeat(np.eye(4)[None], frames, axis=0)
    out[:, :3, :3] = Slerp(knots, Rotation.from_matrix(cameras[:, :3, :3]))(times).as_matrix()
    for axis in range(3):
        out[:, axis, 3] = np.interp(times, knots, cameras[:, axis, 3])
    out[0], out[-1] = cameras[0], cameras[-1]
    return validate_poses(out)


def pose_distance(a, b):
    a, b = validate_poses([a, b])
    angle = np.degrees(np.arccos(np.clip((np.trace(a[:3,:3].T @ b[:3,:3])-1)/2, -1, 1)))
    return dict(rotation_deg=float(angle), translation_relative_units=float(np.linalg.norm(a[:3,3]-b[:3,3])))


class FreeCameraPlanner:
    name = 'free_camera_se3_v1'

    def plan(self, state, action):
        required = {'target_c2w','instruction','frames','fps','state_change_requested'}
        if not required <= set(action) or set(action)-required-{'via_c2w','target_view_tag'}:
            raise ValueError('Invalid free-camera action')
        if action['frames'] not in (22, 56, 124) or action['fps'] != 24:
            raise ValueError('Declared native 22/56/124 frames at 24fps required')
        if type(action['state_change_requested']) is not bool or not action['instruction'].strip():
            raise ValueError('Instruction and state-change declaration required')
        start = state['planned_pose']['c2w']
        basis = 'commanded trajectory; generated camera pose unmeasured'
        observation = state.get('observed_camera')
        current = next(m for m in state['memories'] if m['id']==state['current_observation'])
        from .continuation import check_camera_start, context, enabled
        check_camera_start(state, current)
        if observation and observation.get('usable_for_planning'):
            if observation.get('image_sha256') != current['sha256']:
                raise ValueError('Observed camera belongs to a different image')
            start = observation['c2w']; basis = deepcopy(observation)
        keys = [start]+action.get('via_c2w',[])+[action['target_c2w']]
        cameras = trajectory(keys, action['frames'])
        result=dict(frames=action['frames'],fps=24,camera_c2w=cameras.tolist(),pose_basis=basis,
            after=dict(c2w=cameras[-1].tolist()),world=deepcopy(state['world']),
            instruction=action['instruction'],target_view_tag=action.get('target_view_tag'),
            state_change_requested=action['state_change_requested'])
        if 'temporal' in state:
            from .temporal import snapshot
            result['temporal']=dict(facts=snapshot(state['temporal']),ledger_sha256=fingerprint(state['temporal']))
        if enabled(state.get('config', {})):
            result['continuation'] = context(state, current)
        return result


def render_reference(world, folder, cameras, fps=24):
    """Render all native frames and save the exact camera trajectory and hashes."""
    from .scene import BundleRenderer
    from PIL import Image
    import cv2
    cameras = validate_poses(cameras)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    request = dict(world_sha256=fingerprint(world),cameras=cameras.tolist(),fps=fps,
                   semantics='coarse visible surfaces plus black grid; unseen geometry is unknown')
    if (folder/'reference_manifest.json').exists():
        old = read(folder/'reference_manifest.json')
        if old['request']!=request or sha(folder/'reference.mp4')!=old['reference_sha256']:
            raise ValueError('Frozen reference changed')
        return old
    started = time.perf_counter()
    renderer = BundleRenderer(world,folder/'cache')
    command = ['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','gray',
        '-s','1344x768','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-threads','2',
        '-crf','0','-pix_fmt','yuv420p',str(folder/'reference.mp4')]
    proc = subprocess.Popen(command,stdin=subprocess.PIPE)
    coverage=[]; hashes=[]
    try:
        for i,camera in enumerate(cameras):
            from .spatial_reference import layers_at
            layers_at(renderer,i)
            frame=renderer.frame(camera)
            proc.stdin.write(frame.tobytes()); hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
            # Exact projected support of coarse surfaces; grid is not known geometry.
            if i in {0,len(cameras)//2,len(cameras)-1}:
                supported=np.zeros((1536,2688),dtype=bool)
                for xyz,faces,_ in renderer.layers:
                    supported |= np.isfinite(renderer.depth(xyz,faces,camera))
                mask=cv2.resize(supported.astype('uint8')*255,(1344,768),interpolation=cv2.INTER_NEAREST)
                Image.fromarray(mask).save(folder/f'known_support_{i:03d}.png')
                Image.fromarray(frame).save(folder/f'reference_{i:03d}.png')
                coverage.append(dict(frame=i,known_fraction=float(supported.mean())))
    finally:
        proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('Reference encoder failed')
    np.savez_compressed(folder/'camera.npz',c2w=cameras,intrinsic=np.repeat(renderer.k[None],len(cameras),axis=0))
    record=dict(request=request,frames=len(cameras),fps=fps,reference_sha256=sha(folder/'reference.mp4'),
        frame_pixel_sha256=hashes,camera_sha256=sha(folder/'camera.npz'),coverage=coverage,
        elapsed_s=time.perf_counter()-started,unknown_mask_sent_to_h3=False)
    if hasattr(renderer,'spatial_audit'):record['spatial_reference']=renderer.spatial_audit
    write(folder/'reference_manifest.json',record)
    return record
