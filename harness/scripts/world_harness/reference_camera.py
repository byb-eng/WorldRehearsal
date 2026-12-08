"""Camera-only continuity contract for consecutive reference inputs.

Scene additions are deliberately outside this contract. The persistent reference
camera is carried forward; an image-estimated camera is separate observation data.
"""
from pathlib import Path
import numpy as np
from .append_only_space import rigid
from .core import read,write,sha,fingerprint


def continue_path(previous_cameras, task_cameras):
    previous=np.asarray([rigid(c) for c in previous_cameras])
    task=np.asarray([rigid(c) for c in task_cameras])
    if len(previous)<1 or len(task)<2:raise ValueError('Missing reference camera trajectory')
    start=previous[-1]
    result=(start@np.linalg.inv(task[0]))@task
    result[0]=start
    return result


def check(previous_cameras,next_cameras,previous_intrinsic,next_intrinsic):
    previous=np.asarray([rigid(c) for c in previous_cameras]);following=np.asarray([rigid(c) for c in next_cameras])
    if not len(previous) or not len(following):raise ValueError('Empty reference camera path')
    old=np.asarray(previous_intrinsic,float);new=np.asarray(next_intrinsic,float)
    if old.shape!=(3,3) or new.shape!=(3,3) or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError('Invalid reference intrinsics')
    same_pose=bool(np.array_equal(previous[-1],following[0]));same_lens=bool(np.array_equal(old,new))
    return dict(accepted=same_pose and same_lens,position_and_orientation_exact=same_pose,intrinsic_exact=same_lens,
        previous_tail=previous[-1].tolist(),next_start=following[0].tolist(),reference_intrinsic=old.tolist(),
        previous_cameras_sha256=fingerprint(previous.tolist()),next_cameras_sha256=fingerprint(following.tolist()),
        scene_additions_allowed=True,scene_pixels_compared=False,
        scope='Reference camera pose and projection continuity; does not guarantee generated-video camera adherence or velocity continuity.')


def previous_reference(root,number,base_intrinsic):
    """Read the camera actually used by the preceding reference, not VGGT poses."""
    root=Path(root);previous=root/f't{number-1:03d}'
    if number==1:
        path=root/'t001/historical_camera.npz'
        with np.load(path) as data:
            cameras=data['c2w'][:1];intrinsic=data['intrinsic']
    elif number==2:
        path=previous/'historical_camera.npz'
        with np.load(path) as data:
            cameras=data['c2w'];intrinsic=data['intrinsic'][0] if 'intrinsic' in data and data['intrinsic'].ndim==3 else data['intrinsic'] if 'intrinsic' in data else base_intrinsic
    else:
        path=previous/'plan.json';plan=read(path);cameras=plan['cameras'];intrinsic=plan.get('reference_intrinsic',base_intrinsic)
        render=read(previous/'reference/render.json')
        if render['identity']['cameras_sha256']!=fingerprint(cameras):raise ValueError('Previous reference camera record changed')
    return np.asarray(cameras),np.asarray(intrinsic),dict(path=str(path.resolve()),sha256=sha(path))


def require_generation_contract(root,number,plan,manifest):
    marker=manifest.get('reference_camera_continuity')
    if not marker:raise ValueError('New generation requires a reference camera continuity receipt')
    if sha(marker['path'])!=marker['sha256']:raise ValueError('Reference camera continuity receipt changed')
    record=read(marker['path'])
    for source in record['sources']:
        if sha(source['path'])!=source['sha256']:raise ValueError('Previous reference camera source changed')
    current_k=plan['reference_intrinsic']
    previous,k,_=previous_reference(root,number,current_k)
    expected=check(previous,plan['cameras'],k,current_k)
    if not expected['accepted'] or any(record.get(key)!=value for key,value in expected.items()):
        raise ValueError('Reference camera discontinuity: do not submit generation')
    return record
