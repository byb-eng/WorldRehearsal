"""Last-frame support in an observed shared world; planned rendering poses stay fixed.

Admission checks numerical usability, not reconstruction truth. Legacy proxy-depth
agreement remains recorded, but is not a gate for adding newly observed content.
"""
from pathlib import Path
import numpy as np
from world_harness.core import read,write,sha

MODE='observed_shared_world_v1'


def admit_alignment(out):
    out=Path(out);raw=read(out/'alignment.json')
    if raw.get('admission_policy')==MODE:return raw
    write(out/'alignment_legacy_gate.json',raw)
    try:
        cams=np.asarray(raw['cameras'],dtype=float);tr=np.asarray(raw['local_to_world'],dtype=float)
        scale=float(raw['scale']);depth=float(raw['scene_depth'])
        valid=(cams.ndim==3 and cams.shape[1:]==(4,4) and len(cams)>1
               and tr.shape==(4,4) and np.isfinite(cams).all() and np.isfinite(tr).all()
               and np.isfinite(scale) and scale>0 and np.isfinite(depth) and depth>0
               and np.allclose(cams[:,3,:],[0,0,0,1],atol=1e-5)
               and np.allclose(cams[:,:3,:3].transpose(0,2,1)@cams[:,:3,:3],np.eye(3),atol=1e-4)
               and np.allclose(np.linalg.det(cams[:,:3,:3]),1,atol=1e-4))
    except (KeyError,TypeError,ValueError):valid=False
    result=dict(raw,accepted=bool(valid),legacy_gate_accepted=raw.get('accepted',False),
        admission_policy=MODE,legacy_gate_sha256=sha(out/'alignment_legacy_gate.json'),
        admission_scope='Numerically usable shared-image Sim3; not metric geometry certification',
        reference_cameras_rebased=False,old_world_modified=False)
    write(out/'alignment.json',result)
    return result


def placement(root,number,out,world,policy):
    root=Path(root);out=Path(out);a=read(out/'alignment.json')
    if a.get('admission_policy')!=MODE or not a['accepted']:raise ValueError('Observed alignment not admitted')
    source=root/f't{number:03d}/plan.json'
    if not source.exists():source=root/'t001/historical_camera.npz'
    if source.suffix=='.json':
        k=np.asarray(read(source)['reference_intrinsic'])
    else:
        with np.load(source) as d:k=d['intrinsic'];k=k[0] if k.ndim==3 else k
    if not np.allclose(k,world['intrinsics']):raise ValueError('Reference lens changed')
    last=len(policy['frames']);cams=np.asarray(a['cameras'])
    with np.load(out/'joint_geometry.npz') as d:
        z=d['depth'][last]
        eligible=[last] if last<len(cams) and np.any(np.isfinite(z)&(z>0)) else []
    contract=dict(mode=MODE,cameras=cams.tolist(),eligible_views=eligible,
        reference_source=dict(path=str(source.resolve()),sha256=sha(source)),
        observation_alignment=dict(path=str((out/'alignment.json').resolve()),sha256=sha(out/'alignment.json')),
        original_observation_poses_preserved=True,reference_poses_changed=False,
        scope='Last observed visible surfaces only; no unseen geometry completion; fixed planned rendering path')
    path=root/'rounds'/f't{number:03d}'/'placement.json'
    if path.exists() and read(path)!=contract:raise ValueError('Frozen placement contract changed')
    write(path,contract)
    return dict(policy,_placement=dict(contract,path=str(path.resolve()),sha256=sha(path)))
