"""Automatic task/subject planning from an already constructed harness world.

Background construction remains SAM/VGGT/agent v1.11. This module neither reads
official subject masks nor generates hidden scene geometry. Mixed interaction
types are explicitly rejected until an action adapter exists.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .policy import select,official_motion


def compile_plan(case,world,image,output,model,frames=124,fps=24):
    from world_harness.core import read,write,sha,fingerprint,freeze_copy
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if any(t['type']!='navigation' for t in case['interactions']):
        raise ValueError('Mixed-task case needs an explicit action adapter; do not turn non-navigation into a static clip')
    if frames<2 or fps<=0:raise ValueError('Invalid frame clock')
    decision=select(case,1,model,world,image,output/'subject_selection')
    choice=decision['selection']
    if not choice['ready']:raise ValueError('Subject selection not ready: '+choice['reason'])
    vertices=[];faces=[];count=0
    for key in choice['subject_ids']:
        obj=world['objects'][key];path=Path(world['source'])/obj['geometry']['path']
        if sha(path)!=obj['geometry']['sha256']:raise ValueError('Observed actor geometry changed')
        with np.load(path) as data:
            tr=np.asarray(obj['transform']);xyz=data['xyz']@tr[:3,:3].T+tr[:3,3]
            vertices.append(xyz);faces.append(data['faces']+count);count+=len(xyz)
    basis=Rotation.from_euler('y',choice['heading_degrees'],degrees=True).as_matrix()
    height=1.;width=.5;anchor=np.zeros(3);pivot=np.array([0.,0.,3.])
    provenance=dict(source='agent-selected SAM/VGGT world objects',official_subject_mask_used=False,
                    geometry='observed silhouette/depth; hidden dimensions and ground contact are uncertain',
                    warnings=choice['limitations'])
    if vertices:
        xyz=np.concatenate(vertices);k=np.asarray(world['intrinsics']);valid=xyz[:,2]>1e-4
        if valid.sum()<20:raise ValueError('Too few visible subject geometry points')
        uv=xyz[valid]@k.T;uv=uv[:,:2]/uv[:,2:];lo,hi=np.quantile(uv,[.01,.99],axis=0)
        depth=float(np.median(xyz[valid,2]));height=float((hi[1]-lo[1])*depth/k[1,1]);width=float((hi[0]-lo[0])*depth/k[0,0])
        if min(height,width)<=0:raise ValueError('Degenerate subject extent')
        anchor=np.linalg.inv(k)@np.array([(lo[0]+hi[0])/2,hi[1],1.])*depth
        pivot=anchor-np.array([0.,height*.5,0.])
        provenance.update(anchor=anchor.tolist(),height=height,width=width,
                          ground_contact='initial silhouette bottom anchor, not validated terrain contact')
        if choice['proxy']=='observed_surface':
            p=output/'observed_actor.npz'
            if not p.exists():np.savez_compressed(p,xyz=xyz,faces=np.concatenate(faces))
            else:
                with np.load(p) as data:
                    if not np.array_equal(data['xyz'],xyz):raise ValueError('Frozen surface changed')
            provenance['surface_sha256']=sha(p)
    from .motion_roles import compile_roles
    role_assets=compile_roles(world,choice['motion_roles'],output/'motion_roles')
    from .camera_motion import compile_first_person
    fp_tracks=None;camera_policy=None
    if case['settings']['perspective']=='first_person':
        fp_tracks,camera_policy=compile_first_person([i['action'] for i in case['interactions']],frames)
    pose=np.eye(4);position=anchor.copy();segments=[];actors=[];distance_before=0.;joint_elapsed=0.
    for n,item in enumerate(case['interactions'],1):
        motion=official_motion(case,n);keys=item['action'].split('+');fp=motion['perspective']=='first_person'
        fwd=int('W' in keys)-int('S' in keys);side=int('D' in keys)-int('A' in keys)
        yaw=(int('right' in keys)-int('left' in keys))*72
        pitch=int('up' in keys)-int('down' in keys)
        step=1.2 if fp else height
        forward=pose[:3,2].copy();right=pose[:3,0].copy()
        if not fp:
            forward[1]=0;right[1]=0
            forward/=max(np.linalg.norm(forward),1e-9);right/=max(np.linalg.norm(right),1e-9)
        delta=(forward*fwd+right*side)*step
        cameras=[];roots=[];start=pose.copy();subject_start=position.copy();center=pivot+(position-anchor)
        for t in np.linspace(0,1,frames):
            c=start.copy();rot=Rotation.from_euler('yx',[yaw*t,pitch*72*t if fp else 0],degrees=True).as_matrix()
            if fp:
                c=fp_tracks[n-1][len(cameras)].copy();p=position.copy()
            else:
                p=subject_start+delta*t
                orbit=Rotation.from_euler('y',yaw*t,degrees=True).as_matrix()
                c[:3,:3]=orbit@start[:3,:3]
                c[:3,3]=center+delta*t+orbit@(start[:3,3]-center)
                if pitch:
                    c[:3,3]+=[0.,-pitch*height*.5*t,0.]
                    z=center+delta*t-c[:3,3];z/=np.linalg.norm(z)
                    x=np.cross([0.,1.,0.],z);x/=max(np.linalg.norm(x),1e-9)
                    c[:3,:3]=np.column_stack([x,np.cross(z,x),z])
            cameras.append(c);roots.append(p)
        cameras=np.asarray(cameras);cameras[0]=start;roots=np.asarray(roots)
        pose=cameras[-1];position=roots[-1]
        spec=dict(species=choice['proxy'],motion_roles=role_assets,frame_offset=(n-1)*(frames-1),joint_time_start=joint_elapsed,fps=fps,height=height,width=width,basis=basis.tolist(),roots=roots.tolist(),
                  distance_before=distance_before,cameras_sha256=fingerprint(cameras.tolist()))
        if choice['proxy']=='observed_surface':
            spec.update(surface_path=str((output/'observed_actor.npz').resolve()),surface_offset=(subject_start-anchor).tolist())
        if choice['proxy']=='articulated_surface':spec['surface_offset']=(subject_start-anchor).tolist()
        # Generic vehicle dimensions use the same silhouette fit as other rigs;
        # only the reviewed case17 pilot carries its separately fitted scale.
        if choice['proxy']=='vehicle':
            from wbench_articulated_proxy import body
            v=np.concatenate([v for v,f,g in body('vehicle')]);extent=np.ptp(v,axis=0)
            spec['vehicle_scale']=[width/extent[0],height/extent[1],height/extent[1]]
            spec['reviewed_vehicle_origin']=False
        distance_before+=float(np.linalg.norm(np.diff(roots,axis=0),axis=1).sum())
        if np.linalg.norm(roots[-1]-roots[0])>1e-9:joint_elapsed+=(frames-1)/fps
        actors.append(spec);segments.append(dict(instruction=motion['text'],cameras=cameras.tolist()))
    plan=dict(version='wbench_actor_world_v1',segments=actors,subject_object_ids=choice['subject_ids'],
              case_record=case,model=model,camera_policy=camera_policy,motion_roles=role_assets,initial_fit_provenance=provenance,decision_sha256=sha(output/'subject_selection/decision.json'))
    config=dict(case='wbench_'+str(case['id']),caption=case.get('environment_prompt',''),segments=segments)
    for name,value in [('actor_plan.json',plan),('config.json',config)]:
        path=output/name
        if path.exists() and read(path)!=value:raise ValueError('Frozen task changed')
        write(path,value)
    write(output/'t01/reference/planned_world.json',world)
    freeze_copy(image,output/'t01/input/initial.png')
    return plan
