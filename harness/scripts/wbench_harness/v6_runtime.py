"""Reuse reviewed v6 actor geometry in the live v1.11 world renderer.

Pilot import preserves its disclosed initial-mask fitting provenance. It is not
an automatic fitter for new cases. Each render uses the current published world,
while actor/camera tracks remain bound to the original navigation contract.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np


def actor_layers(spec, frame, pose=None):
    from wbench_articulated_proxy import body, shade
    extras=[]
    if spec.get('motion_roles'):
        from .motion_roles import layers
        if pose is None:raise ValueError('Motion roles require actual camera pose')
        roots=np.asarray(spec['roots']);delta=roots[frame]-roots[0]+np.asarray(spec.get('surface_offset',[0,0,0]))
        moving=bool(np.linalg.norm(roots[-1]-roots[0])>1e-9)
        active=spec['motion_roles'] if spec['species'] in ('articulated_surface','observed_surface') else [r for r in spec['motion_roles'] if r['role']=='camera_attached']
        joint_time=spec.get('joint_time_start',0)+(frame/spec.get('fps',24) if moving else 0)
        extras=layers(active,np.asarray(pose),delta,joint_time,moving)
        if spec['species'] in ('articulated_surface','observed_surface','none'):return extras
    if spec['species']=='none':return []
    if spec['species']=='observed_surface':
        data=_surface(spec['surface_path'])
        delta=np.asarray(spec['roots'][frame])-np.asarray(spec['roots'][0])
        delta+=np.asarray(spec.get('surface_offset',[0,0,0]))
        return [(data['xyz']+delta,data['faces'],176)]
    roots=np.asarray(spec['roots']);basis=np.asarray(spec['basis'])
    velocity=np.diff(roots,axis=0,prepend=roots[:1]);speed=np.linalg.norm(velocity,axis=1)
    direction=(velocity@basis)[:,[0,2]]
    direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-9)
    if len(direction)>1:direction[0]=direction[1]
    for i in range(1,len(direction)):
        if speed[i]<1e-9:direction[i]=direction[i-1]
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(roots,axis=0),axis=1))]
    species=spec['species'];height=spec['height'];width=spec['width']
    phase=2*np.pi*(distance+spec.get('distance_before',0))/(height*(.45 if species=='human' else .55))
    moving=distance[-1]>1e-9
    def geometry(phase,direction,moving):
        if species in ('horse','bird'):
            from world_harness.gaming_actor import layers
            return layers(dict(spec=dict(species=species),position=np.zeros((1,3)),yaw=np.zeros(1),phase=np.array([phase if moving else 0.])),0)
        return body(species,phase,direction,moving)
    proto=geometry(0,direction[0],moving)
    vertices=np.concatenate([v for v,f,g in proto]);lo=vertices.min(0);hi=vertices.max(0)
    offset=np.array([(lo[0]+hi[0])/2,hi[1],(lo[2]+hi[2])/2])
    scale=np.array([width/(hi[0]-lo[0]),height/(hi[1]-lo[1]),height/(hi[1]-lo[1])])
    if species=='vehicle':
        scale=np.asarray(spec['vehicle_scale'])
        if spec.get('reviewed_vehicle_origin',True):offset=np.zeros(3)
    return extras+shade([(((v-offset)*scale)@basis.T+roots[frame],f,g)
                  for v,f,g in geometry(phase[frame],direction[frame],moving)])


from functools import lru_cache
@lru_cache(maxsize=8)
def _surface(path):
    with np.load(path) as data:return {key:data[key].copy() for key in ('xyz','faces')}


def filter_background(layers, intrinsic):
    """Same initial-coordinate v6 triangle rule; never move or stretch vertices."""
    result=[];stats=[];k=np.asarray(intrinsic)
    for i,(v,f,g) in enumerate(layers):
        tri=v[f]
        if not len(f):continue
        uv=tri@k.T;uv=uv[...,:2]/np.maximum(uv[...,2:],1e-8)
        pixels=np.linalg.norm(uv[:,[1,2,0]]-uv,axis=-1)
        edges=np.linalg.norm(tri[:,[1,2,0]]-tri,axis=-1)
        expected=pixels*np.median(tri[:,:,2],axis=1)[:,None]/k[0,0]
        keep=((edges/np.maximum(expected,1e-8)).max(1)<=8)&(tri[:,:,2].max(1)/np.maximum(tri[:,:,2].min(1),1e-8)<=1.03)
        stats.append(dict(layer=i,total=len(f),kept=int(keep.sum())))
        if keep.any():result.append((v,f[keep],g))
    return result,stats


def install(plan_path, model='ltx'):
    from world_harness.core import read,write,sha,fingerprint
    from scene_harness import live
    from ltx_motion_grid_policy import classify
    plan_path=Path(plan_path).resolve();plan=read(plan_path)
    from .role_prompt import install as install_prompt
    install_prompt(plan)
    from .update_roles import install as install_update_roles
    install_update_roles(plan)
    if model not in ('ltx','wan','h3','nano','wan22','wan13'):raise ValueError('Unknown backend')
    if getattr(live.prepare,'wbench_v6',None):raise ValueError('WBench adapter already installed')
    original_prepare=live.prepare;original_renderer=live.sized_renderer;original_frame=live.reference_frame
    state={}
    from .motion_roles import render_exclusions
    from .coverage_recovery import coverage,install as install_recovery
    install_recovery(render_exclusions(plan.get('motion_roles',[])))
    excluded=set(plan['subject_object_ids'])|set(render_exclusions(plan.get('motion_roles',[])))
    def prepare(root,task_case,number):
        folder=Path(root)/f't{number:03d}';spec=plan['segments'][number-1]
        task=read(Path(task_case)/'config.json')['segments'][number-1]
        if fingerprint(task['cameras'])!=spec['cameras_sha256']:raise ValueError('Actor/camera task binding changed')
        record=dict(policy='wbench_v6_online_render_v1',model=model,plan_sha256=sha(plan_path),
                    segment=number,geometry_source='current published SceneStore world',
                    world_update='unchanged harness_v1_11',initial_fit_provenance=plan['initial_fit_provenance'])
        receipt=folder/'wbench_actor_adapter.json'
        if receipt.exists() and read(receipt)!=record:raise ValueError('Frozen WBench adapter changed')
        if (folder/'reference/render.json').exists() and not receipt.exists():raise ValueError('Cannot replace an existing rendered reference')
        write(receipt,record)
        state.update(spec=spec,folder=folder,index=0,grid=False,coverage=[])
        try:
            result=original_prepare(root,task_case,number)
            if state['coverage']:
                write(folder/'background_coverage.json',dict(policy='background_without_attached_foreground_v1',samples=state['coverage']))
            return result
        finally:state.clear()
    def renderer(world,cache,width,height):
        if not state:return original_renderer(world,cache,width,height)
        # Explicit actor object IDs are hidden only in the render copy; do not
        # delete identity/memory or mutate the persistent observed world.
        copied=deepcopy(world)
        for key in excluded:
            if key in copied['objects']:copied['objects'][key]['visible']=False
            copied.get('spatial_reference',{}).get('tracks',{}).pop(key,None)
        spatial=copied.get('spatial_reference',{})
        spatial['dynamic_object_ids']=[key for key in spatial.get('dynamic_object_ids',[]) if key not in excluded]
        r=original_renderer(copied,cache,width,height)
        r.wbench_background,stats=filter_background(r.layers,world['intrinsics'])
        if not state['grid']:r.grid=lambda pose:np.zeros((768,1344),np.uint8)
        write(state['folder']/'wbench_background_filter.json',dict(world_sha256=fingerprint(world),layers=stats,vertices_unchanged=True))
        return r
    def frame(renderer,pose,output_size=None):
        if state:
            i=state['index'];spec=state['spec']
            if i>=len(spec['roots']):raise ValueError('Actor frame clock exceeded')
            if i in (0,len(spec['roots'])//2,len(spec['roots'])-1):
                renderer.layers=renderer.wbench_background
                state['coverage'].append(dict(frame=i,**coverage(original_frame(renderer,pose,output_size))))
            if i==len(spec['roots'])-1:
                write(state['folder']/'background_coverage.json',dict(policy='background_without_attached_foreground_v1',samples=state['coverage']))
            renderer.layers=renderer.wbench_background+actor_layers(spec,i,pose)
            state['index']+=1
        return original_frame(renderer,pose,output_size)
    prepare.wbench_v6=True
    live.sized_renderer=renderer;live.reference_frame=frame;live.prepare=prepare

    if model=='ltx':
        from model_input_adapter import install as install_model_profile
        install_model_profile(Path(__file__).resolve().parents[2]/'profiles/ltx.json','LTX-2.5 Layout-to-Render')
