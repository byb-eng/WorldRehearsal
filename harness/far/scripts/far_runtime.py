"""Shared model-independent reference hook; install after model/actor adapters.

Measured SceneStore geometry, localization and coverage builders remain original.
Only the reference raster is changed. Metadata for new partitions is recorded
after the normal update builder, without editing the candidate world.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from far_background import sha,fingerprint,render_points
from far_agent import read,write
from far_state import Manager,StageBusy
from far_geometry import selected_layers,apply_recipe

def verify_release():
    release=Path(__file__).resolve().parents[1];manifest=read(release/'release.json')
    for path,digest in manifest['sources'].items():
        if sha(release/path)!=digest:raise ValueError('Far harness release changed: '+path)
    return manifest

def attach(original,world,cache,width,height,manager,image,task,cameras=None):
    try:entries,state=manager.prepare(world,image,task)
    except StageBusy as error:
        renderer=original(world,cache,width,height)
        write(Path(cache)/'far_background_deferred.json',dict(reason=str(error),generation_blocked=False,world_unchanged=True))
        return renderer
    copied=deepcopy(world);groups={};deferred=[]
    dynamic=set(world.get('spatial_reference',{}).get('dynamic_object_ids',[]))
    for entry in entries.values():
        recipe=entry['recipe'];support=entry['support'];oid=support['object_id']
        if not recipe or not world['objects'][oid].get('visible',True) or oid in dynamic:continue
        if cameras is not None and recipe['role']=='distant_terrain':
            travel=np.linalg.norm(np.asarray(cameras)[:,:3,3]-np.asarray(recipe['anchor'])[:3,3],axis=1).max()
            if travel>recipe['max_translation']:
                deferred.append(dict(key=support['key'],reason='task leaves frozen distant-prior validity region; keep measured support for entire segment'))
                continue
        groups.setdefault(oid,[]).append(entry)
    for oid in groups:copied['objects'][oid]['visible']=False
    # Hide transformed groups from the original renderer, then restore every
    # face in its correct partition. Local parts of mixed meshes are retained.
    renderer=original(copied,cache,width,height);additions=[];skies={};receipts=[]
    for oid,items in groups.items():
        obj=world['objects'][oid];path=Path(world['source'])/obj['geometry']['path']
        with np.load(path) as z:data={k:z[k].copy() for k in z.files}
        selected=np.zeros(len(data['faces']),bool)
        for item in items:
            s=item['support'];recipe=item['recipe'];part=s['partition']
            chosen=np.ones(len(selected),bool) if part is None else data['face_partition']==part
            if np.any(selected&chosen):raise ValueError('Conflicting far ownership for one face')
            selected|=chosen
            layers=selected_layers(data,chosen,obj['transform'],obj['geometry'].get('gray',176))
            if hasattr(renderer,'wbench_background'):
                from wbench_harness.v6_runtime import filter_background
                layers,_=filter_background(layers,world['intrinsics'])
            proxy=apply_recipe(layers,recipe);additions+=proxy
            if recipe['role']=='atmosphere':
                for v,_,_ in proxy:skies[id(v)]=recipe
            receipts.append(dict(key=s['key'],object_id=oid,partition=part,faces=int(chosen.sum()),recipe=recipe))
        local=selected_layers(data,~selected,obj['transform'],obj['geometry'].get('gray',176))
        if hasattr(renderer,'wbench_background'):
            from wbench_harness.v6_runtime import filter_background
            local,_=filter_background(local,world['intrinsics'])
        additions+=local
    renderer.layers+=additions
    if hasattr(renderer,'spatial_static'):renderer.spatial_static+=additions
    if hasattr(renderer,'wbench_background'):renderer.wbench_background+=additions
    depth=renderer.depth
    def directional_depth(xyz,faces,pose):
        recipe=skies.get(id(xyz))
        if recipe:xyz=render_points(xyz,'atmosphere',recipe['anchor'],pose)
        return depth(xyz,faces,pose)
    renderer.depth=directional_depth
    # The representation is uniformly no-grid; structural object edges stay.
    renderer.grid=lambda pose:np.zeros((768,1344),np.uint8)
    receipt=dict(policy='far_background_v2_harness',world_sha256=fingerprint(world),
        scale=state['scale'],applied=receipts,deferred=deferred,measurement_world_unchanged=True,
        camera_path_unchanged=True,grid=False,local_faces_not_displaced=True,
        uncertainty_does_not_block_generation=True)
    write(Path(cache)/'far_background_render.json',receipt)
    renderer.far_background_receipt=receipt
    return renderer

def install(root,task_case,settings=None,agent=None):
    """Call after the model/actor install, before configure/advance, in that process."""
    from scene_harness import live,render,extreme_reference,high_coverage_live
    release=verify_release();root=Path(root).resolve();task_case=Path(task_case).resolve()
    if getattr(live.sized_renderer,'far_background_v2',False):raise ValueError('Far renderer already installed')
    config=read(task_case/'config.json');image=task_case/'t01/input/initial.png'
    settings=settings or dict(policy='far_background_v2_harness',alpha=.2,scale_report=None)
    if settings.get('policy')!='far_background_v2_harness' or settings.get('alpha')!=.2:raise ValueError('Unrecognized far policy')
    receipt=root/'far_background_install.json'
    binding=dict(policy=settings,release_sha256=sha(Path(__file__).resolve().parents[1]/'release.json'),task_sha256=sha(task_case/'config.json'),initial_sha256=sha(image))
    if receipt.exists():
        if read(receipt)!=binding:raise ValueError('Frozen far installation changed')
    elif any(root.glob('t*/input/manifest.json')) or any(root.glob('rounds/t*/complete.json')):
        raise ValueError('Use a new run; existing submitted reference inputs are immutable')
    else:write(receipt,binding)
    manager=Manager(root,settings,**({'agent':agent} if agent is not None else {}))
    def factory(original):
        def sized(world,cache,width,height):
            verify_release()
            # Actual live plan contains the continued world-frame camera path.
            plan_path=Path(cache).parent.parent/'plan.json'
            cameras=read(plan_path)['cameras'] if plan_path.exists() else None
            return attach(original,world,cache,width,height,manager,image,config,cameras)
        sized.far_background_v2=True
        return sized
    live.sized_renderer=factory(live.sized_renderer)
    render.sized_renderer=factory(render.sized_renderer)
    original_build=extreme_reference.build
    def build(before,data,policy,evidence,catalog,destination):
        result=original_build(before,data,policy,evidence,catalog,destination)
        # This sidecar is not an admission gate or a second world review.
        try:manager.register_update(before,result,policy,evidence,catalog,destination)
        except (KeyError,ValueError,OSError) as error:
            write(Path(destination)/'far_provenance_deferred.json',dict(error=str(error),world_update_blocked=False))
        return result
    extreme_reference.build=build;high_coverage_live.build=build
    return manager

def install_from_env(root,task_case):
    import os
    path=os.environ.get('HARNESS_FAR_BACKGROUND_CONFIG')
    return install(root,task_case,read(path)) if path else None
