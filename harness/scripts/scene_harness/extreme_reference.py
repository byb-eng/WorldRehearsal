"""High-coverage reference draft: all accepted masks, nested regions, one surface.

No video inference and no mutation/publication of the source scene. This explicit
experimental endpoint replaces sparse agent selection with deterministic support
union; accepted perception, fixed world poses and old geometry remain evidence.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import time
import cv2
import numpy as np
from PIL import Image
from world_harness.core import read,write,sha,fingerprint
from world_harness.visible_geometry import SurfaceRaster
from world_harness.scene import mesh
from world_harness.append_only_space import validate_mesh
from .evidence import joint
from .placement import cameras
from .store import SceneStore,verify_world

PROJECT=Path(__file__).resolve().parents[2]
POLICY='all_reviewed_support_layered_scene_v1'


def partition(rows, shape, transform):
    """Every mask contributes support; small contained masks label parent parts.

    Near-identical alternatives are merged, not layered in 3D. Labels describe
    per-view partitions rather than claiming new cross-view physical identities.
    """
    candidates=[]
    for row in rows:
        mask=cv2.warpPerspective((np.asarray(Image.open(row['mask_path']))>0).astype('uint8'),
            transform,shape[::-1],flags=cv2.INTER_NEAREST)>0
        if not mask.any():continue
        candidates.append(dict(row=row,mask=mask,area=int(mask.sum()),aliases=[row['candidate_id']]))
    kept=[]
    for item in sorted(candidates,key=lambda x:(-x['row']['score'],x['row']['candidate_id'])):
        duplicate=None
        for other in kept:
            if min(item['area'],other['area'])/max(item['area'],other['area'])<.7:continue
            overlap=int((item['mask']&other['mask']).sum())
            if overlap/max(item['area']+other['area']-overlap,1)>=.75:
                duplicate=other;break
        if duplicate is None:kept.append(item)
        else:
            duplicate['mask']|=item['mask'];duplicate['area']=int(duplicate['mask'].sum())
            duplicate['aliases']+=item['aliases']
    kept.sort(key=lambda x:(-x['area'],x['row']['candidate_id']))
    owners=np.full(shape,-1,np.int32);regions=[]
    for index,item in enumerate(kept):
        parents=[j for j,other in enumerate(kept[:index])
            if other['area']>=1.2*item['area'] and (item['mask']&other['mask']).sum()>=.95*item['area']]
        parent=min(parents,key=lambda j:kept[j]['area']) if parents else None
        level=regions[parent]['level']+1 if parent is not None else 0
        owners[item['mask']]=index
        regions.append(dict(partition_id=index,label=item['row']['label'],mask_ids=item['aliases'],
            parent_partition_id=parent,level=level,observed_pixels=item['area']))
    for index,row in enumerate(regions):row['exclusive_pixels']=int((owners==index).sum())
    return owners,regions


def uncovered(mask, existing_depth):
    # Existing geometry has precedence. There is no new layer behind/over an
    # occupied pixel solely to inflate object counts or hide a depth conflict.
    return mask&~np.isfinite(existing_depth)


def primary_support(points, faces, camera, intrinsic, support):
    """Later source views may extend beyond the primary FOV, not fill its gaps."""
    local=(points-camera[:3,3])@camera[:3,:3];q=local@intrinsic.T
    uv=q[:,:2]/np.maximum(q[:,2:],1e-10);h,w=support.shape
    inside=(local[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<=w-1)&(uv[:,1]>=0)&(uv[:,1]<=h-1)
    xy=np.rint(np.where(inside[:,None],uv,0)).astype(int)
    supported=~inside|support[xy[:,1],xy[:,0]]
    return faces[supported[faces].all(1)]


def attributes(depth, intrinsic, camera, selected, owners, regions, faces):
    """World-normal gray tones + nested-mask contrast; no RGB texture or grid edits."""
    safe=depth.copy();good=np.isfinite(safe)&(safe>0)
    safe[~good]=np.median(safe[good]);z=cv2.GaussianBlur(safe.astype('float32'),(7,7),1.5)
    yy,xx=np.indices(z.shape);points=(np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(intrinsic).T)*z[...,None]
    dy,dx=np.gradient(points,axis=(0,1));normal=np.cross(dx,dy)@camera[:3,:3].T
    normal/=np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),1e-8)
    light=np.array([.65,-.25,.72]);light/=np.linalg.norm(light)
    y,x=np.nonzero(selected);part=owners[y,x];level=np.array([r['level'] for r in regions])[part]
    tones=np.clip((np.abs(normal[y,x]@light)*4).astype(int),0,3)
    # Preserve the established four gray values; nested parts receive a modest
    # stable contrast, while shading/real depth still communicate 3D orientation.
    tones=np.clip(tones-(level%2),0,3)
    gray=np.array([146,170,194,218],np.uint8)[np.rint(tones[faces].mean(1)).astype(int)]
    groups=part[faces];boundary=(groups.min(1)!=groups.max(1))
    return dict(face_gray=gray,edge_faces=faces[boundary],face_partition=groups[:,0])


def build(before, data, policy, evidence, catalog, destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    world=deepcopy(before);raster=SurfaceRaster(destination/'raster_cache')
    cams=cameras(evidence,policy);alignment=read(Path(evidence)/'alignment.json')
    shape=data['depth'].shape[1:];eligible=sorted(policy['_placement']['eligible_views'],reverse=True)
    if not eligible:raise ValueError('No localized observation views')
    observations={};inventory=[];audit=[];primary=eligible[0]
    for i in eligible:
        rows=[r for r in catalog['selected'] if r['view']==i]
        owners,regions=partition(rows,shape,data['source_to_processed'])
        observations[i]=(owners,regions);inventory.append(dict(view=i,accepted_masks=len(rows),regions=regions))
    primary_union=observations[primary][0]>=0
    for i in eligible:
        owners,regions=observations[i];depth=data['depth'][i]*alignment['scale']
        union=(owners>=0)&np.isfinite(depth)&(depth>0)
        old,old_owner,old_ids=raster.world(world,data['intrinsic'][i],shape,cams[i])
        selected=uncovered(union,old)
        xyz,faces=mesh(selected,depth,data['intrinsic'][i]);xyz=xyz@cams[i,:3,:3].T+cams[i,:3,3]
        if i!=primary and len(faces):faces=primary_support(xyz,faces,cams[primary],data['intrinsic'][primary],primary_union)
        support_counts={key:int((union&(old_owner==j)).sum()) for j,key in enumerate(old_ids) if (union&(old_owner==j)).any()}
        record=dict(view=i,reviewed_union_pixels=int(union.sum()),new_pixels=int(selected.sum()),
            old_support_pixels=int((union&np.isfinite(old)).sum()),matched_existing_regions=support_counts,
            faces=len(faces),reviewed_union_fraction=float(union.mean()))
        if len(faces):
            payload=attributes(depth,data['intrinsic'][i],cams[i],selected,owners,regions,faces)
            path=destination/f'observed_view_{i:02d}.npz'
            np.savez_compressed(path,xyz=xyz,faces=faces,**payload);validate_mesh(path)
            key='observed_scene_'+fingerprint(dict(evidence=sha(Path(evidence)/'joint_geometry.npz'),view=i))[:16]
            world['objects'][key]=dict(id=key,label='Observed scene support with nested mask partitions',
                geometry=dict(path=str(path.resolve()),sha256=sha(path),gray=194),transform=np.eye(4).tolist(),
                visible=True,state_version=1,evidence_origin='generated_observation',observed_mobility='unverified_static',
                supersedes=[],identity_roots=[key],evidence=dict(view=i,geometry_sha256=sha(Path(evidence)/'joint_geometry.npz'),
                    candidate_masks=[r['candidate_id'] for r in catalog['selected'] if r['view']==i],
                    semantics='Spatial support patch, NOT one physical object or a new instance per source view'))
            record['world_region_id']=key
        audit.append(record)
    verify_world(world)
    assert all(before['objects'][key]==world['objects'][key] for key in before['objects'])
    coverage=[]
    for i in eligible:
        union=observations[i][0]>=0;k=data['intrinsic'][i]
        d0,_,_=raster.world(before,k,shape,cams[i]);d1,_,_=raster.world(world,k,shape,cams[i])
        coverage.append(dict(view=i,before_fraction=float(np.isfinite(d0).mean()),after_fraction=float(np.isfinite(d1).mean()),
            reviewed_support_retained=float((union&np.isfinite(d1)).sum()/max(union.sum(),1))))
    write(destination/'world.json',world);write(destination/'hierarchy.json',inventory)
    write(destination/'build_report.json',dict(policy=POLICY,views=audit,coverage=coverage,
        accepted_masks=len(catalog['selected']),mask_partitions=sum(len(x['regions']) for x in inventory),
        primary_view=primary,old_objects_unchanged=True,confidence_filter=False,salience_filter=False,
        object_count_quota=None,duplicate_depth_sheets=False,world_reset=False,
        unobserved_completion=False,physical_identity_count=None))
    return world


def render_world(world,poses,path):
    from .render import sized_renderer,reference_frame,encoder,finish
    from world_harness.spatial_reference import layers_at
    path=Path(path)
    renderer=sized_renderer(world,path.parent/(path.stem+'_cache'),672,384)
    writer=encoder(path,1344,768,24,gray=True)
    try:
        for index,pose in enumerate(poses):
            layers_at(renderer,0);frame=reference_frame(renderer,np.asarray(pose),(1344,768));writer.stdin.write(frame.tobytes())
            if index in (0,30,61,92,123):Image.fromarray(frame).save(path.parent/f'{path.stem}_{index:03d}.png')
    finally:finish(writer)


def compare(paths, labels, output):
    import av
    from .render import encoder,finish
    from world_harness.video_color import frame_image,ACCURATE
    streams=[av.open(str(p)) for p in paths];frames=[iter(s.decode(video=0)) for s in streams]
    output=Path(output);writer=encoder(output,672*len(paths),416,24);count=0;stills=[]
    try:
        while True:
            batch=[next(s,None) for s in frames]
            if all(f is None for f in batch):break
            if any(f is None for f in batch):raise ValueError('Reference lengths differ')
            panel=np.full((416,672*len(paths),3),255,np.uint8)
            for j,frame in enumerate(batch):
                panel[32:,j*672:(j+1)*672]=cv2.resize(np.asarray(frame_image(frame,ACCURATE)),(672,384))
                cv2.putText(panel,labels[j],(j*672+8,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
            writer.stdin.write(panel.tobytes())
            if count in (0,30,61,92,123):stills.append(panel)
            count+=1
    finally:
        finish(writer)
        for s in streams:s.close()
    Image.fromarray(np.concatenate(stills)).save(output.with_suffix('.jpg'))
    write(output.with_suffix('.json'),dict(frames=count,sha256=sha(output),new_video_model_calls=0,
        sources=[dict(path=str(p),sha256=sha(p)) for p in paths],actual_conditioning=False))


def execute(source, baseline, output, number=1):
    from .mask_first import verify_catalog
    source=Path(source).resolve();baseline=Path(baseline).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    completed=read(source/'rounds'/f't{number:03d}'/'complete.json')
    attempt=next(p for p in Path(completed['execution']).parents if p.parent.name=='attempts')
    policy=read(attempt/'agent_plan/request.json')['context']['policy']
    binding=read(attempt/'agent_plan/mask_catalog_binding.json')
    if sha(binding['path'])!=binding['sha256']:raise ValueError('Mask catalog changed')
    catalog=verify_catalog(binding['path']);evidence=Path(completed['observation_path'])
    parent=SceneStore(source/'scene').snapshot(completed['parent']);before=parent['world']
    next_plan=read(source/f't{number+1:03d}/plan.json');base_plan=read(baseline/f't{number+1:03d}/plan.json')
    for field in ('cameras','reference_intrinsic','initial_sha256'):
        if next_plan[field]!=base_plan[field]:raise ValueError('Comparison differs in '+field)
    request=dict(policy=POLICY,source=str(source),baseline=str(baseline),round=number,
        parent_revision=completed['parent'],catalog=binding,geometry_sha256=sha(evidence/'joint_geometry.npz'),
        next_camera_sha256=fingerprint(next_plan['cameras']),candidate_only=True,new_video_model_calls=0)
    if (output/'request.json').exists() and read(output/'request.json')!=request:raise ValueError('Frozen extreme trial changed')
    write(output/'request.json',request)
    def stage(name):write(output/'progress.json',dict(stage=name,at=time.time()));print(name,flush=True)
    from .workflow import source_paths
    sources={str(p.relative_to(PROJECT)):sha(p) for p in source_paths()}
    if (output/'sources.json').exists() and read(output/'sources.json')!=sources:raise ValueError('Extreme harness source changed')
    write(output/'sources.json',sources)
    stage('build_all_observed_support')
    if (output/'draft/world.json').exists():world=read(output/'draft/world.json');verify_world(world)
    else:world=build(before,joint(evidence),policy,evidence,catalog,output/'draft')
    stage('render_dense_reference')
    path=output/'reference.mp4'
    if not (output/'render.json').exists():
        render_world(world,next_plan['cameras'],path)
        write(output/'render.json',dict(world_sha256=fingerprint(world),cameras_sha256=fingerprint(next_plan['cameras']),sha256=sha(path)))
    stage('comparison')
    if not (output/'comparison.json').exists():
        compare([baseline/f't{number+1:03d}/input/reference.mp4',path],
            ['PREVIOUS REFERENCE','EXTREME COVERAGE | LAYERED OBSERVED SCENE'],output/'comparison.mp4')
    # Show the actually observed endpoint as well as the later path, so future
    # unknown space cannot conceal whether the visible scene has become fuller.
    initial=Image.open(source/f't{number:03d}/last.png').convert('RGB').resize((672,384))
    draft=Image.open(output/'reference_000.png').convert('RGB').resize((672,384))
    panel=Image.new('RGB',(1344,384),'white');panel.paste(initial,(0,0));panel.paste(draft,(672,0));panel.save(output/'observed_tail_reference.jpg')
    final=dict(stage='complete',reference=str(path),comparison=str(output/'comparison.mp4'),
        report=read(output/'draft/build_report.json'),cameras_identical=True,source_world_unchanged=True,
        candidate_only=True,new_video_model_calls=0,general_method_validated=False)
    write(output/'complete.json',final);stage('complete');return final


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True)
    p.add_argument('--baseline',required=True);p.add_argument('--output',required=True)
    p.add_argument('--round',type=int,default=1);p.add_argument('--execute',action='store_true')
    a=p.parse_args();output=Path(a.output).resolve();output.mkdir(parents=True,exist_ok=True)
    if a.execute:
        try:execute(a.source,a.baseline,output,a.round)
        except Exception as error:write(output/'failure.json',dict(error=str(error),at=time.time()));raise
    else:
        if (output/'launch.json').exists():
            old=read(output/'launch.json');proc=Path('/proc')/str(old['pid'])/'cmdline'
            if proc.exists() and b'scene_harness.extreme_reference' in proc.read_bytes():print(old);return
        argv=[str(PROJECT/'.venv-h3-vllm/bin/python'),'-u','-m','scene_harness.extreme_reference',
            '--source',str(Path(a.source).resolve()),'--baseline',str(Path(a.baseline).resolve()),
            '--output',str(output),'--round',str(a.round),'--execute']
        env=dict(os.environ,PYTHONPATH=str(PROJECT/'scripts'),OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with (output/'run.log').open('a') as log:
            child=subprocess.Popen(argv,env=env,cwd=PROJECT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        record=dict(pid=child.pid,argv=argv,at=time.time());write(output/'launch.json',record);print(record)


if __name__=='__main__':main()
