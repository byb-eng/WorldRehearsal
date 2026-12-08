"""Fit incoming observations to a frozen world; never change reference cameras.

PnP optimizes only current observation poses against frozen 3D anchors. Depth
scale is fitted on training anchor pixels. Held-out pixels and current-view
cross projections gate the result. Source VGGT outputs stay immutable.
"""
from pathlib import Path
import itertools
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from world_harness.core import read,write,sha,fingerprint,freeze_copy
from world_harness.fixed_world_localization import localize
from .evidence import joint

VERSION='frozen_world_observation_fit_v1'


def pair_check(a,b,features,depths,cameras,k):
    """Unused cross-view feature correspondences check the fitted geometry."""
    sa,da=features[a];sb,db=features[b]
    result=dict(views=[a,b],accepted=False)
    if da is None or db is None or min(len(da),len(db))<2:return dict(result,reason='no_features')
    matcher=cv2.BFMatcher()
    forward={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(da,db,k=2) if m.distance<.7*n.distance}
    backward={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(db,da,k=2) if m.distance<.7*n.distance}
    pairs=[(i,j) for i,j in forward.items() if backward.get(j)==i]
    if not pairs:return dict(result,reason='no_mutual_matches')
    uv=[np.array([sa[i] for i,j in pairs]),np.array([sb[j] for i,j in pairs])]
    h,w=depths.shape[1:];valid=np.ones(len(pairs),bool);zz=[]
    for view,xy in zip((a,b),uv):
        xy=np.rint(xy).astype(int);inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        z=depths[view,np.clip(xy[:,1],0,h-1),np.clip(xy[:,0],0,w-1)]
        valid &= inside&np.isfinite(z)&(z>0);zz.append(z)
    if valid.sum()<12:return dict(result,matches=int(valid.sum()),reason='insufficient_pair_support')
    supported=np.ones(valid.sum(),bool);errors=[];depth_errors=[]
    for src,dst,xy,other,z,z_other in ((a,b,uv[0],uv[1],zz[0],zz[1]),(b,a,uv[1],uv[0],zz[1],zz[0])):
        xyz=(np.c_[xy[valid],np.ones(valid.sum())]@np.linalg.inv(k).T)*z[valid,None]
        xyz=xyz@cameras[src,:3,:3].T+cameras[src,:3,3]
        local=(xyz-cameras[dst,:3,3])@cameras[dst,:3,:3];q=local@k.T
        error=np.linalg.norm(q[:,:2]/np.maximum(q[:,2:],1e-9)-other[valid],axis=1)
        relative=np.abs(local[:,2]-z_other[valid])/np.maximum(z_other[valid],1e-9)
        supported &= (local[:,2]>0)&(error<=4.)&(relative<=.05)
        errors.append(error);depth_errors.append(relative)
    fraction=float(supported.mean())
    return dict(result,accepted=fraction>=.6,matches=int(valid.sum()),supported_fraction=fraction,
        median_pixels=float(np.median(errors)),median_relative_depth=float(np.median(depth_errors)),
        reason='bidirectional_cross_projection',pixel_threshold=4.,depth_relative_threshold=.05)


def connected_views(views,pairs,minimum=2):
    """Only a mutually supported component may supply new geometry."""
    remaining=set(views);components=[]
    edges={i:set() for i in remaining}
    for row in pairs:
        if row['accepted']:
            a,b=row['views'];edges[a].add(b);edges[b].add(a)
    while remaining:
        found={min(remaining)};todo=list(found)
        while todo:
            for nxt in edges[todo.pop()]-found:found.add(nxt);todo.append(nxt)
        remaining-=found;components.append(sorted(found))
    components.sort(key=lambda c:(-len(c),c))
    return components[0] if components and len(components[0])>=minimum else []


def verify(out,world=None):
    out=Path(out);report=read(out/'adaptation.json')
    if report.get('method')!=VERSION:raise ValueError('Unknown geometry adaptation')
    if world is not None and report['parent_world_sha256']!=fingerprint(world):raise ValueError('Adaptation belongs to another world')
    for item in report['sources']:
        if sha(item['path'])!=item['sha256']:raise ValueError('Geometry adaptation source changed')
    for name,digest in report['outputs'].items():
        if sha(out/name)!=digest:raise ValueError('Adapted observation changed')
    return report


def extend_overlap(features,raw_depth,depth,cameras,intrinsic,k,rows,trusted):
    """Localize new views through this window's already anchored observations.

    Only missing anchor support may take this fallback; contradictory direct
    localization is not bypassed. Source observations and old world stay fixed.
    """
    roots=set(trusted);accepted=set(trusted);attempts=[]
    if not roots:return trusted,attempts
    eligible={r['view'] for r in rows if not r['accepted'] and r.get('reason') in
        ('insufficient_anchors','insufficient_frozen_world_overlap','insufficient_pnp_consensus')}
    # A failed RANSAC consensus is not a reliable conflicting camera. Retry
    # through a better-overlapping, anchored image with fresh held-out checks.
    # A good training fit that fails held-out pixels remains excluded.
    eligible.update(r['view'] for r in rows if not r['accepted']
        and r.get('train_supported_fraction',1.)<.6)
    by_view={r['view']:r for r in rows};matcher=cv2.BFMatcher();h,w=depth.shape[1:]
    lineage={i:[i] for i in roots}
    while eligible:
        progress=False
        for target in sorted(eligible):
            uv_target,td=features[target]
            if td is None or len(td)<2:continue
            for source in sorted(accepted,key=lambda i:(abs(i-target),i)):
                uv_source,sd=features[source]
                if sd is None or len(sd)<2:continue
                forward={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(sd,td,k=2) if m.distance<.7*n.distance}
                backward={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(td,sd,k=2) if m.distance<.7*n.distance}
                pairs=[(i,j) for i,j in forward.items() if backward.get(j)==i]
                if len(pairs)<18:continue
                uv=np.array([uv_source[i] for i,j in pairs]);pixels=np.array([uv_target[j] for i,j in pairs])
                x,y=np.rint(uv).astype(int).T;px,py=np.rint(pixels).astype(int).T
                valid=(x>=0)&(x<w)&(y>=0)&(y<h)&(px>=0)&(px<w)&(py>=0)&(py<h)
                uv=uv[valid];pixels=pixels[valid];x=x[valid];y=y[valid];px=px[valid];py=py[valid]
                z=depth[source,y,x];predicted=raw_depth[target,py,px]
                valid=np.isfinite(z)&(z>0)&np.isfinite(predicted)&(predicted>0)
                uv=uv[valid];pixels=pixels[valid];z=z[valid];predicted=predicted[valid]
                _,unique=np.unique(np.rint(pixels/2).astype(int),axis=0,return_index=True)
                uv=uv[unique];pixels=pixels[unique];z=z[unique];predicted=predicted[unique]
                xyz=(np.c_[uv,np.ones(len(uv))]@np.linalg.inv(k).T)*z[:,None]
                xyz=xyz@cameras[source,:3,:3].T+cameras[source,:3,3]
                bins=np.rint(pixels/2).astype(int)*2;heldout=((bins[:,0]//24)+3*(bins[:,1]//24))%4==0
                value=localize(xyz,pixels,k,heldout,predicted_depth=predicted)
                fit=value[0] if isinstance(value,tuple) else value
                diagnostic=dict(view=target,source_view=source,fit=fit)
                if fit['accepted']:
                    trial_cameras=cameras.copy();trial_depth=depth.copy()
                    trial_cameras[target]=fit['observed_camera'];trial_depth[target]=raw_depth[target]*fit['depth_scale']
                    check=pair_check(source,target,features,trial_depth,trial_cameras,k)
                    diagnostic['cross_projection']=check
                    if check['accepted']:
                        cameras[target]=trial_cameras[target];depth[target]=trial_depth[target];intrinsic[target]=k
                        original=dict(by_view[target]);by_view[target].clear()
                        lineage[target]=lineage[source]+[target]
                        by_view[target].update(fit,view=target,localization_route='anchored_current_window_overlap',
                            anchor_chain=lineage[target],direct_localization=original,
                            selected_anchor_ids=['current_view_'+str(source)],cross_projection=check)
                        accepted.add(target);eligible.remove(target);progress=True
                        attempts.append(diagnostic);break
                attempts.append(diagnostic)
        if not progress:break
    return sorted(accepted),attempts


def run(world,source,previous_windows,destination,policy=None):
    from .world_anchor import correspondences
    source=Path(source).resolve();destination=Path(destination).resolve()
    sources=[dict(path=str(source/name),sha256=sha(source/name)) for name in
             ('request.json','views.json','joint_geometry.npz','alignment.json')]
    for previous in previous_windows:
        for name in ('views.json','joint_geometry.npz','alignment.json'):
            path=Path(previous)/name;sources.append(dict(path=str(path.resolve()),sha256=sha(path)))
    implementation={p.name:sha(p) for p in
                   (Path(__file__),Path(__file__).with_name('world_anchor.py'),Path(localize.__code__.co_filename))}
    coarse_single=bool(policy and policy.get('allow_single_view') and policy.get('publication_standard')=='coarse_reference')
    identity=dict(method=VERSION,parent_world_sha256=fingerprint(world),sources=sources,implementation=implementation,
        allow_localized_single_view=coarse_single)
    out=destination/fingerprint(identity)[:20]
    if (out/'adaptation.json').exists():verify(out,world);return out
    out.mkdir(parents=True,exist_ok=True)
    data,alignment,k,matches,history,features=correspondences(world,source,previous_windows,out/'anchors',fixed_bootstrap=True)
    arrays={key:data[key].copy() for key in data.files};depth=arrays['depth']*alignment['scale']
    cameras=np.asarray(alignment['cameras']).copy();intrinsic=arrays['intrinsic'].copy();rows=[];localized=[]
    for row in matches:
        i=row['view']
        if 'xyz' not in row:rows.append(dict(row,accepted=False));continue
        value=localize(row['xyz'],row['pixels'],k,row['heldout'],predicted_depth=row['predicted'])
        fit=value[0] if isinstance(value,tuple) else value
        result=dict(fit,view=i,selected_anchor_ids=row['selected_anchor_ids'])
        if fit.get('observed_camera'):
            pose=np.asarray(fit['observed_camera'])
            result['initial_rotation_residual_degrees']=float(np.degrees(Rotation.from_matrix(pose[:3,:3].T@cameras[i,:3,:3]).magnitude()))
            result['initial_translation_residual_depth_fraction']=float(np.linalg.norm(pose[:3,3]-cameras[i,:3,3])/alignment['scene_depth'])
        if fit['accepted']:
            cameras[i]=pose;depth[i]=data['depth'][i]*fit['depth_scale'];intrinsic[i]=k;localized.append(i)
        rows.append(result)
    # Restore shared observations BEFORE overlap propagation, so a new view can
    # connect through the previous tail even when it sees little old proxy.
    anchors=[]
    if previous_windows:
        from .evidence import shared_anchor_indices
        for i,(previous,j) in shared_anchor_indices(source,previous_windows).items():
            old=joint(previous);prior=read(previous/'alignment.json')
            cameras[i]=np.asarray(prior['cameras'][j]);depth[i]=old['depth'][j]*prior['scale'];intrinsic[i]=old['intrinsic'][j]
            if j in prior.get('trusted_views',range(len(old['depth']))):anchors.append(i)
    else:
        cameras[0]=np.eye(4);intrinsic[0]=k;anchors=[0]
    pairs=[pair_check(a,b,features,depth,cameras,k) for a,b in itertools.combinations(localized,2)]
    trusted=connected_views(localized,pairs,minimum=1 if coarse_single else 2)
    seeds=sorted(set(trusted+anchors)) if previous_windows else trusted
    extended,overlap_attempts=extend_overlap(features,data['depth'],depth,cameras,intrinsic,k,rows,seeds)
    pairs=[pair_check(a,b,features,depth,cameras,k) for a,b in itertools.combinations(extended,2)]
    connected=connected_views(extended,pairs,minimum=1 if coarse_single else 2)
    trusted=sorted(set(connected)-set(anchors))
    # Source-view coarse validation already allows one independently localized
    # image. Do not erase that valid anchor just because no second current image
    # passed an unrelated multiview gate.
    if coarse_single:trusted=sorted(set(trusted)|set(localized))
    arrays.update(depth=depth,intrinsic=intrinsic,w2c=np.linalg.inv(cameras)[:,:3])
    np.savez_compressed(out/'joint_geometry.npz',**arrays)
    for name in ('request.json','views.json'):freeze_copy(source/name,out/name)
    accepted=len(trusted)>=(1 if coarse_single else 2)
    adapted=dict(alignment,accepted=accepted,cameras=cameras.tolist(),scale=1.,trusted_views=sorted(anchors+trusted),
        current_trusted_views=trusted,excluded_current_views=sorted(set(range(1,6))-set(trusted)),
        geometry_sha256=sha(out/'joint_geometry.npz'),source_alignment_sha256=sha(source/'alignment.json'),
        reason='current observations fitted to frozen-world anchors; reference trajectory is untouched',
        method=VERSION,reference_cameras_optimized=False,old_geometry_optimized=False,
        validation_scope='held-out anchor pixels plus cross-view projections; not independent 3D ground truth')
    write(out/'alignment.json',adapted)
    write(out/'complete.json',dict(geometry_sha256=sha(out/'joint_geometry.npz'),views_sha256=sha(out/'views.json'),
        new_vggt_calls=0,source_geometry_sha256=sha(source/'joint_geometry.npz'),method=VERSION))
    report=dict(identity,accepted=accepted,views=rows,pairs=pairs,trusted_views=trusted,
        overlap_localization_attempts=overlap_attempts,
        overlap_validation_scope='same-window correlated evidence with held-out target pixels; not independent ground truth',
        excluded_views=adapted['excluded_current_views'],historical_sources=history,
        fixed_reference_intrinsic=world['intrinsics'],reference_cameras_optimized=False,
        old_geometry_optimized=False,old_cameras_optimized=False,observation_poses_fitted=True,
        geometry_sha256=sha(out/'joint_geometry.npz'),alignment_sha256=sha(out/'alignment.json'),
        outputs={name:sha(out/name) for name in ('joint_geometry.npz','alignment.json','complete.json','request.json','views.json')},
        failure_action='Retain world and reference trajectory; defer only unsupported observations.',
        general_method_validated=False)
    write(out/'adaptation.json',report);return out


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--world',required=True);p.add_argument('--source',required=True)
    p.add_argument('--previous',nargs='*',default=[]);p.add_argument('--output',required=True);a=p.parse_args()
    out=run(read(a.world),a.source,a.previous,a.output)
    r=verify(out);print(out,flush=True);print({k:r[k] for k in ('accepted','trusted_views','excluded_views')},flush=True)
