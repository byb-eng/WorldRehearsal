"""Check incoming cameras against the frozen world, reusing legacy PnP.

This audit never moves old geometry, changes its lens, or overwrites measured
poses. A disagreement blocks geometry publication and requests localization
repair; it is not silently absorbed by rebuilding the world.
"""
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from world_harness.core import read,write,sha,fingerprint
from world_harness.visible_geometry import SurfaceRaster
from world_harness.fixed_world_localization import localize
from .evidence import joint


def correspondences(world,out,previous_windows,destination, *, fixed_bootstrap=False):
    out=Path(out);destination=Path(destination);data=joint(out);a=read(out/'alignment.json')
    images=read(out/'views.json')['images'];cams=np.asarray(a['cameras']);shape=data['depth'].shape[1:]
    transform=data['source_to_processed'];k=transform@np.asarray(world['intrinsics'])
    sift=cv2.SIFT_create(nfeatures=4000);features=[]
    for row in images:
        if sha(row['path'])!=row['sha256']:raise ValueError('Localization image changed')
        points,desc=sift.detectAndCompute(cv2.imread(row['path'],0),None)
        xy=np.array([p.pt for p in points]).reshape(-1,2);uv=np.c_[xy,np.ones(len(xy))]@transform.T
        features.append((uv[:,:2]/uv[:,2:],desc))
    anchor_cameras={0:np.eye(4) if fixed_bootstrap and not previous_windows else cams[0]}
    if previous_windows and len(images)>6:
        from .evidence import shared_anchor_indices
        anchor_cameras={}
        for i,(window,j) in shared_anchor_indices(out,previous_windows).items():
            previous=read(window/'alignment.json')
            if not fixed_bootstrap or j in previous.get('trusted_views',range(len(previous['cameras']))):
                anchor_cameras[i]=np.asarray(previous['cameras'])[j]
    raster=SurfaceRaster(destination/'cache');anchors=[]
    for i,camera in anchor_cameras.items():
        z,_,_=raster.world(world,k,shape,camera);anchors.append((str(i),camera,z,features[i]))
    # Include long-term memory, not only the last segment. A fixed temporal
    # budget retains the initial window when the camera returns much later.
    historical_sources=[]
    if previous_windows:
        chosen=np.unique(np.linspace(0,len(previous_windows)-1,min(4,len(previous_windows))).astype(int))
        seen={images[i]['sha256'] for i in anchor_cameras}
        for index in chosen:
            window=Path(previous_windows[index]);history=read(window/'views.json')['images']
            old_cameras=np.asarray(read(window/'alignment.json')['cameras'])
            for i in (1,5):
                if fixed_bootstrap and i not in read(window/'alignment.json').get('trusted_views',range(len(old_cameras))):continue
                row=history[i]
                if row['sha256'] in seen:continue
                if sha(row['path'])!=row['sha256']:raise ValueError('Historical anchor image changed')
                seen.add(row['sha256']);points,desc=sift.detectAndCompute(cv2.imread(row['path'],0),None)
                xy=np.array([p.pt for p in points]).reshape(-1,2);uv=np.c_[xy,np.ones(len(xy))]@transform.T
                feature=(uv[:,:2]/uv[:,2:],desc);camera=old_cameras[i]
                z,_,_=raster.world(world,k,shape,camera);key=f'{window.name}:{i}'
                anchors.append((key,camera,z,feature));historical_sources.append(dict(key=key,image_sha256=row['sha256']))
    matcher=cv2.BFMatcher();rows=[]
    for i in range(1,min(6,len(images))):
        target,td=features[i];chunks=[]
        for j,camera,depth,feature in anchors:
            source,sd=feature
            if sd is None or td is None or min(len(sd),len(td))<2:continue
            forward={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(sd,td,k=2) if m.distance<.7*n.distance}
            backward={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(td,sd,k=2) if m.distance<.7*n.distance}
            pairs=[(x,y) for x,y in forward.items() if backward.get(y)==x]
            if not pairs:continue
            uv=np.array([source[x] for x,y in pairs]);pixels=np.array([target[y] for x,y in pairs])
            x,y=np.rint(uv).astype(int).T;px,py=np.rint(pixels).astype(int).T;h,w=shape
            valid=(x>=0)&(x<w)&(y>=0)&(y<h)&(px>=0)&(px<w)&(py>=0)&(py<h)
            uv=uv[valid];pixels=pixels[valid];x=x[valid];y=y[valid];px=px[valid];py=py[valid]
            predicted=data['depth'][i,py,px];valid=np.isfinite(depth[y,x])&np.isfinite(predicted)&(predicted>0)
            xyz=(np.c_[uv[valid],np.ones(valid.sum())]@np.linalg.inv(k).T)*depth[y[valid],x[valid],None]
            xyz=xyz@camera[:3,:3].T+camera[:3,3];chunks.append((xyz,pixels[valid],predicted[valid],j))
        if not chunks:rows.append(dict(view=i,reason='insufficient_frozen_world_overlap'));continue
        chunks=sorted(chunks,key=lambda chunk:(-len(chunk[0]),chunk[3]))[:2]
        source_keys=[chunk[3] for chunk in chunks]
        xyz,pixels,predicted=[np.concatenate([v[j] for v in chunks]) for j in range(3)]
        # A target feature cannot appear in both training and held-out matches.
        _,unique=np.unique(np.rint(pixels/2).astype(int),axis=0,return_index=True)
        xyz=xyz[unique];pixels=pixels[unique];predicted=predicted[unique]
        bins=np.rint(pixels/2).astype(int)*2;heldout=((bins[:,0]//24)+3*(bins[:,1]//24))%4==0
        rows.append(dict(view=i,xyz=xyz,pixels=pixels,predicted=predicted,heldout=heldout,selected_anchor_ids=source_keys))
    return data,a,k,rows,historical_sources,features


def run(world,out,previous_windows,destination):
    out=Path(out);destination=Path(destination)
    if (out/"adaptation.json").exists():
        from .adaptation import verify
        result=verify(out,world);write(destination/"report.json",result);return result
    data,a,k,matches,historical_sources,_=correspondences(world,out,previous_windows,destination)
    cams=np.asarray(a["cameras"]);rows=[]
    for row in matches:
        i=row["view"]
        if "xyz" not in row:
            rows.append(dict(row,accepted=False));continue
        xyz,pixels,predicted,heldout=[row[key] for key in ("xyz","pixels","predicted","heldout")]
        source_keys=row["selected_anchor_ids"]
        value=localize(xyz,pixels,k,heldout,predicted_depth=predicted)
        result=value[0] if isinstance(value,tuple) else value
        if result.get('observed_camera'):
            observed=np.asarray(result['observed_camera'])
            angle=float(Rotation.from_matrix(observed[:3,:3].T@cams[i,:3,:3]).magnitude()*180/np.pi)
            distance=float(np.linalg.norm(observed[:3,3]-cams[i,:3,3])/a['scene_depth'])
            result.update(window_pose_angle_difference_degrees=angle,window_pose_translation_depth_fraction=distance,
                          window_pose_consistent=angle<=1. and distance<=.01)
            result['accepted']=bool(result['accepted'] and result['window_pose_consistent'])
        rows.append(dict(result,view=i,selected_anchor_ids=source_keys))
    report=dict(accepted=all(r['accepted'] for r in rows),views=rows,parent_world_sha256=fingerprint(world),
        geometry_sha256=sha(out/'joint_geometry.npz'),alignment_sha256=sha(out/'alignment.json'),
        fixed_reference_intrinsic=world['intrinsics'],old_geometry_optimized=False,old_cameras_optimized=False,
        historical_sources=historical_sources,
        localizer_sha256=sha(Path(localize.__code__.co_filename)),
        failure_action='Keep persistent world; repair localization before editing. Do not reset world or lens.')
    write(destination/'report.json',report);return report
