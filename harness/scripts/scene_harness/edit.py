"""Generic region edits: robust plane proxy or observed depth mesh, never case rules.

The agent supplies image-space support and protected openings after inspecting
the whole scene. Numerical fitting determines coordinates. Unknown depth affects
fit weight, not the semantic region footprint. All edits remain drafts.
"""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from world_harness.core import read, write, sha, fingerprint
from world_harness.scene import mesh
from world_harness.append_only_space import validate_mesh
from .evidence import joint, cloud


def polygon_mask(polygons, shape):
    h,w=shape; result=np.zeros((h,w),np.uint8)
    for polygon in polygons:
        p=np.asarray(polygon,float)
        if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError('Support polygons must use normalized image coordinates')
        cv2.fillPoly(result,[np.rint(p*[w-1,h-1]).astype(np.int32)],1)
    return result.astype(bool)


def masks_for(operation, count, shape):
    masks={}
    for row in operation['support']:
        i=row['view']
        if type(i) is not int or not 0<=i<count or i in masks:
            raise ValueError('Invalid or repeated support view')
        masks[i]=polygon_mask(row['polygons'],shape)&~polygon_mask(row.get('openings',[]),shape)
    return masks


def split_views(masks, policy):
    """Fixed fallback for late-revealed regions; never require an invisible early view."""
    available=sorted(i for i in masks if 1<=i<=len(policy['frames']))
    if available and policy.get('allow_single_view') and policy.get('publication_standard')=='coarse_reference':
        # A coarse proxy should use its best/fullest observation, not withhold it.
        # Quality checks are explicitly source-view checks in this mode.
        return available,[]
    validation=[i for i in policy['validation_views'] if i in available]
    if not validation and len(available)>=2:
        validation=[available[len(available)//2]]
    fitting=[i for i in available if i not in validation]
    if not fitting or not validation:
        raise ValueError('Region needs at least two current views for fitting and validation')
    return fitting,validation


def region_masks(operation, out, data):
    alignment=read(Path(out)/'alignment.json')
    if 'current_trusted_views' in alignment:
        unsupported={row['view'] for row in operation['support']}-set(alignment['current_trusted_views'])
        if unsupported:raise ValueError('Edit uses unsupported observation views: '+str(sorted(unsupported)))
    if operation['representation']=='depth_surface':
        from .surface_masks import load
        return load(operation,out,data)
    return masks_for(operation,len(data['depth']),data['depth'].shape[1:])


def plane_fit(points, weights, threshold):
    if len(points)<30:raise ValueError('Insufficient region evidence')
    rng=np.random.default_rng(0);best=None;score=-1
    for _ in range(96):
        sample=points[rng.choice(len(points),3,replace=False)]
        normal=np.cross(sample[1]-sample[0],sample[2]-sample[0]);length=np.linalg.norm(normal)
        if length<1e-10:continue
        normal/=length;good=np.abs((points-sample[0])@normal)<threshold
        value=weights[good].sum()
        if value>score:best=good;score=value
    if best is None or best.sum()<30:raise ValueError('No coherent planar support')
    robust=best.astype(float)
    for _ in range(5):
        ww=weights*robust; centre=np.sum(points*ww[:,None],axis=0)/ww.sum()
        _,_,vt=np.linalg.svd((points-centre)*np.sqrt(ww[:,None]),full_matrices=False)
        normal=vt[-1];error=np.abs((points-centre)@normal)
        robust=np.minimum(1,threshold/np.maximum(error,1e-9))
    fraction=float(np.average(error<threshold,weights=weights))
    if fraction<.6:raise ValueError('Region is not explained by a plane; use mesh or split it')
    return centre,vt[:2],normal,dict(inlier_weight_fraction=fraction,median_residual=float(np.median(error)))


def orient(xyz, faces, camera):
    faces=faces.copy();tri=xyz[faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    reverse=np.sum(normal*(camera[:3,3]-tri.mean(1)),axis=1)<0
    faces[reverse]=faces[reverse][:,[0,2,1]]
    return faces


def project_mask(xyz, mask, intrinsic, camera):
    local=(xyz-camera[:3,3])@camera[:3,:3]; q=local@intrinsic.T
    uv=q[:,:2]/np.maximum(q[:,2:],1e-10);h,w=mask.shape
    valid=(local[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1)
    xy=np.rint(np.where(valid[:,None],uv,0)).astype(int)
    return valid&mask[xy[:,1],xy[:,0]],local[:,2]


def fit(operation, out, policy, destination, prior_points=None,world=None):
    from .placement import cameras,masks_for_fit,primary_view
    data=joint(out); alignment=read(Path(out)/'alignment.json');cams=cameras(out,policy)
    masks=masks_for_fit(region_masks(operation,out,data),policy);scene_depth=alignment['scene_depth']
    fit_views,validation_views=split_views(masks,policy)
    tolerance=policy['plane_relative_tolerance']*scene_depth
    clouds=[];weights=[]
    for i in fit_views:
        depth=data['depth'][i]*alignment['scale']; xyz=cloud(depth,data['intrinsic'][i],cams[i])
        valid=masks[i]&np.isfinite(depth)&(depth>0)&np.isfinite(data['confidence'][i])
        pts=xyz[valid];conf=np.maximum(data['confidence'][i][valid],0)
        step=max(1,len(pts)//6000);clouds.append(pts[::step]);weights.append(conf[::step]/max(float(np.percentile(conf,95)),1e-6))
    points=np.concatenate(clouds);weight=np.clip(np.concatenate(weights),.02,1)
    mode=operation['representation'];destination=Path(destination)
    if mode=='plane':
        centre,basis,normal,diagnostic=plane_fit(points,weight,tolerance)
        if prior_points is not None and len(prior_points):
            prior_points=np.asarray(prior_points)
            in_scope=np.zeros(len(prior_points),bool)
            for i,mask in masks.items():
                in_scope|=project_mask(prior_points,mask,data['intrinsic'][i],cams[i])[0]
            offsets=(prior_points-centre)@normal
            reliable=in_scope & (np.abs(offsets)<=2*tolerance)
            if reliable.sum()>=30:
                adjustment=float(np.median(offsets[reliable]))
                centre=centre+normal*adjustment
                diagnostic.update(boundary_anchor_points=int(reliable.sum()),
                    plane_offset_adjustment=adjustment,
                    boundary_policy='Preserve robust existing-region position; incoming evidence estimates orientation.')
        # Project explicitly selected outlines to the fitted plane. Confidence
        # holes do not erase it; protected openings remain excluded in all views.
        outlines=[]
        for row in operation['support']:
            i=row['view']
            if i not in fit_views:continue
            h,w=masks[i].shape
            for poly in row['polygons']:
                pixels=np.c_[np.asarray(poly)*[w-1,h-1],np.ones(len(poly))]
                rays=pixels@np.linalg.inv(data['intrinsic'][i]).T@cams[i,:3,:3].T
                denom=rays@normal
                if (np.abs(denom)<1e-5).any():raise ValueError('Plane outline has grazing rays')
                t=((centre-cams[i,:3,3])@normal)/denom
                if (t<=0).any():raise ValueError('Plane outline behind camera')
                outlines.append((cams[i,:3,3]+rays*t[:,None]-centre)@basis.T)
        uv=np.concatenate(outlines);lo=uv.min(0);hi=uv.max(0)
        if (hi<=lo).any():raise ValueError('Degenerate region extent')
        resolution=policy['plane_grid_resolution'];pitch=float(max(hi-lo)/(resolution-1))
        nx,ny=np.maximum(2,np.ceil((hi-lo)/pitch).astype(int)+1)
        yy,xx=np.indices((ny,nx));coords=np.c_[xx.ravel()*pitch+lo[0],yy.ravel()*pitch+lo[1]]
        xyz=centre+coords@basis
        visible=np.zeros(len(xyz),bool);blocked=np.zeros(len(xyz),bool)
        for row in operation['support']:
            i=row['view']
            if i not in fit_views:continue
            supported,_=project_mask(xyz,masks[i],data['intrinsic'][i],cams[i]);visible|=supported
            hole=polygon_mask(row.get('openings',[]),masks[i].shape)
            blocked|=project_mask(xyz,hole,data['intrinsic'][i],cams[i])[0]
        ids=np.arange(len(xyz)).reshape(ny,nx);a=ids[:-1,:-1];b=ids[:-1,1:];c=ids[1:,:-1];d=ids[1:,1:]
        faces=np.concatenate([np.stack([a,c,b],-1).reshape(-1,3),np.stack([b,c,d],-1).reshape(-1,3)])
        faces=faces[(visible[faces]&~blocked[faces]).all(1)]
        faces=orient(xyz,faces,cams[fit_views[0]])
        diagnostic.update(representation='plane',synthetic_structure_completion=True,
            centre=centre.tolist(),normal=normal.tolist(),pitch=pitch,
            footprint='union of agent-selected fit-view polygons, excluding explicit openings')
    elif mode=='depth_surface':
        from .surfaces import build
        views=[dict(view=i,depth=data['depth'][i]*alignment['scale'],mask=masks[i],
                    intrinsic=data['intrinsic'][i],camera=cams[i],confidence=data['confidence'][i])
               for i in fit_views]
        primary=primary_view({i:masks[i] for i in fit_views},policy) if policy.get('_placement') else None
        depth_fit=None
        if primary is not None and world is not None:
            from .placement import visible_depth
            views,depth_fit=visible_depth(views,primary,world,policy,destination.parent/'visibility_cache')
        xyz,faces,details,face_sources=build(views,destination.parent/'surface_cache',policy['depth_relative_tolerance'],primary=primary)
        diagnostic=dict(representation=mode,surface=details,synthetic_structure_completion=False)
        if depth_fit is not None:diagnostic['fixed_ray_visibility_fit']=depth_fit
    elif mode=='mesh':
        # Fuse complementary views rather than stacking independent depth sheets.
        # This numerical routine has no object/category-specific assumptions.
        from .fusion import fuse
        views=[dict(depth=data['depth'][i]*alignment['scale'],mask=masks[i],
                    intrinsic=data['intrinsic'][i],camera=cams[i],confidence=data['confidence'][i])
               for i in fit_views]
        xyz,faces,fusion=fuse(views,voxel_size=scene_depth*.003)
        diagnostic=dict(representation='mesh',fusion=fusion,synthetic_structure_completion=False,
                        limitation='bounded multiview depth fusion; unobserved space remains unknown')
    else:raise ValueError('Unknown region representation')
    if not len(faces):raise ValueError('Empty region candidate')
    used=np.unique(faces);remap=np.full(len(xyz),-1,np.int32);remap[used]=np.arange(len(used))
    destination.parent.mkdir(parents=True,exist_ok=True)
    extra=dict(face_source_view=face_sources) if mode=='depth_surface' else {}
    np.savez_compressed(destination,xyz=xyz[used],faces=remap[faces],**extra)
    validate_mesh(destination)
    diagnostic.update(fit_views=fit_views,validation_views=validation_views,
                      vertices=len(used),faces=len(faces),geometry_sha256=sha(destination))
    return diagnostic,masks


def apply(store, parent, plan, out, policy, destination):
    """Replace selected regions atomically in a draft; unrelated assets stay identical."""
    world=deepcopy(store.snapshot(parent)['world']);destination=Path(destination)
    from .association import require_resolved
    require_resolved(world,plan,out,policy,destination/'association')
    limit=policy.get('max_operations')
    if limit is not None and len(plan['operations'])>limit:raise ValueError('Editing budget exceeded')
    touched=set();receipts=[]
    for index,op in enumerate(plan['operations']):
        if op['action'] not in ('add','replace'):raise ValueError('Unsupported edit action')
        ids=op['replace_ids']
        if (op['action']=='add' and ids) or (op['action']=='replace' and not ids):
            raise ValueError('Action and replacement scope disagree')
        if any(key not in world['objects'] or key in touched for key in ids):
            raise ValueError('Missing or overlapping replacement regions')
        priors=[]
        for old_id in ids:
            old=world['objects'][old_id]
            vertices,_=validate_mesh(Path(world['source'])/old['geometry']['path'])
            tr=np.asarray(old['transform']);priors.append(vertices@tr[:3,:3].T+tr[:3,3])
        path=destination/f'region_{index:02d}.npz'
        details,masks=fit(op,out,policy,path,np.concatenate(priors) if priors else None,world=world)
        # A logical ID can contain surfaces outside the requested image-space
        # scope (e.g. the other side of an arbitrary structure). Superseding its
        # asset must retain those faces, rather than silently deleting them.
        from .placement import cameras as construction_cameras
        data=joint(out);cameras=construction_cameras(out,policy)
        xyz,faces=validate_mesh(path);pieces=[xyz];triangles=[faces];offset=len(xyz);retained={}
        for old_id in ids:
            old=world['objects'][old_id]
            vertices,old_faces=validate_mesh(Path(world['source'])/old['geometry']['path'])
            tr=np.asarray(old['transform']);vertices=vertices@tr[:3,:3].T+tr[:3,3]
            inside=np.zeros(len(vertices),bool)
            for view,mask in masks.items():
                inside|=project_mask(vertices,mask,data['intrinsic'][view],cameras[view])[0]
            keep=~inside[old_faces].all(1)
            retained[old_id]=int(keep.sum())
            if keep.any():
                pieces.append(vertices);triangles.append(old_faces[keep]+offset);offset+=len(vertices)
        if len(pieces)>1:
            with np.load(path) as source:
                extra=dict(face_source_view=np.concatenate([source['face_source_view'],
                    np.full(sum(len(f) for f in triangles[1:]),-1,np.int32)])) if 'face_source_view' in source else {}
            np.savez_compressed(path,xyz=np.concatenate(pieces),faces=np.concatenate(triangles),**extra)
            details['geometry_sha256']=sha(path)
        details['old_faces_retained_outside_edit_scope']=retained
        from .style import style_mesh
        previous=[(Path(world['source'])/world['objects'][old_id]['geometry']['path'],
                   np.asarray(world['objects'][old_id]['transform']),
                   world['objects'][old_id]['geometry'].get('gray',176)) for old_id in ids]
        details['appearance']=style_mesh(path,path,op,out,policy,previous)
        details['geometry_sha256']=sha(path)
        asset=store.asset(path);asset['gray']=op.get('gray',176)
        key=op['region_id']
        if key in world['objects'] and key not in ids:raise ValueError('Region ID collision')
        identity_roots=sorted({root for old in ids for root in world['objects'][old].get('identity_roots',
            world['objects'][old].get('supersedes') or [old])}) if ids else [key]
        for old in ids:del world['objects'][old]
        world['objects'][key]=dict(id=key,label=op['description'],geometry=asset,
            transform=np.eye(4).tolist(),visible=True,state_version=store.snapshot(parent)['round']+1,
            evidence_origin='structure_hypothesis' if op['representation']=='plane' else 'generated_observation',
            observed_mobility='static',supersedes=ids,
            identity_roots=identity_roots,
            evidence=dict(geometry_sha256=sha(Path(out)/'joint_geometry.npz'),support=op['support']))
        if policy.get('_placement'):
            contract=policy['_placement']
            world['objects'][key]['evidence']['placement']=dict(mode=contract['mode'],
                contract_path=contract['path'],contract_sha256=contract['sha256'],
                primary_view=details.get('surface',{}).get('primary_view'),
                visibility_fit=details.get('fixed_ray_visibility_fit'))
        touched.update(ids);receipts.append(dict(region_id=key,replaced=ids,fit=details))
    write(destination/'candidate.json',world)
    write(destination/'edits.json',dict(parent_revision=parent,plan_sha256=fingerprint(plan),edits=receipts))
    return world,receipts
