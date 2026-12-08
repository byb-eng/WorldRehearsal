"""Restore the established reference appearance on arbitrary region geometry.

Appearance is fitted only from the region's allowed fitting observations. Mesh
coordinates/topology and immutable scene revisions are never changed here.
"""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from world_harness.core import read, write, sha
from world_harness.static_structure import surface_detail, structural_lines, STYLE
from .evidence import joint

LEVELS = np.array([146, 170, 194, 218], np.uint8)


def triangle_membership(faces, subset):
    selected = {tuple(sorted(f)) for f in subset}
    return np.array([tuple(sorted(f)) in selected for f in faces], bool)


def retain_style(xyz, faces, values, structure, edges, previous):
    """Recover exact historical attributes on unchanged triangles, including transforms."""
    centres = xyz[faces].mean(1)
    restored = 0
    for source, transform, fallback in previous:
        with np.load(source, allow_pickle=False) as old:
            vertices = old['xyz'] @ transform[:3, :3].T + transform[:3, 3]
            triangles = vertices[old['faces']]
            if not len(triangles):
                continue
            distance, index = cKDTree(triangles.mean(1)).query(centres)
            candidates = np.flatnonzero(distance < 1e-8)
            a = xyz[faces[candidates]]; b = triangles[index[candidates]]
            same = (np.linalg.norm(a[:, :, None]-b[:, None, :], axis=-1).min(2) < 1e-8).all(1)
            target = candidates[same]; source_ids = index[target]
            old_values = old['face_gray'] if 'face_gray' in old else np.full(len(triangles), fallback, np.uint8)
            values[target] = old_values[source_ids]
            for name, dest in [('structure_faces', structure), ('edge_faces', edges)]:
                flags = triangle_membership(old['faces'], old[name]) if name in old else np.zeros(len(triangles), bool)
                dest[target] = flags[source_ids]
            restored += len(target)
    return restored


def style_mesh(source, destination, operation, evidence, policy, previous=()):
    from .edit import masks_for, split_views, region_masks
    source_digest = sha(source)
    with np.load(source, allow_pickle=False) as asset:
        payload = {key: asset[key] for key in asset.files}
    xyz, faces = payload['xyz'], payload['faces']
    data = joint(evidence); alignment = read(Path(evidence)/'alignment.json')
    from .placement import cameras as construction_cameras,masks_for_fit,primary_view
    cameras = construction_cameras(evidence,policy)
    masks = region_masks(operation,evidence,data) if 'representation' in operation else masks_for(operation,len(cameras),data['depth'].shape[1:])
    masks=masks_for_fit(masks,policy)
    fitting, validation = split_views(masks, policy)
    images = read(Path(evidence)/'views.json')['images']
    triangles = xyz[faces]
    # Sample interior and vertices; feature lines stay attached to mesh faces.
    samples = np.concatenate([triangles, triangles.mean(1)[:, None],
                              (triangles+np.roll(triangles, 1, axis=1))/2], axis=1)
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    light = np.array([.65, -.25, .72]); light /= np.linalg.norm(light)
    values = LEVELS[np.minimum((np.abs(normal@light)*4).astype(int), 3)]
    structure = np.zeros(len(faces), bool); edges = np.zeros(len(faces), bool)
    assigned = np.zeros(len(faces), bool); receipts = []
    # Prefer one coherent observation, then fill uncovered areas with other views.
    first=primary_view({i:masks[i] for i in fitting},policy)
    fitting = sorted(fitting, key=lambda i: (i!=first,-int(masks[i].sum()), i))
    for i in fitting:
        depth = data['depth'][i]*alignment['scale']; h,w = depth.shape
        intrinsic = data['intrinsic'][i]; mask = masks[i]
        image = np.asarray(Image.open(images[i]['path']).convert('RGB'))
        _, detail = surface_detail(image, mask, depth, intrinsic, np.empty((0,3), np.int32),
                                   include_lines=structural_lines(operation.get('description','')))
        ink = np.zeros((h,w), np.uint8)
        for line in detail['observed_lines']:
            cv2.line(ink, tuple(np.rint(line[:2]).astype(int)), tuple(np.rint(line[2:]).astype(int)), 1, 1)
        ink &= cv2.erode(mask.astype(np.uint8), np.ones((3,3), np.uint8))
        # Same smoothed-depth normal palette as the initial scene, expressed in
        # its fixed world coordinates instead of rotating with the selected view.
        z = cv2.GaussianBlur(depth.astype(np.float32), (7,7), 1.5)
        yy,xx = np.indices((h,w))
        points = (np.stack([xx,yy,np.ones_like(xx)], -1)@np.linalg.inv(intrinsic).T)*z[...,None]
        dy,dx = np.gradient(points, axis=(0,1)); normals = np.cross(dx,dy)@cameras[i,:3,:3].T
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-8)
        shade = np.clip(np.abs(normals@light), 0, 1)
        local = (samples-cameras[i,:3,3])@cameras[i,:3,:3]; q = local@intrinsic.T
        uv = q[...,:2]/np.maximum(q[...,2:],1e-10)
        valid = (local[...,2]>0)&(uv[...,0]>=0)&(uv[...,0]<w-1)&(uv[...,1]>=0)&(uv[...,1]<h-1)
        xy = np.rint(np.where(valid[...,None],uv,0)).astype(int); x,y = xy[...,0],xy[...,1]
        observed = depth[y,x]
        valid &= mask[y,x]&np.isfinite(observed)&(observed>0)
        valid &= np.abs(local[...,2]-observed) <= policy['depth_relative_tolerance']*np.maximum(observed,1e-8)
        good = (~assigned)&valid[:,3]&np.isfinite(shade[y[:,3],x[:,3]])
        if 'face_source_view' in payload:
            good &= payload['face_source_view']==i
        weights = valid.astype(float)
        avg = np.sum(np.nan_to_num(shade[y,x])*weights,axis=1)/np.maximum(weights.sum(1),1)
        values[good] = LEVELS[np.minimum((avg[good]*4).astype(int),3)]
        structure[good] = ((ink[y,x]>0)&valid).any(1)[good]
        assigned |= good
        receipts.append(dict(view=i,observed_lines=detail['line_count'],assigned_faces=int(good.sum())))
    restored = retain_style(xyz, faces, values, structure, edges, previous)
    payload.update(face_gray=values,structure_faces=faces[structure],edge_faces=faces[edges])
    destination = Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination, **payload)
    record = dict(style=STYLE,source_sha256=source_digest,
                  geometry_unchanged=True,faces=len(faces),observed_style_faces=int(assigned.sum()),
                  retained_historical_faces=restored,structure_faces=int(structure.sum()),
                  fitting_views=fitting,excluded_validation_views=validation,views=receipts,
                  evidence_sha256=sha(Path(evidence)/'joint_geometry.npz'))
    write(destination.with_suffix('.style.json'),record)
    return record


class Presentation:
    """Derive styled render worlds without rewriting historical snapshots or HEAD."""
    def __init__(self, root, destination, policy):
        self.root=Path(root); self.destination=Path(destination); self.policy=policy; self.assets={}
        self.evidence={sha(p):p.parent for p in (self.root/'evidence').glob('*/joint_geometry.npz')}
        self.originals={}
        for path in sorted((self.root/'scene'/'revisions').glob('*.json')):
            world=read(path)['world']
            for key,obj in world['objects'].items():
                self.originals.setdefault(key,[]).append((world,obj))

    def world(self, world):
        result=deepcopy(world)
        for key,obj in result['objects'].items():
            geometry=obj['geometry']; original=geometry['sha256']
            path=Path(world['source'])/geometry['path']
            with np.load(path,allow_pickle=False) as data:
                if 'face_gray' in data and 'structure_faces' in data:
                    continue
            evidence=obj.get('evidence',{}); digest=evidence.get('geometry_sha256')
            if digest not in self.evidence:
                continue
            if original not in self.assets:
                previous=[]
                seen=set()
                for old_id in obj.get('supersedes',[]):
                    for oldworld,old in self.originals.get(old_id,[]):
                        signature=(old['geometry']['sha256'],str(old['transform']))
                        if signature in seen:continue
                        seen.add(signature)
                        previous.append((Path(oldworld['source'])/old['geometry']['path'],
                                         np.asarray(old['transform']),old['geometry'].get('gray',176)))
                if not np.array_equal(np.asarray(obj['transform']), np.eye(4)):
                    raise ValueError('Region styling expects world-coordinate region assets')
                target=self.destination/'assets'/f'{original}.npz'
                style_mesh(path,target,dict(support=evidence['support'],description=obj['label']),
                           self.evidence[digest],self.policy,previous)
                self.assets[original]=dict(path=str(target.resolve()),sha256=sha(target),gray=geometry.get('gray',176))
            obj['geometry']=deepcopy(self.assets[original])
        return result
