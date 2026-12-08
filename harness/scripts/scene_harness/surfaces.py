"""Observed image-grid surfaces, reusing the first-frame meshing contract.

A coherent main view supplies the base surface. Additional views contribute
only previously uncovered image regions. Conflicting overlapping sheets are
reported, never stacked. Unknown space is not automatically capped.
"""
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from world_harness.scene import mesh, observed_surface_mask
from world_harness.visible_geometry import SurfaceRaster


def build(views,cache,relative_tolerance=.08,*,primary=None):
    if not views:raise ValueError('Depth surface needs fitting views')
    prepared=[]
    for view in views:
        # The SAM extent is explicitly reviewed. Low confidence reduces trust
        # during validation; it is not evidence of a hole in the surface.
        mask=observed_surface_mask(view['mask'],view['depth'],view['confidence'],'observed_surface')
        if mask.sum()<30:continue
        prepared.append((int(mask.sum()),view,mask))
    if not prepared:raise ValueError('No supported depth surface')
    if primary is not None and primary not in [v['view'] for _,v,_ in prepared]:
        raise ValueError('Requested seam surface has insufficient valid depth')
    prepared.sort(key=lambda x:(x[1]['view']!=primary,-x[0],x[1]['view']))
    primary_view=prepared[0][1];primary_mask=prepared[0][2]
    raster=SurfaceRaster(Path(cache));xyz=np.empty((0,3));faces=np.empty((0,3),np.int32)
    rows=[];face_sources=[]
    for _,view,mask in prepared:
        depth=view['depth'];camera=view['camera'];k=view['intrinsic'];existing=None
        if len(faces):
            existing=raster.depth(xyz,faces,k,depth.shape,camera)
            occupied=np.isfinite(existing)
            conflicts=mask&occupied&(np.abs(existing-depth)>relative_tolerance*depth)
            # Preserve the main sheet in overlap. Never cut it into confidence
            # strips. Erode *covered* support by one pixel to give the seam a rim.
            covered=cv2.erode(occupied.astype(np.uint8),np.ones((3,3),np.uint8))>0
            selected=mask&~covered&~conflicts
        else:
            selected=mask;conflicts=np.zeros_like(mask)
        points,tri=mesh(selected,depth,k)
        points=points@camera[:3,:3].T+camera[:3,3]
        silhouette_removed=0
        if primary is not None and view['view']!=primary and len(tri):
            # Secondary surfaces may extend beyond the anchor camera's FOV,
            # but must not change its observed silhouette. This constraint is
            # part of construction, not a post-hoc screen-space displacement.
            anchor=primary_view['camera'];local=(points-anchor[:3,3])@anchor[:3,:3]
            q=local@primary_view['intrinsic'].T
            uv=q[:,:2]/np.maximum(q[:,2:],1e-10);h,w=primary_mask.shape
            inside=(local[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<=w-1)&(uv[:,1]>=0)&(uv[:,1]<=h-1)
            xy=np.rint(np.where(inside[:,None],uv,0)).astype(int)
            supported=~inside|primary_mask[xy[:,1],xy[:,0]]
            keep=supported[tri].all(1);silhouette_removed=int((~keep).sum());tri=tri[keep]
        stitched=0
        if len(tri) and len(faces):
            # Only attach boundary vertices close to an already visible surface.
            # The bound derives from one source pixel's spatial footprint.
            edge=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1)
            unique,counts=np.unique(edge,axis=0,return_counts=True);boundary=np.unique(unique[counts==1])
            distance,nearest=cKDTree(xyz).query(points[boundary])
            local=(points[boundary]-camera[:3,3])@camera[:3,:3]
            pitch=local[:,2]/max(k[0,0],k[1,1]);close=distance<=1.5*pitch
            mapping=np.arange(len(points),dtype=np.int32)+len(xyz)
            mapping[boundary[close]]=nearest[close];stitched=int(close.sum())
            newtri=mapping[tri]
        else:newtri=tri+len(xyz)
        offset=len(xyz);xyz=np.concatenate([xyz,points]);faces=np.concatenate([faces,newtri])
        face_sources.extend([view['view']]*len(newtri))
        rows.append(dict(view=view['view'],selected_pixels=int(selected.sum()),added_faces=len(newtri),
                         overlap_conflict_pixels=int(conflicts.sum()),boundary_vertices_joined=stitched,
                         primary_silhouette_excluded_faces=silhouette_removed))
    if not len(faces):raise ValueError('Empty depth surface')
    good=(faces[:,0]!=faces[:,1])&(faces[:,0]!=faces[:,2])&(faces[:,1]!=faces[:,2])
    faces=faces[good];face_sources=np.asarray(face_sources,np.int32)[good]
    _,unique=np.unique(np.sort(faces,axis=1),axis=0,return_index=True);unique=np.sort(unique)
    faces=faces[unique];face_sources=face_sources[unique]
    used=np.unique(faces);remap=np.full(len(xyz),-1,np.int32);remap[used]=np.arange(len(used))
    return xyz[used],remap[faces],dict(primary_view=prepared[0][1]['view'],views=rows,
        selection='fixed-reference seam view first' if primary is not None else 'largest valid SAM surface in fitting views; stable view-index tie break',
        method='first-frame image-neighbour mesh, primary surface plus uncovered secondary support',
        unseen_completion=False,confidence_carves_holes=False),face_sources
