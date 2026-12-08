"""Independent object surface tracks and configurable scaffolds; no case-ID rules.

Tracks are explicit plans/observations, never inferred successful interactions.
Missing tracks mean dynamics are unspecified, not that a person must freeze.
"""
import re
from pathlib import Path
import numpy as np
from .core import read,sha,verify_files

SCAFFOLD_POLICY = 'far_scene_scaled_v1'
GRID_SPACING = .5


def far_scaffold_layout(config, radius):
    """Restore the original far scaffold. Freeze it before selecting objects.

    Explicit archived layouts remain reproducible. New preparation starts from
    the original scene, so its grid cannot shrink/grow with selected objects.
    """
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('Invalid scene radius')
    fixed=config.get('scaffold_layout') or config.get('preserved_scaffold')
    if fixed is not None:
        bounds=np.asarray(fixed['bounds'],float);spacing=float(fixed['spacing'])
        if bounds.shape!=(3,2) or not np.isfinite(bounds).all() or np.any(bounds[:,1]<=bounds[:,0]):
            raise ValueError('Invalid scaffold bounds')
        if not np.isfinite(spacing) or spacing<=0:
            raise ValueError('Invalid scaffold spacing')
        policy=fixed.get('policy',SCAFFOLD_POLICY)
        if policy not in (SCAFFOLD_POLICY,'far_background_fixed_spacing_v2'):
            raise ValueError('Unknown scaffold policy')
        return dict(policy=policy,bounds=bounds.tolist(),spacing=spacing)
    extent=max(8.,3.*radius)
    return dict(policy=SCAFFOLD_POLICY,bounds=[[-extent,extent],[-extent,2.],[-extent,extent]],
                spacing=max(.5,extent/12.))


def perception_path(world,root):
    override=world.get('spatial_reference',{}).get('perception')
    if override:
        path=Path(override['path'])
        if sha(path/'perception.json')!=override['manifest_sha256']:raise ValueError('Perception snapshot changed')
        verify_files(path,read(path/'perception.json')['files_sha256'])
        return path
    return Path(read(root/'manifest.json')['perception_source'])


def actor_ids(world):
    pattern=r'\b(man|men|woman|women|person|people|human|police|officer|girl|boy)\b'
    return [key for key,obj in world['objects'].items() if obj.get('observed_mobility')!='static' and re.search(pattern,obj['label'],re.I)]


def ellipsoid(vertices,intrinsic=None,bbox=None):
    """Robust observed extent plus declared synthetic thickness, not an anatomy fit."""
    lo,hi=np.quantile(vertices,[.05,.95],axis=0)
    centre=(lo+hi)/2
    radius=np.maximum((hi-lo)/2,.015)
    radius[2]=max(radius[2],.35*radius[0])
    if intrinsic is not None and bbox is not None:
        k=np.asarray(intrinsic,float);x0,y0,x1,y1=bbox;z=float(np.median(vertices[:,2]))
        centre=np.linalg.inv(k)@np.array([(x0+x1)/2,(y0+y1)/2,1.])*z
        radius=np.array([(x1-x0)*z/(2*k[0,0]),(y1-y0)*z/(2*k[1,1]),0.])
        radius[2]=max(.015,min(.35*min(radius[:2]),.15*z))
    points=[]
    for latitude in np.linspace(-np.pi/2,np.pi/2,9):
        for longitude in np.arange(12)*2*np.pi/12:
            points.append([np.cos(latitude)*np.cos(longitude),np.sin(latitude),np.cos(latitude)*np.sin(longitude)])
    xyz=np.asarray(points)*radius+centre;faces=[]
    for i in range(8):
        for j in range(12):
            a=i*12+j;b=i*12+(j+1)%12;c=a+12;d=b+12
            faces.extend([[a,c,b],[b,c,d]])
    return xyz,np.asarray(faces,dtype=np.int32),dict(centre=centre.tolist(),radius=radius.tolist(),
        semantics='observed position/extent with synthetic depth thickness; no limbs, face, pose or identity encoded')


def deduplicate_actors(world,root,ids,threshold=.6):
    from PIL import Image
    perception=perception_path(world,root)
    masks={};kept=[];aliases={}
    for key in sorted(ids,key=lambda k:-world['objects'][k]['selection']['score']):
        # Original SAM candidate masks, before build_bundle's occupancy subtraction.
        masks[key]=np.asarray(Image.open(perception/world['objects'][key]['selection']['path']))>0
        duplicate=None
        for old in kept:
            union=np.logical_or(masks[key],masks[old]).sum()
            if union and np.logical_and(masks[key],masks[old]).sum()/union>=threshold:
                duplicate=old;break
        if duplicate is None:kept.append(key)
        else:aliases[key]=duplicate
    return kept,aliases


def actor_surface(world,root,key):
    """Rebuild from the original instance mask, not a query-order-subtracted sliver."""
    import cv2
    from PIL import Image
    from .scene import mesh
    perception=perception_path(world,root)
    data=np.load(perception/'depth.npz');depth=data['depth'].copy()
    depth*=3/float(np.median(depth));h,w=depth.shape
    mask=np.asarray(Image.open(perception/world['objects'][key]['selection']['path']))>0
    yy,xx=np.nonzero(mask);bbox=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
    mask=cv2.resize(mask.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0
    valid=np.isfinite(depth)&(depth>0)&(data['confidence']>=np.percentile(data['confidence'],10))
    xyz,faces=mesh(mask&valid,depth,data['processed_intrinsic'])
    if not len(faces):raise ValueError('No reliable observed actor surface: '+key)
    return xyz,faces,bbox


def scaffold_lines(bounds,spacing):
    bounds=np.asarray(bounds,float)
    if bounds.shape!=(3,2) or not np.isfinite(bounds).all() or np.any(bounds[:,1]<=bounds[:,0]):
        raise ValueError('Invalid scaffold bounds')
    if not np.isfinite(spacing) or spacing<=0:raise ValueError('Invalid scaffold spacing')
    counts=np.ceil((bounds[:,1]-bounds[:,0])/spacing)+1
    if 8*counts.sum()>200000:
        raise ValueError('Scaffold exceeds renderer capacity; never enlarge grid spacing silently')
    lines=[]
    for normal in range(3):
        axes=[a for a in range(3) if a!=normal]
        for plane in bounds[normal]:
            for fixed,vary in [axes,axes[::-1]]:
                for t in np.arange(bounds[fixed,0],bounds[fixed,1]+spacing*.01,spacing):
                    a,b=np.zeros(3),np.zeros(3);a[normal]=b[normal]=plane;a[fixed]=b[fixed]=t
                    a[vary],b[vary]=bounds[vary];lines.append((a,b))
    return lines


def setup(renderer,root):
    config=renderer.world.get('spatial_reference')
    if not config:return
    if config.get('schema_version')!=1:raise ValueError('Unknown spatial reference schema')
    if config.get('actors') not in ['surface','volume']:raise ValueError('Unsupported actor representation')
    if config.get('scaffold') not in ['legacy','far']:raise ValueError('Unsupported scaffold')
    ids=actor_ids(renderer.world);kept,aliases=deduplicate_actors(renderer.world,root,ids)
    # Explicit object IDs are supplied by the planner, independent of category.
    # With no selection, old frozen worlds keep their original rendering path.
    dynamic=config.get('dynamic_object_ids',[])
    if not isinstance(dynamic,list) or len(dynamic)!=len(set(dynamic)):
        raise ValueError('Dynamic object IDs must be a unique list')
    for key in dynamic:
        if key not in renderer.world['objects'] or not renderer.world['objects'][key]['visible'] or key in aliases:
            raise ValueError('Dynamic object must be visible and canonical: '+str(key))
    if dynamic and config['actors']!='surface':
        raise ValueError('Explicit dynamic objects preserve original surface geometry')
    # Deduplication is identical in both surface/volume experimental arms.
    static=[];actors={};records={}
    if renderer.world['background'].get('render_mode','surface')=='surface':
        data=np.load(root/renderer.world['background']['path'])
        static.append((data['xyz'],data['faces'],renderer.world['background'].get('gray',255)))
    for key,obj in renderer.world['objects'].items():
        if not obj['visible'] or key in aliases:continue
        data=np.load(root/obj['geometry']['path']);xyz=data['xyz'];faces=data['faces']
        if key in kept:xyz,faces,bbox=actor_surface(renderer.world,root,key)
        if key in kept or key in dynamic:
            if config['actors']=='volume':xyz,faces,records[key]=ellipsoid(xyz,renderer.world['intrinsics'],bbox)
            else:records[key]=dict(semantics='original visible depth surface')
            tr=np.asarray(obj['transform']);xyz=xyz@tr[:3,:3].T+tr[:3,3]
            actors[key]=[(xyz,faces,176)]
            if key not in kept and 'edge_faces' in data:
                actors[key].append((xyz,data['edge_faces'],96))
        else:
            tr=np.asarray(obj['transform']);xyz=xyz@tr[:3,:3].T+tr[:3,3]
            from .static_structure import surface_layers
            static.extend(surface_layers(xyz,data,obj['geometry'].get('gray',176)))
    renderer.spatial_static=static;renderer.spatial_actors=actors
    tracks=config.get('tracks',{})
    for key,track in tracks.items():
        if key not in actors:raise ValueError('Track requires a visible, unique actor: '+key)
        validate_track(track)
    renderer.spatial_tracks=tracks
    renderer.layers=static+[layer for group in actors.values() for layer in group]
    points=np.concatenate([layer[0] for layer in renderer.layers]) if renderer.layers else np.array([[0,0,3.]])
    radius=float(np.quantile(np.linalg.norm(points,axis=1),.95))
    if config['scaffold']=='far':
        layout=far_scaffold_layout(config,radius)
        bounds=layout['bounds'];spacing=layout['spacing']
        renderer.lines=scaffold_lines(bounds,spacing)
    else:bounds=[[-4.,4.],[-2.,2.],[-4.,6.]];spacing=.5
    if config['scaffold']=='legacy' and 'preserved_scaffold' in config:
        preserved=config['preserved_scaffold']
        bounds=preserved['bounds'];spacing=preserved['spacing']
        renderer.lines=scaffold_lines(bounds,spacing)
    renderer.spatial_audit=dict(config=config,actor_ids=kept,aliases=aliases,geometry=records,
        scaffold_bounds=bounds,grid_spacing=spacing,scene_radius_p95=radius,
        scaffold_policy=layout['policy'] if config['scaffold']=='far' else 'explicit_legacy',
        scaffold_is_observed_wall=False,auxiliary_floor_is_measured=False,
        unspecified_actor_dynamics=[key for key in actors if key not in tracks],
        no_actor_created_from_caption=True)
    if dynamic:renderer.spatial_audit['dynamic_object_ids']=dynamic


def validate_track(track):
    if track.get('source') not in ['task_plan','observed_history'] or not track.get('reason'):
        raise ValueError('Actor motion needs an explicit source and reason')
    keys=track.get('keyframes',[])
    if len(keys)<2 or keys[0]['frame']!=0:raise ValueError('Actor track must start at frame zero')
    frames=[k['frame'] for k in keys]
    if any(type(x) is not int or x<0 for x in frames) or any(b<=a for a,b in zip(frames,frames[1:])):
        raise ValueError('Actor track frames must increase')
    for k in keys:
        v=np.asarray(k['offset'],float)
        if v.shape!=(3,) or not np.isfinite(v).all() or not np.isfinite(k.get('yaw_deg',0)):
            raise ValueError('Invalid actor offset/orientation')
    if not np.allclose(keys[0]['offset'],[0,0,0]) or keys[0].get('yaw_deg',0)!=0:
        raise ValueError('Actor motion must start at the observed placement')


def layers_at(renderer,frame_index):
    if not hasattr(renderer,'spatial_actors'):return
    layers=list(renderer.spatial_static)
    for key,group in renderer.spatial_actors.items():
        track=renderer.spatial_tracks.get(key)
        if not track:layers.extend(group);continue
        keys=track['keyframes'];times=[k['frame'] for k in keys]
        if frame_index>times[-1]:raise ValueError('Actor track does not cover the video')
        delta=np.array([np.interp(frame_index,times,[k['offset'][axis] for k in keys]) for axis in range(3)])
        yaw=np.deg2rad(np.interp(frame_index,times,[k.get('yaw_deg',0) for k in keys]))
        c,s=np.cos(yaw),np.sin(yaw);rotation=np.array([[c,0,s],[0,1,0],[-s,0,c]])
        centre=group[0][0].mean(0)
        layers.extend(((xyz-centre)@rotation.T+centre+delta,faces,gray) for xyz,faces,gray in group)
    renderer.layers=layers
