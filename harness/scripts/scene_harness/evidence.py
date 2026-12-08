"""Bounded image evidence, cache identity checks and joint-to-world alignment."""
from pathlib import Path
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

from world_harness.core import read, write, sha, freeze_copy
from world_harness.video_color import frame_image, ACCURATE
from world_harness.space_registration import register, transform
from world_harness.visible_geometry import SurfaceRaster


def anchored_similarity(source,target,heldout,local_camera,world_camera,threshold):
    """Fix the repeated image's pose; estimate only its positive scale on training pixels."""
    rotation=world_camera[:3,:3]@local_camera[:3,:3].T
    x=(source-local_camera[:3,3])@rotation.T;y=target-world_camera[:3,3]
    train=~heldout
    ratio=np.sum(x[train]*y[train],axis=1)/np.maximum(np.sum(x[train]**2,axis=1),1e-12)
    scale=float(np.median(ratio))
    for _ in range(5):
        residual=np.linalg.norm(scale*x-y,axis=1)
        keep=train&(residual<=threshold)
        if keep.sum()<12:break
        scale=float(np.sum(x[keep]*y[keep])/np.sum(x[keep]**2))
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid anchored scale')
    matrix=np.eye(4);matrix[:3,:3]=scale*rotation
    matrix[:3,3]=world_camera[:3,3]-matrix[:3,:3]@local_camera[:3,3]
    residual=np.linalg.norm(transform(source,matrix)-target,axis=1)
    fit=float(np.mean(residual[train]<=threshold));test=float(np.mean(residual[heldout]<=threshold))
    return dict(accepted=fit>=.6 and test>=.6,local_to_world=matrix.tolist(),scale=scale,
        train_count=int(train.sum()),heldout_count=int(heldout.sum()),train_supported_fraction=fit,
        heldout_supported_fraction=test,heldout_median=float(np.median(residual[heldout])),
        heldout_p95=float(np.percentile(residual[heldout],95)),threshold=threshold,
        reason='shared-image pose fixed; robust scale from training pixels only',
        old_geometry_optimized=False,physical_truth_verified=False)


def prepare(config, number):
    root = Path(config['output']); out = root / 'evidence' / f't{number:03d}'
    out.mkdir(parents=True, exist_ok=True)
    item = config['videos'][number - 1]
    if sha(item['path']) != item['sha256']:
        raise ValueError('Replay video identity changed')
    receipt = dict(video=item, round=number, policy=config['policy'],
                   previous_video=config['videos'][number-2] if number > 1 else None,
                   future_segments_used=False, video_model_calls=0)
    recovery=None
    prior_receipt=root/'rounds'/f't{number-1:03d}'/'complete.json'
    if number>1 and prior_receipt.exists() and read(prior_receipt).get('world_update_skipped'):
        recovery=recovery_anchor(root,number)
        receipt['anchor_recovery']=recovery
    if (out/'request.json').exists() and read(out/'request.json') != receipt:
        raise ValueError('Frozen replay observation changed')
    write(out/'request.json', receipt)
    if (out/'views.json').exists():
        for row in read(out/'views.json')['images']:
            if sha(row['path']) != row['sha256']: raise ValueError('Frozen frame changed')
        return out
    wanted = set(config['policy']['frames'])
    with av.open(item['path']) as stream:
        count = 0
        for count, frame in enumerate(stream.decode(video=0), 1):
            if count-1 in wanted:
                frame_image(frame, ACCURATE).save(out/f'generated_{count-1:03d}.png')
    if count != item['frames'] or max(wanted) >= count:
        raise ValueError('Replay frame count differs from its protocol')
    if number == 1:
        freeze_copy(config['initial_image'], out/'anchor.png')
    elif recovery and recovery.get('initial_anchor'):
        freeze_copy(config['initial_image'],out/'anchor.png')
    elif recovery:
        old=read(Path(recovery['window'])/'views.json')['images']
        for name,i in zip(('anchor.png','previous.png'),recovery['indices']):
            if sha(old[i]['path'])!=old[i]['sha256']:raise ValueError('Recovery anchor changed')
            freeze_copy(old[i]['path'],out/name)
    else:
        previous = root/'evidence'/f't{number-1:03d}'
        freeze_copy(previous/f'generated_{config["policy"]["frames"][-1]:03d}.png', out/'anchor.png')
        freeze_copy(previous/f'generated_{config["policy"]["previous_extra_frame"]:03d}.png', out/'previous.png')
    paths = [out/'anchor.png'] + [out/f'generated_{i:03d}.png' for i in config['policy']['frames']]
    if number > 1 and not (recovery and recovery.get('initial_anchor')):paths.append(out/'previous.png')
    images = [dict(path=str(p.resolve()), sha256=sha(p)) for p in paths]
    write(out/'views.json', dict(images=images, source_video_sha256=item['sha256'],
                                future_segments_used=False, generated_views_are_hypotheses=True))
    cache = item.get('geometry_cache')
    if cache:
        cache = Path(cache); old = read(cache/'views.json'); complete = read(cache/'complete.json')
        if ([r['sha256'] for r in old['images']] != [r['sha256'] for r in images]
                or sha(cache/'views.json') != complete['views_sha256']
                or sha(cache/'joint_geometry.npz') != complete['geometry_sha256']):
            raise ValueError('Cached VGGT does not match the exact selected images')
        freeze_copy(cache/'joint_geometry.npz', out/'joint_geometry.npz')
        write(out/'complete.json', dict(geometry_sha256=sha(out/'joint_geometry.npz'),
              views_sha256=sha(out/'views.json'), cached_from=str(cache),
              original_receipt_sha256=sha(cache/'complete.json'), new_vggt_calls=0))
    return out


def recovery_anchor(root,number):
    """After a render-only revisit, reuse nearby measured historical images."""
    from scipy.spatial.transform import Rotation
    root=Path(root);start=np.asarray(read(root/f't{number:03d}'/'plan.json')['cameras'][0]);choices=[]
    for n in range(1,number):
        receipt=read(root/'rounds'/f't{n:03d}'/'complete.json')
        if receipt.get('world_update_skipped'):continue
        window=published_window(root,n);a=read(window/'alignment.json');images=read(window/'views.json')['images']
        cams=np.asarray(a['cameras']);scores=Rotation.from_matrix(np.einsum('ij,njk->nik',start[:3,:3].T,cams[:,:3,:3])).magnitude()
        scores+=np.linalg.norm(cams[:,:3,3]-start[:3,3],axis=1)/max(a['scene_depth'],1e-8)
        allowed=set(a.get('trusted_views',range(len(cams))));indices=[];seen=set()
        for i in np.argsort(scores):
            i=int(i)
            if i not in allowed or images[i]['sha256'] in seen:continue
            indices.append(i);seen.add(images[i]['sha256'])
            if len(indices)==2:break
        if len(indices)==2:choices.append((float(scores[indices].mean()),n,window,indices))
    if not choices:
        return dict(initial_anchor=True,reason='No admitted historical localization; retry against original RGB and unchanged world, never a rejected generated anchor')
    _,n,window,indices=min(choices,key=lambda v:(v[0],-v[1]))
    return dict(round=n,window=str(window.resolve()),indices=indices,views_sha256=sha(window/'views.json'),
        reason='Nearest measured history to fixed reference start; skipped return videos are not reconstructed.')


def shared_anchor_indices(out,previous_windows):
    """Resolve repeated images by identity, including nonadjacent revisit anchors."""
    images=read(Path(out)/'views.json')['images'];result={}
    for i in (0,len(images)-1):
        for window in reversed(previous_windows):
            old=read(Path(window)/'views.json')['images']
            matches=[j for j,row in enumerate(old) if row['sha256']==images[i]['sha256']]
            if matches:result[i]=(Path(window),matches[-1]);break
        if i not in result:raise ValueError('Shared historical anchor image differs')
    return result


def published_window(root, number):
    root=Path(root);receipt=root/'rounds'/f't{number:03d}'/'complete.json'
    if receipt.exists():
        record=read(receipt)
        if record.get('observation_path'):
            out=Path(record['observation_path'])
            if sha(out/'alignment.json')!=record['observation_alignment_sha256']:
                raise ValueError('Published observation alignment changed')
            if (out/'adaptation.json').exists():
                from .adaptation import verify
                verify(out)
            return out
    return root/'evidence'/f't{number:03d}'


def joint(out):
    out = Path(out); complete = read(out/'complete.json')
    if sha(out/'joint_geometry.npz') != complete['geometry_sha256'] or sha(out/'views.json') != complete['views_sha256']:
        raise ValueError('VGGT output/input identity mismatch')
    return np.load(out/'joint_geometry.npz', allow_pickle=False)


def cloud(depth, intrinsic, camera):
    y,x = np.indices(depth.shape)
    local = np.stack((x,y,np.ones_like(x)), -1) @ np.linalg.inv(intrinsic).T
    valid=np.isfinite(depth)&(depth>0)
    local *= np.where(valid,depth,0)[...,None]
    result=local @ camera[:3,:3].T + camera[:3,3]
    result[~valid]=np.nan
    return result


def local_cameras(data):
    cameras = np.repeat(np.eye(4)[None], len(data['depth']), axis=0)
    cameras[:,:3] = data['w2c']
    return np.linalg.inv(cameras)


def align(out, world, previous, policy):
    """Repeated identical anchor pixels, one Sim(3), spatial holdout residuals."""
    out = Path(out); data = joint(out); h,w = data['depth'].shape[1:]
    cams = local_cameras(data); sources=[]; targets=[]; holds=[]
    grid = np.zeros((h,w), bool); grid[::4,::4] = True
    y,x = np.indices((h,w)); hold = ((x//24)+3*(y//24))%4 == 0
    if previous is None:
        anchor_camera=np.eye(4)
        k = data['source_to_processed'] @ np.asarray(world['intrinsics'])
        depth,_,_ = SurfaceRaster(out/'raster_cache').world(world,k,(h,w),np.eye(4))
        target = cloud(depth,k,np.eye(4)); anchors=[(0,target,np.isfinite(depth))]
        scene_depth = float(np.median(depth[np.isfinite(depth)]))
    else:
        previous=Path(previous); old=joint(previous); old_align=read(previous/'alignment.json')
        if not old_align['accepted']:
            raise ValueError('Previous world alignment unavailable; requires anchor recovery')
        old_cameras=np.asarray(old_align['cameras']); scale=old_align['scale']
        old_ids={r['sha256']:i for i,r in enumerate(read(previous/'views.json')['images'])}
        first_hash=read(out/'views.json')['images'][0]['sha256']
        if first_hash not in old_ids:raise ValueError('Cross-round anchor image differs')
        anchor_camera=old_cameras[old_ids[first_hash]]
        anchors=[]
        for i in (0,len(data['depth'])-1):
            image=read(out/'views.json')['images'][i]['sha256']
            if image not in old_ids:raise ValueError('Cross-round anchor image differs')
            j=old_ids[image]; depth=old['depth'][j]*scale
            target=cloud(depth,old['intrinsic'][j],old_cameras[j])
            valid=np.isfinite(depth)&(depth>0)&(old['confidence'][j]>=np.percentile(old['confidence'][j],25))
            anchors.append((i,target,valid))
        scene_depth=old_align['scene_depth']
    for i,target,valid in anchors:
        source=cloud(data['depth'][i],data['intrinsic'][i],cams[i])
        valid=valid&grid&np.isfinite(source).all(-1)&(data['depth'][i]>0)
        valid &= data['confidence'][i]>=np.percentile(data['confidence'][i],25)
        sources.append(source[valid]);targets.append(target[valid]);holds.append(hold[valid])
    if previous is None:
        # Bootstrap has no previously measured camera record. Estimate its
        # relation to the initial proxy once; do not silently label the planned
        # identity camera as an image-measured pose. Later shared images are fixed.
        result=register(np.concatenate(sources),np.concatenate(targets),np.concatenate(holds),
                        threshold=scene_depth*policy['alignment_relative_tolerance'])
    else:
        result=anchored_similarity(np.concatenate(sources),np.concatenate(targets),np.concatenate(holds),
                        cams[0],anchor_camera,threshold=scene_depth*policy['alignment_relative_tolerance'])
    result.update(scene_depth=scene_depth, geometry_sha256=sha(out/'joint_geometry.npz'),
                  anchor_indices=[a[0] for a in anchors],
                  validation_scope='spatially held-out anchor pixels; generated geometry is not independent truth')
    if 'local_to_world' in result:
        tr=np.asarray(result['local_to_world']); scale=result['scale']; aligned=cams.copy()
        aligned[:,:3,:3]=np.einsum('ij,njk->nik',tr[:3,:3]/scale,cams[:,:3,:3])
        aligned[:,:3,3]=transform(cams[:,:3,3],tr)
        if previous is not None:
            if not np.allclose(aligned[0],anchor_camera,atol=1e-6):raise ValueError('Shared anchor pose drifted')
            aligned[0]=anchor_camera
        result['cameras']=aligned.tolist()
        result['repeated_anchor_pose_exact']=previous is not None
        result['initial_calibration_uncertainty']=previous is None
    write(out/'alignment.json',result)
    return result


def inspection(out, world, destination):
    """All selected views, old proxy, aligned depth and discrepancy, before segmentation."""
    out=Path(out); destination=Path(destination); destination.mkdir(parents=True,exist_ok=True)
    data=joint(out); alignment=read(out/'alignment.json'); images=read(out/'views.json')['images']
    if not alignment.get('cameras'):raise ValueError('No geometric inspection without alignment')
    cams=np.asarray(alignment['cameras']); h,w=data['depth'].shape[1:]
    raster=SurfaceRaster(destination/'raster_cache'); sheets=[]; diagnostics=[]
    for i,row in enumerate(images):
        k=data['intrinsic'][i]; observed=data['depth'][i]*alignment['scale']
        before,owner,ids=raster.world(world,k,(h,w),cams[i])
        valid=np.isfinite(before); proxy=np.full((h,w,3),245,np.uint8)
        colors=np.random.default_rng(0).integers(50,210,size=(max(len(ids),1),3),dtype=np.uint8)
        proxy[valid]=colors[owner[valid]]
        for j,key in enumerate(ids):
            yy,xx=np.nonzero(owner==j)
            if len(xx)>40:cv2.putText(proxy,str(j),(int(np.median(xx)),int(np.median(yy))),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        depth_image=cv2.applyColorMap(np.uint8(np.clip(observed/(alignment['scene_depth']*2),0,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1]
        error=np.abs(before-observed)/np.maximum(observed,1e-6)
        conflict=np.zeros((h,w,3),np.uint8);conflict[~valid]=[65,65,65]
        conflict[valid & (error<=.05)]=[60,180,90];conflict[valid & (error>.05)]=[240,90,45]
        confidence=data['confidence'][i]; conf=(confidence>=np.percentile(confidence,25))
        conflict[~conf]=[40,80,150]
        original=np.asarray(Image.open(row['path']).convert('RGB').resize((w,h)))
        strip=Image.new('RGB',(w*4,h+28),'white');draw=ImageDraw.Draw(strip)
        for j,(label,im) in enumerate([('observation',original),('old scene / IDs',proxy),('aligned depth',depth_image),('residual / unknown gray',conflict)]):
            strip.paste(Image.fromarray(im),(j*w,28));draw.text((j*w+3,5),f'view {i}: {label}',fill='black')
        path=destination/f'view_{i:02d}.jpg';strip.save(path,quality=90);sheets.append(path)
        diagnostics.append(dict(view=i,old_coverage=float(valid.mean()),
                            depth_agreement_fraction=float(np.mean(error[valid]<=.05)) if valid.any() else None))
    sheet=Image.new('RGB',(w*4,(h+28)*len(sheets)),'white')
    for i,p in enumerate(sheets):sheet.paste(Image.open(p),(0,i*(h+28)))
    sheet.save(destination/'overview.jpg',quality=92)
    write(destination/'inspection.json',dict(regions={str(i):key for i,key in enumerate(ids)},
        diagnostics=diagnostics,alignment=alignment,images=images,
        note='All window images shown before selecting regions; gray means unknown, blue means low depth confidence.'))
    return destination/'overview.jpg'
