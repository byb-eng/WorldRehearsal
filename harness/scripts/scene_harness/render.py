"""Render replay comparisons and next-reference inputs without video generation."""
import argparse
import os
from copy import deepcopy
from pathlib import Path
import subprocess

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from world_harness.core import read, write, sha, fingerprint, freeze_copy
from world_harness.scene import BundleRenderer
from world_harness.spatial_reference import layers_at
from world_harness.video_color import frame_image, ACCURATE
from .store import SceneStore, verify_world
from .evidence import joint


def sized_renderer(world, cache, width, height):
    """Use the existing rasterizer at the requested pixel budget, with exact K scaling."""
    import interactive_reference
    interactive_reference.W=width;interactive_reference.H=height
    adjusted=deepcopy(world)
    canvas=world.get('reference_canvas',[1344,768]);sx=width/canvas[0];sy=height/canvas[1]
    transform=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    adjusted['intrinsics']=(transform@np.asarray(world['intrinsics'])).tolist()
    renderer=BundleRenderer(adjusted,cache,validate=False)
    renderer.native_intrinsic=np.asarray(world['intrinsics'])
    renderer.raster_size=(width,height)
    return renderer


def reference_frame(renderer, pose, output_size=None):
    """Keep the historical native scaffold raster independent of preview size.

    Geometry may use a smaller pixel budget; the grid always uses the original
    1344x768 camera and 2x AA, then area downsampling, never enlarged line widths.
    """
    import interactive_reference as legacy
    width,height=renderer.raster_size
    target=output_size or (width,height)
    previous_size=(legacy.W,legacy.H);previous_aa=renderer.aa
    try:
        legacy.W=width;legacy.H=height
        nearest=np.full((height*2,width*2),np.inf,np.float32)
        values=np.zeros_like(nearest);occupied=np.zeros_like(nearest,bool)
        for xyz,faces,gray in renderer.layers:
            if not len(faces):continue
            z=renderer.depth(xyz,faces,pose);take=np.isfinite(z)&(z<=nearest+1e-6)
            nearest[take]=z[take];values[take]=gray;occupied|=take
        alpha=cv2.resize(occupied.astype(np.float32),target,interpolation=cv2.INTER_AREA)
        value=cv2.resize(values,target,interpolation=cv2.INTER_AREA)
        legacy.W=1344;legacy.H=768
        renderer.aa=np.array([[2.,0,.5],[0,2.,.5],[0,0,1.]])@renderer.native_intrinsic
        grid=renderer.grid(pose)
        if target!=(1344,768):grid=cv2.resize(grid,target,interpolation=cv2.INTER_AREA)
        return np.rint(value+(1-alpha)*(255-grid)).astype(np.uint8)
    finally:
        legacy.W,legacy.H=previous_size;renderer.aa=previous_aa


def interpolate(sample_frames, cameras, count):
    samples=np.asarray(sample_frames);cameras=np.asarray(cameras);t=np.arange(count)
    result=np.repeat(np.eye(4)[None],count,axis=0)
    result[:,:3,:3]=Slerp(samples,Rotation.from_matrix(cameras[:,:3,:3]))(t).as_matrix()
    for j in range(3):result[:,j,3]=np.interp(t,samples,cameras[:,j,3])
    return result


def encoder(path,width,height,fps,gray=False):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    return subprocess.Popen([os.environ.get('HARNESS_FFMPEG','/usr/bin/ffmpeg'),'-v','error','-nostdin','-y','-f','rawvideo',
        '-pix_fmt','gray' if gray else 'rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0',
        '-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)


def finish(process):
    process.stdin.close()
    if process.wait()!=0:raise RuntimeError('Video encoding failed')


def run(config_path, task_config_path=None, output=None):
    config=read(config_path);root=Path(config['output']);store=SceneStore(root/'scene')
    export=Path(output) if output else root/'presentation_v2'
    destination=export/'comparison';destination.mkdir(parents=True,exist_ok=True)
    if (destination/'manifest.json').exists():raise ValueError('Use a fresh export destination; prior deliveries are immutable')
    from .style import Presentation
    presentation=Presentation(root,export,config['policy'])
    task=read(task_config_path) if task_config_path else None
    reference_cameras=np.asarray(task['segments'][0]['cameras']) if task else None
    receipts=[];width=448;height=256;fps=config['videos'][0]['fps']
    combined=encoder(destination/'three_rounds_scene_replay.mp4',width*3,height+32,fps)
    try:
        for n,item in enumerate(config['videos'],1):
            receipt=read(root/'rounds'/f't{n:03d}'/'complete.json')
            before=store.snapshot(receipt['parent'])['world'];after=store.snapshot(receipt['revision'])['world']
            before=presentation.world(before);after=presentation.world(after)
            write(export/'worlds'/f'before_t{n:03d}.json',before)
            write(export/'worlds'/f'after_t{n:03d}.json',after)
            out=root/'evidence'/f't{n:03d}';alignment=read(out/'alignment.json');data=joint(out)
            cams=np.asarray(alignment['cameras'])[1:6]
            poses=interpolate(config['policy']['frames'],cams,item['frames'])
            # The diagnostic compares worlds at identical estimated observation
            # cameras. It is not the conditioning video that generated this clip.
            observed_k=np.linalg.inv(data['source_to_processed'])@data['intrinsic'][1]
            diagnostic_worlds=[]
            for world in (before,after):
                world=deepcopy(world);verify_world(world)
                diagnostic_worlds.append(world)
            renderers=[sized_renderer(w,destination/f'cache_{n}_{i}',width,height) for i,w in enumerate(diagnostic_worlds)]
            with av.open(item['path']) as source:
                count=0
                for index,frame in enumerate(source.decode(video=0)):
                    observation=np.asarray(frame_image(frame,ACCURATE))
                    images=[observation]
                    for renderer in renderers:
                        layers_at(renderer,0);gray=reference_frame(renderer,poses[index]);images.append(cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB))
                    panel=np.full((height+32,width*3,3),255,np.uint8)
                    for j,(label,image) in enumerate(zip(['recorded generation','scene before update','scene after update'],images)):
                        panel[32:,j*width:(j+1)*width]=cv2.resize(image,(width,height))
                        cv2.putText(panel,f'R{n} {label}',(j*width+8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
                    combined.stdin.write(panel.tobytes());count+=1
                    if index in (0,item['frames']-1):
                        from PIL import Image
                        Image.fromarray(panel).save(destination/f'round_{n}_frame_{index:03d}.jpg')
            if count!=item['frames']:raise ValueError('Replay frame count changed')
            entry=dict(round=n,source_video_sha256=item['sha256'],before=receipt['parent'],after=receipt['revision'],
                comparison_camera='interpolated sampled observed poses; approximate between samples',
                comparison_intrinsic=after['intrinsics'],estimated_observation_intrinsic=observed_k.tolist(),
                per_window_intrinsic_override=False,comparison_is_actual_conditioning=False)
            if task is not None and n<len(task['segments']):
                from world_harness.reference_camera import continue_path,check
                original=np.asarray(task['segments'][n]['cameras']);start=reference_cameras[-1]
                next_cameras=continue_path(reference_cameras,original)
                continuity=check(reference_cameras,next_cameras,before['intrinsics'],after['intrinsics'])
                if not continuity['accepted']:raise ValueError('Prepared reference camera discontinuity')
                target=export/'next_reference'/f'after_t{n:03d}';target.mkdir(parents=True,exist_ok=True)
                renderer=sized_renderer(after,target/'cache',672,384)
                process=encoder(target/'reference.mp4',1344,768,fps,gray=True)
                for camera in next_cameras:
                    layers_at(renderer,0)
                    frame=reference_frame(renderer,camera,(1344,768))
                    process.stdin.write(frame.tobytes())
                finish(process)
                freeze_copy(out/f'generated_{config["policy"]["frames"][-1]:03d}.png',target/'initial.png')
                np.savez_compressed(target/'cameras.npz',planned=next_cameras,observed_previous_tail=cams[-1],previous_reference_tail=start,
                                    original_task_cameras=original,intrinsic=np.asarray(after['intrinsics']))
                info=dict(world_revision=receipt['revision'],world_sha256=fingerprint(after),
                    reference_sha256=sha(target/'reference.mp4'),initial_sha256=sha(target/'initial.png'),
                    task_config_sha256=sha(task_config_path),task_segment=n+1,
                    planned_start_equals_previous_reference_tail=bool(np.array_equal(next_cameras[0],start)),
                    observation_pose_does_not_reset_reference=True,reference_camera_continuity=continuity,
                    instruction=task['segments'][n]['instruction'],frames=len(next_cameras),fps=fps,
                    geometry_raster_size=[1344,768],grid_raster_size=[2688,1536],encoded_size=[1344,768],
                    style='four_tone_structure_lines_no_plain_ground_v1',
                    submitted=False,video_model_calls=0,
                    note='New conditioning input prepared by this harness. Historical replay video was not generated from it.')
                write(target/'manifest.json',info);entry['next_reference']=str(target/'reference.mp4')
                reference_cameras=next_cameras
            receipts.append(entry)
            print(f'Completed styled export round {n}',flush=True)
    finally:finish(combined)
    write(destination/'manifest.json',dict(video_sha256=sha(destination/'three_rounds_scene_replay.mp4'),
        frames=sum(v['frames'] for v in config['videos']),fps=fps,rounds=receipts,new_video_calls=0,
        scope='Offline scene-maintenance replay; not a causal online video-generation evaluation.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--task-config');p.add_argument('--output')
    a=p.parse_args();run(a.config,a.task_config,a.output)
