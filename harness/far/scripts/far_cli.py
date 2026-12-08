"""Offline shared-harness preparation and rendering; never submits video generation."""
import argparse
from pathlib import Path
import numpy as np
from far_agent import read,write
from far_background import sha
from far_state import Manager
from far_runtime import verify_release,attach

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['verify','prepare','render','controller'])
    p.add_argument('--root',type=Path);p.add_argument('--world',type=Path);p.add_argument('--image',type=Path)
    p.add_argument('--task',type=Path);p.add_argument('--scale-report',type=Path);p.add_argument('--segment',type=int,default=1)
    p.add_argument('--entry',type=Path)
    a,extra=p.parse_known_args();release=verify_release()
    if extra and a.mode!='controller':p.error('Unexpected arguments: '+' '.join(extra))
    if a.mode=='verify':print(release['policy']);return
    if a.mode=='controller':
        if not a.entry:p.error('controller needs --entry PATH and its arguments after --')
        from far_entry import run_entry
        return run_entry(a.entry,extra[1:] if extra[:1]==['--'] else extra)
    if not all([a.root,a.world,a.image,a.task]):p.error('root, world, image and task are required')
    settings=dict(policy='far_background_v2_harness',alpha=.2,scale_report=None if not a.scale_report else dict(path=str(a.scale_report.resolve()),sha256=sha(a.scale_report)))
    manager=Manager(a.root,settings);world=read(a.world);task=read(a.task)
    entries,state=manager.prepare(world,a.image,task)
    write(a.root/'prepared.json',dict(D=state['scale']['D'],roles={k:v['decision']['role'] for k,v in entries.items()},generation_calls=0))
    if a.mode=='prepare':print(a.root/'prepared.json');return
    from scene_harness.render import sized_renderer,reference_frame,encoder,finish
    cameras=np.asarray(task['segments'][a.segment-1]['cameras']);fps=task.get('fps',24)
    cache=a.root/f'render_{a.segment:03d}'/'cache';renderer=attach(sized_renderer,world,cache,448,256,manager,a.image,task,cameras)
    video=cache.parent/'reference.mp4';proc=encoder(video,448,256,fps,gray=True)
    from world_harness.spatial_reference import layers_at
    try:
        for pose in cameras:layers_at(renderer,0);proc.stdin.write(reference_frame(renderer,pose,(448,256)).tobytes())
    finally:finish(proc)
    print(video.resolve())

if __name__=='__main__':main()
