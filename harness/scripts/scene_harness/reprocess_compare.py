"""Pair sequentially rebuilt references with recorded videos, explicitly offline."""
import argparse
from pathlib import Path
import av
import cv2
import numpy as np
from PIL import Image
from world_harness.core import read,write,sha
from world_harness.video_color import frame_image,ACCURATE
from .render import encoder,finish
from .store import SceneStore


def run(root,through,output):
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'manifest.json').exists():raise FileExistsError('Use a new comparison output')
    config=read(root/'config.json');rows=[];store=SceneStore(root/'scene')
    from .fresh import is_fresh
    rebuilt=is_fresh(root)
    for n in range(1,through+1):
        ref=root/f't{n:03d}'/('historical_reference.mp4' if n==1 and not rebuilt else 'input/reference.mp4')
        if n==1 and not rebuilt:
            initial=read(root/'t001/replay.json')
            if sha(ref)!=initial['historical_reference_sha256']:raise ValueError('Initial reference changed')
            revision=read(root/'scene/initial.json')['revision']
        else:
            plan=read(root/f't{n:03d}'/'plan.json');revision=plan['scene_revision']
            if store.snapshot(revision)['round']!=n-1:raise ValueError('Reference uses the wrong observation round')
            manifest=read(root/f't{n:03d}'/'input/manifest.json')
            if sha(ref)!=manifest['files_sha256']['reference.mp4']:raise ValueError('Rebuilt reference changed')
        video=config['videos'][n-1]
        if sha(video['path'])!=video['sha256']:raise ValueError('Recorded video changed')
        rows.append(dict(round=n,reference=str(ref),reference_sha256=sha(ref),scene_revision=revision,
            last_observation_used=n-1,recorded_generation=video['path'],generation_sha256=video['sha256'],
            actual_conditioning=n==1 and not rebuilt))
    process=encoder(output/'reference_generation.mp4',1344,432,24);total=0;boundaries=[]
    try:
        for row in rows:
            with av.open(row['reference']) as rc,av.open(row['recorded_generation']) as gc:
                refs=iter(rc.decode(video=0));gens=iter(gc.decode(video=0));count=0
                while True:
                    a=next(refs,None);b=next(gens,None)
                    if a is None and b is None:break
                    if a is None or b is None:raise ValueError('Frame count mismatch')
                    panel=np.full((432,1344,3),255,np.uint8)
                    for j,(label,frame) in enumerate([('SEQUENTIAL REFERENCE',a),('RECORDED GENERATION',b)]):
                        panel[48:,672*j:672*(j+1)]=cv2.resize(np.asarray(frame_image(frame,ACCURATE)),(672,384),interpolation=cv2.INTER_AREA)
                        cv2.putText(panel,f'R{row["round"]} {label}',(672*j+8,19),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,0),1)
                    cv2.putText(panel,'OFFLINE REPLAY | reference uses previous rounds only; recorded video was not regenerated',(8,39),cv2.FONT_HERSHEY_SIMPLEX,.43,(70,70,70),1)
                    process.stdin.write(panel.tobytes())
                    if count in (0,30,61,92,123):Image.fromarray(panel).save(output/f'round_{row["round"]}_frame_{count:03d}.jpg')
                    if count in (0,123):boundaries.append(panel)
                    count+=1;total+=1
                if count!=config['videos'][row['round']-1]['frames']:raise ValueError('Unexpected frame count')
    finally:finish(process)
    Image.fromarray(np.concatenate(boundaries,axis=0)).save(output/'boundaries.jpg',quality=94)
    write(output/'manifest.json',dict(sources=rows,frames=total,fps=24,sha256=sha(output/'reference_generation.mp4'),
        sequential_updates=True,final_world_backfilled=False,new_video_model_calls=0,
        actual_conditioning=False,retimed=False,general_method_validated=False))
    return output/'reference_generation.mp4'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--through',type=int,default=3);p.add_argument('--output',required=True)
    a=p.parse_args();print(run(a.root,a.through,a.output))
