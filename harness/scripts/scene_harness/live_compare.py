"""Compare actual conditioning and actual generated outputs of a live run."""
import argparse
from pathlib import Path
import av
import cv2
import numpy as np
from PIL import Image
from world_harness.core import read,write,sha
from world_harness.video_color import frame_image,ACCURATE
from .render import encoder,finish


def run(root,through,output):
    root=Path(root).resolve();output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'manifest.json').exists():raise ValueError('Use a fresh comparison destination')
    from .fresh import is_fresh
    reused_first=not is_fresh(root)
    regeneration=read(root/'regeneration.json') if (root/'regeneration.json').exists() else None
    rows=[]
    for number in range(1,through+1):
        folder=root/f't{number:03d}'
        if number==1 and reused_first:
            record=read(folder/'replay.json');reference=folder/'historical_reference.mp4';video=folder/'generated.mp4'
            expected_reference=record['historical_reference_sha256'];expected_video=record['generated_sha256'];job_id=read(Path(record['source'])/'output/job.json')['id']
        else:
            record=read(folder/'input/manifest.json');reference=folder/'input/reference.mp4';video=folder/'output/generated.mp4'
            expected_reference=record['files_sha256']['reference.mp4'];expected_video=read(folder/'output/complete.json')['sha256'];job_id=read(folder/'output/job.json')['id']
        if sha(reference)!=expected_reference or sha(video)!=expected_video:raise ValueError('Actual source video identity changed')
        rows.append(dict(round=number,reference=str(reference),generation=str(video),reference_sha256=expected_reference,
                         generation_sha256=expected_video,job_id=job_id,reused=(number<regeneration['segment'] if regeneration else number==1 and reused_first)))
    fps=read(root/'t001/plan.json')['fps'];process=encoder(output/'reference_generation.mp4',1344,416,fps);total=0;boundary=[]
    try:
        for row in rows:
            expected=read(root/f't{row["round"]:03d}'/'plan.json')['frames']
            with av.open(row['reference']) as ref,av.open(row['generation']) as gen:
                ri=iter(ref.decode(video=0));gi=iter(gen.decode(video=0));count=0
                while True:
                    a=next(ri,None);b=next(gi,None)
                    if a is None and b is None:break
                    if a is None or b is None:raise ValueError('Conditioning/output frame count differs')
                    panel=np.full((416,1344,3),255,np.uint8)
                    for j,(label,frame) in enumerate([('ACTUAL REFERENCE',a),('GENERATED VIDEO',b)]):
                        panel[32:,j*672:(j+1)*672]=cv2.resize(np.asarray(frame_image(frame,ACCURATE)),(672,384),interpolation=cv2.INTER_AREA)
                        cv2.putText(panel,f'R{row["round"]} {label}',(j*672+8,23),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
                    process.stdin.write(panel.tobytes())
                    if count in np.linspace(0,expected-1,5,dtype=int):Image.fromarray(panel).save(output/f'round_{row["round"]}_frame_{count:03d}.jpg')
                    if count in (0,expected-1):boundary.append(panel.copy())
                    count+=1;total+=1
                if count!=expected:raise ValueError('Unexpected native video length')
    finally:finish(process)
    Image.fromarray(np.concatenate(boundary,axis=0)).save(output/'boundaries.jpg',quality=94)
    write(output/'manifest.json',dict(sources=rows,frames=total,fps=fps,video_sha256=sha(output/'reference_generation.mp4'),
        actual_conditioning=True,retimed=False,trimmed=False,scope=('Explicit regeneration with reused prefix and maintained world including prior-attempt evidence.' if regeneration else 'One additional case; first clip reused, subsequent clips generated from this run inputs.' if reused_first else 'One additional case; every shown clip newly generated from this run inputs; no historical generated clip reused.')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--through',type=int,default=2);p.add_argument('--output',required=True)
    a=p.parse_args();run(a.root,a.through,a.output)
