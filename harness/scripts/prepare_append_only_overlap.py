"""Reuse a completed clip and jointly reconstruct its opening/overlapping views.

No video-model inference. The GPU operation must run under the selected
generation service's canonical request lock, keeping that service resident.
"""
import argparse
from pathlib import Path
import sys

from world_harness.core import read, write, sha, freeze_copy

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/'.cache/vggt/VGGT-1B/860abec7937da0a4c03c41d3c269c366e82abdf9/model.safetensors'


def prepare(source, out):
    import av
    from PIL import Image, ImageDraw
    from world_harness.video_color import frame_image, ACCURATE
    out.mkdir(parents=True, exist_ok=True)
    original = source/'input/initial.png'
    video = source/'output/generated.mp4'
    request = dict(source=str(source), initial_sha256=sha(original), video_sha256=sha(video),
                   world=str(source/'reference/planned_world.json'),
                   world_sha256=sha(source/'reference/planned_world.json'), selected_frames=[0,30,61,92,123])
    if (out/'request.json').exists() and read(out/'request.json') != request:
        raise ValueError('Pilot source changed')
    write(out/'request.json',request)
    freeze_copy(original,out/'anchor.png')
    paths=[out/'anchor.png']; count=0
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            count+=1
            if index in request['selected_frames']:
                path=out/f'generated_{index:03d}.png'
                frame_image(frame,ACCURATE).save(path);paths.append(path)
    if count!=124:raise ValueError('Expected completed native124 clip')
    canvas=Image.new('RGB',(1008,440),'white');draw=ImageDraw.Draw(canvas)
    for i,path in enumerate(paths):
        with Image.open(path) as im:canvas.paste(im.convert('RGB').resize((336,192)),((i%3)*336,(i//3)*220+24))
        draw.text(((i%3)*336+5,(i//3)*220+5),path.stem,fill='black')
    canvas.save(out/'input_views.jpg')
    write(out/'views.json',dict(images=[dict(path=str(p),sha256=sha(p)) for p in paths],
        source_video_sha256=sha(video),future_segments_used=False,generated_views_are_hypotheses=True))


def load_model():
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0,str(ROOT/'vendor/vggt'))
    from vggt.models.vggt import VGGT
    if sha(WEIGHTS)!='f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e':raise ValueError('Wrong VGGT weights')
    torch.set_num_threads(4);torch.manual_seed(0)
    if torch.cuda.mem_get_info()[0]<30*1024**3:raise RuntimeError('Insufficient free GPU memory')
    model=VGGT(enable_point=False,enable_track=False).eval()
    weights=load_file(str(WEIGHTS),device='cpu')
    model.load_state_dict({k:v for k,v in weights.items() if not k.startswith(('point_head.','track_head.'))},strict=True,assign=True)
    return model.cuda()


def infer(out,model=None):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0,str(ROOT/'vendor/vggt'))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    torch.set_num_threads(4);torch.manual_seed(0)
    request=read(out/'views.json')
    for entry in request['images']:
        if sha(entry['path'])!=entry['sha256']:raise ValueError('View changed')
    if (out/'complete.json').exists():
        saved=read(out/'complete.json')
        if (sha(out/'joint_geometry.npz')!=saved['geometry_sha256']
                or sha(out/'views.json')!=saved['views_sha256']):
            raise ValueError('Geometry changed')
        return
    if model is None:
        write(out/'status.json',dict(stage='loading',views=len(request['images'])))
        model=load_model()
    elif torch.cuda.mem_get_info()[0]<24*1024**3:
        raise RuntimeError('Insufficient inference headroom beside resident VGGT')
    images=load_and_preprocess_images([r['path'] for r in request['images']],mode='crop')
    if tuple(images.shape[1:])!=(3,294,518):raise ValueError('Unexpected image transform')
    write(out/'status.json',dict(stage='joint_inference',views=len(images)))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        prediction=model(images.cuda())
        extrinsic,intrinsic=pose_encoding_to_extri_intri(prediction['pose_enc'],images.shape[-2:])
    np.savez_compressed(out/'joint_geometry.npz',
        depth=prediction['depth'][0,...,0].float().cpu().numpy(),
        confidence=prediction['depth_conf'][0].float().cpu().numpy(),
        w2c=extrinsic[0].float().cpu().numpy(),intrinsic=intrinsic[0].float().cpu().numpy(),
        source_to_processed=np.array([[518/1344,0,(518/1344-1)/2],[0,294/768,(294/768-1)/2],[0,0,1]]))
    write(out/'complete.json',dict(geometry_sha256=sha(out/'joint_geometry.npz'),
        views_sha256=sha(out/'views.json'),code_sha256=sha(__file__),weights_sha256='f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e',
        geometry_scale='arbitrary joint scale; not yet registered to frozen world',
        stage='joint_reconstruction_complete',video_model_calls=0))
    write(out/'status.json',dict(stage='joint_reconstruction_complete'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','infer']);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.source.resolve(),args.output.resolve())
    else:infer(args.output.resolve())
