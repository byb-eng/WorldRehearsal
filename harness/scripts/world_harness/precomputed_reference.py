"""Precomputed coarse references keyed by rendered geometry and exact cameras."""
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import time
import numpy as np
from PIL import Image, ImageDraw
from .core import read, write, sha, fingerprint, freeze_copy

POLICY='offline_reference_first_v1'

def geometry_key(world):
    """Ignore memory annotations, never ignore render-affecting world fields."""
    return fingerprint(dict(source=world['source'],bundle_sha256=world['bundle_sha256'],
        intrinsics=world['intrinsics'],render_scale=world['render_scale'],background=world['background'],
        objects={k:{n:v.get(n) for n in ('geometry','transform','visible','initial_bbox','label')}
                 for k,v in world['objects'].items()},
        spatial_reference={k:v for k,v in world['spatial_reference'].items()
                           if k not in ('tracks','dynamic_object_ids')} ,
        tracks=world['spatial_reference'].get('tracks',{}),
        dynamic_object_ids=world['spatial_reference'].get('dynamic_object_ids',[])))

def render_segment(world_path,cameras,folder):
    from .scene import BundleRenderer
    from .spatial_reference import layers_at
    from .reference_coverage import sample_contribution
    from .view_memory import project_visibility
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    world=read(world_path);cams=np.asarray(cameras,dtype=float)
    if cams.shape!=(124,4,4) or not np.isfinite(cams).all():raise ValueError('Expected exact WorldMark native124 camera path')
    identity=dict(policy=POLICY,geometry_key=geometry_key(world),camera_sha256=fingerprint(cams.tolist()),
                  frames=124,fps=24,resolution=[1344,768],world_sha256=sha(world_path))
    receipt_path=folder/'reference_manifest.json'
    if receipt_path.exists():
        old=read(receipt_path)
        for k,v in identity.items():
            if old[k]!=v:raise ValueError('Cached reference identity changed')
        for n,h in old['files_sha256'].items():
            if sha(folder/n)!=h:raise ValueError('Cached reference bytes changed')
        return old
    renderer=BundleRenderer(world,folder/'cache');started=time.monotonic()
    temp=folder/'reference.encoding.mp4'
    cmd=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','gray','-s','1344x768','-r','24','-i','pipe:0',
         '-an','-c:v','libx264','-threads','2','-crf','0','-pix_fmt','yuv420p',str(temp)]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE);coverage=[];samples=[0,62,123]
    try:
        for i,cam in enumerate(cams):
            layers_at(renderer,i);frame=renderer.frame(cam);process.stdin.write(frame.tobytes())
            if i in samples:
                Image.fromarray(frame).save(folder/f'reference_{i:03d}.png')
                coverage.append(dict(frame=i,**sample_contribution(renderer,cam,frame)))
    finally:process.stdin.close()
    if process.wait(timeout=120):raise RuntimeError('Reference encoding failed')
    temp.replace(folder/'reference.mp4')
    sheet=Image.new('RGB',(2016,410),'white');draw=ImageDraw.Draw(sheet)
    for j,i in enumerate(samples):
        sheet.paste(Image.open(folder/f'reference_{i:03d}.png').convert('RGB').resize((672,384)),(j*672,26))
        draw.text((j*672+8,4),f'Commanded frame {i}',fill='black')
    sheet.save(folder/'reference_preview.jpg',quality=94)
    write(folder/'view_projection.json',project_visibility(world,cams))
    np.savez_compressed(folder/'action_camera.npz',c2w=cams)
    grid=fingerprint([[a.tolist(),b.tolist()] for a,b in renderer.lines])
    names=['reference.mp4','reference_preview.jpg','view_projection.json','action_camera.npz']+[f'reference_{i:03d}.png' for i in samples]
    result=dict(identity,files_sha256={n:sha(folder/n) for n in names},reference_sha256=sha(folder/'reference.mp4'),
                base_grid_sha256=grid,coverage_samples=coverage,render_s=time.monotonic()-started,
                renderer='unchanged BundleRenderer and layers_at',review_status='pending',at=time.time())
    write(receipt_path,result);return result

def reuse_candidate(folder,request,planned,audit):
    """Return only a hash-bound approved reference with identical render inputs.

    State changes deliberately miss the cache and use the existing renderer.
    The normal prompt/memory agent remains mandatory downstream.
    """
    cache=request.get('precomputed_reference')
    if not cache:return None
    source=Path(cache);manifest=read(source/'reference_manifest.json');approved=read(source.parent/'ready.json')
    if approved['segments'].get(source.name)!=sha(source/'reference_manifest.json'):raise ValueError('Reference not covered by case approval')
    cams=np.load(request['camera'])['c2w']
    if manifest['geometry_key']!=geometry_key(planned) or manifest['camera_sha256']!=fingerprint(cams.tolist()):return None
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    for n,h in manifest['files_sha256'].items():
        if sha(source/n)!=h:raise ValueError('Approved reference changed')
        freeze_copy(source/n,folder/n)
    freeze_copy(source/'reference.mp4',folder/'reference_native.mp4')
    from .view_memory import project_visibility,POLICY as MEMORY_POLICY
    from .reference_coverage import POLICY as COVERAGE_POLICY
    write(folder/'planned_world.json',planned);write(folder/'object_compilation.json',audit)
    write(folder/'view_projection.json',project_visibility(planned,cams))
    result=dict(reference_sha256=manifest['reference_sha256'],native_reference_sha256=manifest['reference_sha256'],
        base_grid_sha256=manifest['base_grid_sha256'],boundary=audit,elapsed_s=0.,frames=len(cams),fps=24,
        native_resolution=[1344,768],backend_resolution=[request['width'],request['height']],
        renderer=manifest['renderer'],precomputed_reference=str(source),precomputed_manifest_sha256=sha(source/'reference_manifest.json'),
        spatial_anchor_coverage=dict(policy=COVERAGE_POLICY,samples=manifest['coverage_samples'],
            rendered_object_ids=[k for k,v in planned['objects'].items() if v['visible']]))
    if request.get('memory_policy'):
        if request['memory_policy']!=MEMORY_POLICY:raise ValueError('Unknown memory policy')
        result.update(memory_policy=MEMORY_POLICY,view_projection_sha256=sha(folder/'view_projection.json'))
    write(folder/'render_receipt.json',result);return result
