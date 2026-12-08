"""GPU-node tools for the integrated controller; never invokes an agent itself."""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from world_harness.core import read, write, sha, fingerprint, freeze_copy
from world_harness.integrated import assert_boundary, compile_objects


def inventory(base, world, camera):
    from world_harness.scene import validate_bundle
    from world_harness.spatial_reference import actor_ids, actor_surface, deduplicate_actors
    root,_ = validate_bundle(base)
    actors, aliases = deduplicate_actors(base, root, actor_ids(base))
    result=[]
    for key,item in world['objects'].items():
        data=np.load(root/item['geometry']['path']);points=data['xyz']
        if key in actors:points,_,_=actor_surface(base,root,key)
        tr=np.asarray(item['transform']);points=points@tr[:3,:3].T+tr[:3,3]
        local=(points-camera[:3,3])@camera[:3,:3]
        width=float(np.quantile(local[:,0],.95)-np.quantile(local[:,0],.05))
        result.append(dict(id=key,label=item['label'],original_bbox=item['initial_bbox'],
                           centroid_world=points.mean(0).tolist(),visible_width_relative=width,
                           observed_mobility=item.get('observed_mobility','unspecified'),
                           original_visible=item['visible'],renderer_alias_of=aliases.get(key),
                           placement_basis='current coarse-world hypothesis, not measured generated pose'))
    return result


def evidence(folder, request):
    from world_harness.scene import validate_bundle
    base=read(request['base_world']);world=read(request['world']);assert_boundary(base,world)
    cams=np.load(request['camera'])['c2w'];root,_=validate_bundle(base)
    objects=inventory(base,world,cams[0])
    folder.mkdir(parents=True,exist_ok=True)
    im=Image.open(root/'initial.png').convert('RGB');draw=ImageDraw.Draw(im)
    for item in objects:
        x0,y0,x1,y1=item['original_bbox'];draw.rectangle((x0,y0,x1,y1),outline='red',width=2)
        draw.text((x0,max(0,y0-15)),item['id'],fill='red',stroke_width=1,stroke_fill='white')
    im.save(folder/'original_object_ids.jpg',quality=94)
    write(folder/'inventory.json',dict(objects=objects,world_sha256=fingerprint(world),
                                      camera_start=cams[0].tolist(),camera_end=cams[-1].tolist(),frames=len(cams)))


def render(folder, request):
    from world_harness.scene import BundleRenderer
    from world_harness.spatial_reference import layers_at
    base=read(request['base_world']);world=read(request['world'])
    plan=read(request['plan']);evidence=read(request['evidence'])
    planned,audit=compile_objects(base,world,plan,evidence)
    cams=np.load(request['camera'])['c2w']
    if fingerprint(cams.tolist()) != evidence['frozen']['cameras_sha256']:
        raise ValueError('Camera changed after planning')
    if request.get('precomputed_reference'):
        from world_harness.precomputed_reference import reuse_candidate
        cached=reuse_candidate(folder,request,planned,audit)
        if cached is not None:return
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/'planned_world.json',planned);write(folder/'object_compilation.json',audit)
    baseline=BundleRenderer(base,folder/'base_cache')
    renderer=BundleRenderer(planned,folder/'render_cache')
    # Object selection/transforms must not change automatic far-grid extents.
    renderer.lines=deepcopy(baseline.lines)
    grid_hash=fingerprint([[a.tolist(),b.tolist()] for a,b in renderer.lines])
    started=time.monotonic()
    cmd=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','gray','-s','1344x768',
         '-r','24','-i','pipe:0','-an','-c:v','libx264','-threads','2','-crf','0',
         '-pix_fmt','yuv420p',str(folder/'reference_native.mp4')]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    samples=sorted(set([0,len(cams)//2,len(cams)-1]));coverage_samples=[]
    try:
        for i,cam in enumerate(cams):
            layers_at(renderer,i);frame=renderer.frame(cam);p.stdin.write(frame.tobytes())
            if i in samples:
                Image.fromarray(frame).save(folder/f'reference_{i:03d}.png')
                from world_harness.reference_coverage import sample_contribution
                coverage_samples.append(dict(frame=i,**sample_contribution(renderer,cam,frame)))
    finally:p.stdin.close()
    if p.wait():raise RuntimeError('Reference encoding failed')
    width,height=request['width'],request['height']
    if (width,height)==(1344,768):freeze_copy(folder/'reference_native.mp4',folder/'reference.mp4')
    else:
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(folder/'reference_native.mp4'),'-vf',
                        f'scale={width}:{height}:flags=lanczos','-c:v','libx264','-crf','0',
                        str(folder/'reference.mp4')],check=True)
    sheet=Image.new('RGB',(672*len(samples),410),'white');draw=ImageDraw.Draw(sheet)
    for j,index in enumerate(samples):
        draw.text((j*672+8,4),f'COMMANDED reference frame {index}',fill='black')
        sheet.paste(Image.open(folder/f'reference_{index:03d}.png').convert('RGB').resize((672,384)),(j*672,26))
    sheet.save(folder/'reference_preview.jpg',quality=92)
    receipt=dict(reference_sha256=sha(folder/'reference.mp4'),
        native_reference_sha256=sha(folder/'reference_native.mp4'),base_grid_sha256=grid_hash,
        boundary=audit,elapsed_s=time.monotonic()-started,frames=len(cams),fps=24,
        native_resolution=[1344,768],backend_resolution=[width,height],renderer='unchanged BundleRenderer and layers_at')
    from world_harness.reference_coverage import POLICY as COVERAGE_POLICY
    receipt['spatial_anchor_coverage']=dict(policy=COVERAGE_POLICY,samples=coverage_samples,
        rendered_object_ids=[k for k,v in planned['objects'].items() if v['visible']],
        note='Actual object pixels versus identical grid; positive coverage alone does not establish recognizable anchors')
    if request.get('memory_policy'):
        from world_harness.view_memory import POLICY, project_visibility
        if request['memory_policy'] != POLICY:raise ValueError('Unknown memory policy')
        projection=project_visibility(planned,cams)
        write(folder/'view_projection.json',projection)
        receipt.update(memory_policy=POLICY,view_projection_sha256=sha(folder/'view_projection.json'))
    write(folder/'render_receipt.json',receipt)


def generate(folder, request):
    """One durable call; ambiguous interrupted submissions are never duplicated."""
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        done=read(folder/'complete.json')
        if sha(folder/'generated.mp4')!=done['sha256']:raise ValueError('Completed output changed')
        return
    inputs=Path(request['inputs']);approval=read(request['approval'])
    if not approval['result']['ready_for_generation']:raise ValueError('Agent preflight did not pass')
    for name,digest in request['input_sha256'].items():
        if sha(inputs/name)!=digest:raise ValueError('Frozen generation input changed')
    if request.get('local_vlm_required'):
        from world_harness.local_vlm import verify_supervision
        binding_path=Path(request['local_vlm_supervision'])
        if sha(binding_path)!=request['local_vlm_supervision_sha256']:
            raise ValueError('Local VLM supervision receipt changed')
        verify_supervision(binding_path.parent,read(binding_path),['plan'] if request.get('reference_execution_policy') else ['plan','reference_coverage'])
    if request.get('reference_execution_policy'):
        from world_harness.single_edit_reference import verify_runtime
        verify_runtime(inputs.parent,request)
    if request.get('reference_coverage_policy'):
        from world_harness.reference_coverage import POLICY as COVERAGE_POLICY
        if request['reference_coverage_policy']!=COVERAGE_POLICY:
            raise ValueError('Unknown reference coverage policy')
        if sha(request['reference_coverage'])!=request['reference_coverage_sha256']:
            raise ValueError('Reference coverage receipt changed')
        coverage=read(request['reference_coverage'])
        if (coverage['policy']!=COVERAGE_POLICY or
            coverage['reference_sha256']!=request['input_sha256']['reference.mp4'] or
            coverage['result']['decision'] not in ('usable','unobserved_view')):
            raise ValueError('Reference coverage approval does not cover this actual input')
    reviewed_inputs=read(request['review_request'])['input_sha256']
    if reviewed_inputs != request['reviewed_input_sha256'] or any(
        request['input_sha256'].get(n)!=h for n,h in reviewed_inputs.items()):
        raise ValueError('Preflight input binding mismatch')
    if sha(request['review_request'])!=approval['request_sha256']:
        raise ValueError('Agent approval belongs to another request')
    expected_prompt=approval['result']['segment_prompt']
    if request['backend']=='ltx':
        expected_prompt=expected_prompt.replace('<Picture 1>','the starting photograph').replace('<Video 1>','the supplied geometry reference video')
    if (inputs/'prompt.txt').read_text()!=expected_prompt+'\n':raise ValueError('Prompt differs from agent preflight')
    if request.get('memory_policy'):
        from world_harness.view_memory import verify_submission
        verify_submission(request)
    elif read(request['review_request']).get('memory_policy'):
        raise ValueError('Scoped prompt requires its matching memory policy and guard')
    if request['backend']=='h3':
        from world_harness.mbench_inference import run_once
        run_once(inputs,folder,Path(request['worker']),frames=request['frames'],seed=request['seed'],
                 memory=request.get('memory_image'),guide=True)
        return
    runtime=Path(request['runtime']);models=Path('/mnt/data/models/LTX-2.5')
    for manifest_path in [models/'download_manifest.json',models/'loras/layout-to-render/download_manifest.json']:
        manifest=read(manifest_path)
        if not manifest.get('verified'):raise ValueError('Unverified model manifest')
        for row in manifest['files']:
            f=Path(manifest['destination'])/row['path'];receipt=read(str(f)+'.ready.json')
            if f.stat().st_size!=row['bytes'] or receipt['sha256']!=row['sha256']:raise ValueError('Model receipt mismatch')
    with (runtime/'integrated_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()
        if len(gpu)!=1 or int(gpu[0])>500:raise RuntimeError('GPU busy; no submission made')
        if (folder/'submitting.json').exists():raise RuntimeError('Interrupted/failed call; no automatic resubmission')
        args=[str(runtime/'.venv/bin/python'),'-u','-m','ltx_pipelines.ic_lora']
        names={'transformer':'diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors',
          'text-encoder':'text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors',
          'video-vae':'vae/ltx-2.5-video-vae-bf16.safetensors','audio-vae':'vae/ltx-2.5-audio-vae-bf16.safetensors',
          'spatial-upsampler':'latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors'}
        for key,name in names.items():
            path=models/name;receipt=read(str(path)+'.ready.json')
            if not receipt.get('sha256'):raise ValueError('Missing verified model receipt')
            args += ['--'+key+'-path',str(path)]
        args += ['--lora',str(models/'loras/layout-to-render/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors'),'1.0',
                 '--video-conditioning',str(inputs/'reference.mp4'),'1.0','--stage-2-ic-lora',
                 '--image',str(inputs/'initial.png'),'0','1.0','--prompt',(inputs/'prompt.txt').read_text(),
                 '--width',str(request['width']),'--height',str(request['height']),
                 '--num-frames',str(request['frames']),'--frame-rate','24','--seed',str(request['seed']),
                 '--offload','cpu','--output-path',str(folder/'generated.mp4')]
        write(folder/'submitting.json',dict(at=time.time(),argv=args,request_sha256=fingerprint(request)))
        started=time.monotonic();env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='0'
        env['PATH']=str(runtime/'.venv/bin')+':'+env['PATH'];env['TOKENIZERS_PARALLELISM']='false'
        with (folder/'inference.log').open('w') as log:
            p=subprocess.Popen(args,stdout=log,stderr=log,env=env,cwd=runtime)
            write(folder/'process.json',dict(pid=p.pid));rc=p.wait()
        if rc:raise RuntimeError(f'LTX failed {rc}; output retained, no retry')
        from world_harness.mbench_inference import probe
        expected=dict(width=request['width'],height=request['height'],frames=request['frames'],fps=24.)
        if probe(folder/'generated.mp4')!=expected:raise ValueError('Output protocol mismatch')
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(folder/'generated.mp4'),'-f','null','-'],check=True)
        write(folder/'complete.json',dict(sha256=sha(folder/'generated.mp4'),probe=expected,
                                         inference_s=time.monotonic()-started,attempts=1,quality_review='pending'))


def preview(folder, request):
    import av
    from world_harness.video_color import LEGACY, frame_image, runtime_record, validate_policy
    policy=validate_policy(request.get('rgb_decode_policy',LEGACY))
    out=folder;out.mkdir(parents=True,exist_ok=True)
    with av.open(request['video']) as source:frames=[frame_image(f,policy) for f in source.decode(video=0)]
    if not frames:raise ValueError('Generated video contains no decoded frames')
    indices=list(range(0,len(frames),max(1,(len(frames)-1)//8)))
    if indices[-1]!=len(frames)-1:indices.append(len(frames)-1)
    sheet=Image.new('RGB',(672*3,410*((len(indices)+2)//3)),'white');draw=ImageDraw.Draw(sheet)
    for j,i in enumerate(indices):
        x,y=(j%3)*672,(j//3)*410;draw.text((x+8,y+4),f'GENERATED {i} / {i/24:.2f}s',fill='black')
        sheet.paste(frames[i].resize((672,384)),(x,y+26))
    sheet.save(out/'generated_preview.jpg',quality=94);frames[-1].save(out/'generated_last.png')
    write(out/'preview_receipt.json',dict(decoded_frames=len(frames),reviewed_samples=indices,
        video_sha256=sha(request['video']),last_png_sha256=sha(out/'generated_last.png'),
        **runtime_record(policy)))


def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['evidence','render','generate','preview'])
    p.add_argument('--request',type=Path,required=True);p.add_argument('--folder',type=Path,required=True)
    a=p.parse_args();request=read(a.request)
    try:
        globals()[a.operation](a.folder,request)
        write(a.request.with_suffix('.done.json'),dict(status='completed',request_sha256=sha(a.request)))
    except Exception as e:
        write(a.request.with_suffix('.done.json'),dict(status='failed',error=repr(e),request_sha256=sha(a.request)))
        raise


if __name__=='__main__':main()
