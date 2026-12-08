"""Prepare and submit a real continuation from the published persistent scene.

One durable model job per segment. Actual previous reference cameras determine
the next reference start; generated-tail images supply appearance, not a reset.
"""
import argparse
from pathlib import Path
import av
import numpy as np
from world_harness.core import read,write,sha,fingerprint,freeze_copy
from world_harness.reference_camera import previous_reference,continue_path,check,require_generation_contract
from world_harness.spatial_reference import layers_at
from world_harness.video_color import frame_image,ACCURATE
from .store import SceneStore
from .render import sized_renderer,reference_frame,encoder,finish


def import_camera(task_case,folder):
    """Import legacy reference poses only when bound to the rendered reference."""
    task_case=Path(task_case);folder=Path(folder);source=task_case/'t01'
    saved=source/'reference/action_camera.npz';target=folder/'historical_camera.npz'
    if saved.exists():
        freeze_copy(saved,target)
        return [dict(path=str(saved),sha256=sha(saved))]
    cfg_path=task_case/'config.json';projection_path=source/'reference/view_projection.json'
    receipt_path=source/'reference/render_receipt.json';world_path=source/'reference/planned_world.json'
    receipt=read(receipt_path);projection=read(projection_path);world=read(world_path)
    cameras=read(cfg_path)['segments'][0]['cameras']
    if receipt['reference_sha256']!=sha(source/'input/reference.mp4') or receipt['view_projection_sha256']!=sha(projection_path):
        raise ValueError('Legacy reference rendering receipt changed')
    if projection['cameras_sha256']!=fingerprint(cameras) or projection['world_sha256']!=fingerprint(world):
        raise ValueError('Legacy reference poses/world do not match rendering receipt')
    if target.exists():
        with np.load(target) as old:
            if not np.array_equal(old['c2w'],cameras) or not np.array_equal(old['intrinsic'],world['intrinsics']):
                raise ValueError('Imported historical camera changed')
    else:
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,c2w=np.asarray(cameras),intrinsic=np.asarray(world['intrinsics']))
    return [dict(path=str(p),sha256=sha(p)) for p in (cfg_path,projection_path,receipt_path,world_path)]


def bootstrap(root,task_case):
    """Import the first completed segment required by real continuation."""
    from .fresh import is_fresh,bootstrap as bootstrap_fresh
    if is_fresh(root):return bootstrap_fresh(root,task_case)
    root=Path(root).resolve();task_case=Path(task_case).resolve();cfg=read(root/'config.json')
    source=task_case/'t01';folder=root/'t001';item=cfg['videos'][0]
    if sha(source/'output/generated.mp4')!=item['sha256']:
        raise ValueError('First video does not belong to the supplied task case')
    if sha(source/'input/initial.png')!=sha(cfg['initial_image']):
        raise ValueError('Initial scene image and task case differ')
    if sha(source/'reference/planned_world.json')!=sha(cfg['base_world']):
        raise ValueError('Initial scene world and task case differ')
    for src,name in ((Path(item['path']),'generated.mp4'),(source/'input/reference.mp4','historical_reference.mp4'),
                     (source/'input/initial.png','initial.png')):
        freeze_copy(src,folder/name)
    camera_sources=import_camera(task_case,folder)
    with av.open(str(folder/'generated.mp4')) as stream:
        count=0
        for frame in stream.decode(video=0):last=frame_image(frame,ACCURATE);count+=1
    if count!=item['frames']:raise ValueError('First video frame count changed')
    from PIL import Image
    if (folder/'last.png').exists():
        if not np.array_equal(np.asarray(Image.open(folder/'last.png').convert('RGB')),np.asarray(last)):
            raise ValueError('Imported first tail differs')
    else:last.save(folder/'last.png')
    record=dict(source=str(source),generated_sha256=item['sha256'],
        historical_reference_sha256=sha(source/'input/reference.mp4'),
        historical_camera_source_sha256=sha(folder/'historical_camera.npz'),camera_import_sources=camera_sources,
        world_sha256=sha(cfg['base_world']),new_model_calls=0)
    if (folder/'replay.json').exists():
        old=read(folder/'replay.json')
        if any(old.get(k)!=record[k] for k in ('generated_sha256','historical_reference_sha256')):
            raise ValueError('Initial import identity changed')
    else:write(folder/'replay.json',record)


def prepare(root,task_case,number):
    from .workflow import verify as verify_workflow
    verify_workflow(root)
    root=Path(root).resolve();task_case=Path(task_case).resolve();folder=root/f't{number:03d}'
    revision,record=SceneStore(root/'scene').current()
    if record['round']!=number-1:raise ValueError('Previous observation is not finalized')
    world=record['world'];task=read(task_case/'config.json')['segments'][number-1]
    previous,k,source=previous_reference(root,number,world['intrinsics'])
    cameras=np.asarray(task['cameras']) if number==1 else continue_path(previous,task['cameras']);continuity=check(previous,cameras,k,world['intrinsics'])
    if not continuity['accepted']:raise ValueError('Reference camera discontinuity')
    initial=Path(read(root/'config.json')['initial_image']) if number==1 else root/f't{number-1:03d}'/'last.png'
    plan=dict(policy='persistent_scene_causal_continuation_v1',scene_revision=revision,world_sha256=fingerprint(world),
        reference_intrinsic=world['intrinsics'],cameras=cameras.tolist(),initial_sha256=sha(initial),instruction=task['instruction'],
        frames=len(cameras),fps=read(task_case/'config.json').get('fps',24),task_case=str(task_case),task_config_sha256=sha(task_case/'config.json'))
    if (folder/'plan.json').exists() and read(folder/'plan.json')!=plan:raise ValueError('Frozen live plan changed')
    write(folder/'plan.json',plan);write(folder/'world_before.json',world)
    if (root/'regeneration.json').exists():
        regeneration=read(root/'regeneration.json')
        if number==regeneration['segment']:
            if (sha(initial)!=regeneration['original_initial_sha256'] or
                    fingerprint(cameras.tolist())!=regeneration['original_camera_sha256']):
                raise ValueError('Regeneration must preserve the original opening frame and camera path')
    write(folder/'reference_camera_continuity.json',dict(continuity,sources=[source]))
    inputs=folder/'input';reference=folder/'reference';reference.mkdir(parents=True,exist_ok=True)
    if not (reference/'render.json').exists():
        canvas=tuple(world.get('reference_canvas',[1344,768]))
        renderer=sized_renderer(world,reference/'cache',*canvas)
        process=encoder(reference/'reference.mp4',*canvas,plan['fps'],gray=True)
        try:
            for i,camera in enumerate(cameras):
                layers_at(renderer,0);frame=reference_frame(renderer,camera,canvas);process.stdin.write(frame.tobytes())
                if i in (0,len(cameras)-1):
                    from PIL import Image
                    Image.fromarray(frame).save(reference/f'view_{i:03d}.png')
        finally:finish(process)
        write(reference/'render.json',dict(identity=dict(cameras_sha256=fingerprint(cameras.tolist()),world_sha256=fingerprint(world)),
            files={p.name:sha(p) for p in reference.iterdir() if p.suffix in ('.png','.mp4')}))
    rendered=read(reference/'render.json')
    if rendered['identity']['world_sha256']!=fingerprint(world) or rendered['identity']['cameras_sha256']!=fingerprint(cameras.tolist()):
        raise ValueError('Frozen reference differs from live plan')
    for name,digest in rendered['files'].items():
        if sha(reference/name)!=digest:raise ValueError('Frozen reference changed')
    freeze_copy(initial,inputs/'initial.png');freeze_copy(reference/'reference.mp4',inputs/'reference.mp4')
    if (root/'regeneration.json').exists():
        regeneration=read(root/'regeneration.json')
        if number==regeneration['segment'] and regeneration.get('mode')=='prompt_only':
            if sha(inputs/'reference.mp4')!=regeneration['original_reference_sha256']:
                raise ValueError('Prompt-only regeneration must preserve exact reference bytes')
    from .conditioning import enabled,prepare as prepare_conditions
    conditioning=None
    if enabled(root):
        conditioning=prepare_conditions(root,number)
    else:
        prompt=('subject_definitions:\n<Picture 1> is the actual final frame of the previous generated segment. '
            '<Video 1> specifies coarse spatial layout and camera motion. Gray shading, grid and lines are geometry guides.\n\n'
            'summary:\n'+task['instruction']+'\n\ndetailed_description:\nContinue the same scene from <Picture 1>. '
            'Follow the camera motion in <Video 1> with unchanged field of view. Preserve established scene identity and placement. '
            'Newly visible regions may appear naturally. Missing proxy geometry is unknown, not a hole in a real surface. '
            'Keep photographic appearance; do not copy the scaffold grid.\n\noverall_soundscape:\nN/A\nnon_diegetic_music:\nN/A\n')
        if (inputs/'prompt.txt').exists() and (inputs/'prompt.txt').read_text()!=prompt:raise ValueError('Frozen prompt changed')
        (inputs/'prompt.txt').write_text(prompt)
    manifest=dict(scene_revision=revision,plan_sha256=sha(folder/'plan.json'),
        source_previous_tail_sha256=sha(initial),reference_camera_continuity=dict(path=str(folder/'reference_camera_continuity.json'),
        sha256=sha(folder/'reference_camera_continuity.json')),
        files_sha256={name:sha(inputs/name) for name in ('initial.png','reference.mp4','prompt.txt')})
    if conditioning:manifest['conditioning']=conditioning
    from .conditioning import frozen
    frozen(inputs/'manifest.json',manifest)
    print('PREPARED',inputs,flush=True)


def authorize(root,number,worker):
    from .workflow import verify as verify_workflow
    verify_workflow(root)
    root=Path(root).resolve();folder=root/f't{number:03d}';plan=read(folder/'plan.json');manifest=read(folder/'input/manifest.json')
    revision,record=SceneStore(root/'scene').current()
    if revision!=plan['scene_revision'] or fingerprint(record['world'])!=plan['world_sha256']:raise ValueError('World advanced before generation')
    require_generation_contract(root,number,plan,manifest)
    initial=Path(read(root/'config.json')['initial_image']) if number==1 else root/f't{number-1:03d}'/'last.png'
    if sha(initial)!=manifest['source_previous_tail_sha256']:raise ValueError('Previous generated tail changed')
    if any(host in str(worker) for host in ('lyg0241','lyg0270','lyg0169')):raise ValueError('Retired compute host')
    for name,digest in manifest['files_sha256'].items():
        if sha(folder/'input'/name)!=digest:raise ValueError('Live generation input changed')
    if read(root/'controller_config.json').get('execution_mode')!='live_closed_loop':
        raise ValueError('Recorded replay cannot submit video inference')
    from .conditioning import enabled,verify
    memory=None
    if enabled(root) or manifest.get('conditioning') or (folder/'conditioning_request.json').exists():
        binding=manifest.get('conditioning') or {}
        if binding.get('sha256')!=sha(folder/'conditioning_request.json'):
            raise ValueError('Missing/stale manifest conditioning approval')
        memory=verify(root,number)
    from historical_image_policy import reject_generation_memory
    reject_generation_memory(memory)
    return plan,memory


def generate(root,number,worker):
    from world_harness.mbench_inference import run_once
    root=Path(root).resolve();folder=root/f't{number:03d}'
    plan,memory=authorize(root,number,worker)
    print(run_once(folder/'input',folder/'output',worker,frames=plan['frames'],seed=42,
                   memory=memory,memory_position='return_end'),flush=True)


def collect(root,number):
    root=Path(root).resolve();folder=root/f't{number:03d}';video=folder/'output/generated.mp4';complete=read(folder/'output/complete.json')
    if sha(video)!=complete['sha256']:raise ValueError('Generated video changed')
    with av.open(str(video)) as container:
        fps=float(container.streams.video[0].average_rate);count=0
        for frame in container.decode(video=0):last=frame_image(frame,ACCURATE);count+=1
    if count!=read(folder/'plan.json')['frames'] or fps!=read(folder/'plan.json')['fps']:raise ValueError('Unexpected generation shape')
    path=folder/'last.png'
    if path.exists():
        from PIL import Image
        if not np.array_equal(np.asarray(Image.open(path).convert('RGB')),np.asarray(last)):
            raise ValueError('Saved tail does not match the actual generated final frame')
    else:last.save(path)
    cfg=read(root/'config.json');item=dict(path=str(video),sha256=sha(video),frames=count,fps=fps,geometry_cache=None,
        generation=dict(provider='scene_harness.live',input_manifest=str(folder/'input/manifest.json'),
            input_manifest_sha256=sha(folder/'input/manifest.json'),scene_revision=read(folder/'plan.json')['scene_revision']))
    if (root/'regeneration.json').exists():
        item['generation']['authorized_regeneration']=dict(path=str(root/'regeneration.json'),sha256=sha(root/'regeneration.json'))
    if len(cfg['videos'])==number-1:
        cfg['videos'].append(item);write(root/'config.json',cfg)
    elif len(cfg['videos'])<number or cfg['videos'][number-1]!=item:raise ValueError('Observation sequence mismatch')
    write(folder/'collected.json',dict(video_sha256=sha(video),tail_sha256=sha(path),actual_input_manifest_sha256=sha(folder/'input/manifest.json')))
    print('COLLECTED',video,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','collect']);p.add_argument('--root',required=True)
    p.add_argument('--round',type=int,required=True);p.add_argument('--task-case');p.add_argument('--worker')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.root,a.task_case,a.round)
    elif a.action=='generate':generate(a.root,a.round,a.worker)
    else:collect(a.root,a.round)
