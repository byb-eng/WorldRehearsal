"""Start the existing live pipeline from an initial image, with no reused video."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from world_harness.core import read,write,sha,freeze_copy
from .conditioning import POLICY,STAGES,frozen
from .store import SceneStore,verify_world


def is_fresh(root):
    p=Path(root)/'live_run.json'
    return p.exists() and read(p).get('first_segment_mode')=='fresh'


def bootstrap(root,task_case):
    root=Path(root);task_case=Path(task_case);cfg=read(root/'config.json')
    world=read(cfg['base_world']);task=read(task_case/'config.json')
    if sha(task_case/'config.json')!=read(root/'live_run.json')['task_sha256']:raise ValueError('Fresh task changed')
    SceneStore(root/'scene').initialize(cfg['base_world'])
    freeze_copy(cfg['initial_image'],root/'t001/initial.png')
    path=root/'t001/historical_camera.npz';cameras=np.asarray(task['segments'][0]['cameras'])
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(saved['c2w'],cameras) or not np.array_equal(saved['intrinsic'],world['intrinsics']):
                raise ValueError('Fresh first camera changed')
    else:np.savez_compressed(path,c2w=cameras,intrinsic=world['intrinsics'])
    frozen(root/'t001/fresh_start.json',dict(initial_sha256=sha(cfg['initial_image']),world_sha256=sha(cfg['base_world']),
        camera_sha256=sha(path),task_sha256=sha(task_case/'config.json'),reused_generated_frames=0))


def configure(task_case,template,output,worker=None):
    from .configure import POLICY as GEOMETRY_POLICY
    from .placement import MODE
    from .agent_config import ensure
    root=Path(output).resolve();task_case=Path(task_case).resolve();first=task_case/'t01'
    world=first/'reference/planned_world.json';initial=first/'input/initial.png';verify_world(read(world))
    if (root/'config.json').exists():raise FileExistsError('Use a new fresh inference directory')
    frame_counts={len(s['cameras']) for s in read(task_case/'config.json')['segments']}
    if len(frame_counts)!=1 or not frame_counts.issubset({81,121,124,129}):raise ValueError('Unsupported native frame contract')
    count=next(iter(frame_counts));samples=np.linspace(0,count-1,5,dtype=int).tolist()
    policy=dict(GEOMETRY_POLICY,frames=samples,previous_extra_frame=samples[-2],
        placement_mode=MODE,skip_world_update_on_revisit=True)
    write(root/'config.json',dict(output=str(root),base_world=str(world),initial_image=str(initial),
        videos=[],policy=policy,scope='Fresh first video and sequential live generation; no old generated clip is reused'))
    control=deepcopy(read(template));control.update(root=str(root),task_case=str(task_case),replay_config=str(root/'config.json'),
        execution_mode='live_closed_loop',conditioning_policy=POLICY,sam_cache=str(root/'controller/sam'),sam_batch=True)
    if worker:control['generation_worker']=str(Path(worker).resolve())
    if control.get('generation_transport')=='ssh_copy':
        from .remote_generation import isolated_root
        control['generation_remote_root']=isolated_root(root,control['generation_remote_root'])
    write(root/'controller_config.json',control)
    write(root/'pipeline.json',dict(conditioning_policy=POLICY,required_agent_stages=list(STAGES),video_attempt_limit=1,
        geometry_policy='persistent_world_fixed_reference_camera',legacy_template_fallback=False))
    write(root/'live_run.json',dict(conditioning_policy=POLICY,first_segment_mode='fresh',task_case=str(task_case),
        task_sha256=sha(task_case/'config.json'),segments=len(read(task_case/'config.json')['segments']),reused_first_video_sha256=None))
    from .workflow import configure as configure_workflow
    configure_workflow(root)
    ensure(root);bootstrap(root,task_case);return root
