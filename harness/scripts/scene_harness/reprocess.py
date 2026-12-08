"""Replay existing videos under the current coarse-proxy policy without inference."""
import argparse
from copy import deepcopy
from pathlib import Path
from world_harness.core import read,write,sha
from .configure import POLICY


def configure(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    if (output/'config.json').exists():raise FileExistsError('Use a new replay output')
    original=read(source/'config.json');config=deepcopy(original);config['output']=str(output)
    config['policy']=dict(original['policy'],**{k:v for k,v in POLICY.items() if k not in ('frames','previous_extra_frame')})
    for i,item in enumerate(config['videos'],1):
        if sha(item['path'])!=item['sha256']:raise ValueError('Recorded video changed')
        item['geometry_cache']=str(source/'evidence'/f't{i:03d}')
        if 'generation' in item:item['recorded_generation']=item.pop('generation')
    config['scope']='Retrospective scene replay of recorded videos; rebuilt references did not condition these videos.'
    write(output/'config.json',config)
    controller=read(source/'controller_config.json');controller.update(root=str(output),replay_config=str(output/'config.json'),
        sam_cache=controller.get('sam_cache',str(source/'controller/sam')),sam_batch=True,execution_mode='recorded_replay')
    if (source/'t001/historical_camera.npz').exists():
        from .placement import MODE
        from .live import bootstrap
        config['policy']['placement_mode']=MODE
        write(output/'config.json',config)
        bootstrap(output,controller['task_case'])
    write(output/'controller_config.json',controller)
    from .agent_config import ensure
    ensure(output,source)
    write(output/'reprocess_source.json',dict(source=str(source),config_sha256=sha(source/'config.json'),
        original_head=read(source/'scene/HEAD.json'),video_model_calls=0,policy=config['policy'],
        initial_world_reused=True,source_immutable=True))
    return output/'controller_config.json'


def prepare_next(root,number):
    """Freeze the next reference before observing another recorded segment."""
    import av
    from world_harness.video_color import frame_image,ACCURATE
    from .live import bootstrap,prepare
    root=Path(root).resolve();cfg=read(root/'config.json');controller=read(root/'controller_config.json')
    if number==1:bootstrap(root,controller['task_case'])
    else:
        item=cfg['videos'][number-1]
        if sha(item['path'])!=item['sha256']:raise ValueError('Recorded observation changed')
        with av.open(item['path']) as stream:
            for frame in stream.decode(video=0):last=frame_image(frame,ACCURATE)
        folder=root/f't{number:03d}';folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'last.png').exists():last.save(folder/'last.png')
        write(folder/'recorded_observation.json',dict(source=item['path'],sha256=item['sha256'],
            actual_conditioned_on_rebuilt_reference=False,tail_sha256=sha(folder/'last.png')))
    task=read(Path(controller['task_case'])/'config.json')
    if number<len(task['segments']):prepare(root,controller['task_case'],number+1)


def advance(root,through):
    from .controller import run
    from .store import SceneStore
    root=Path(root).resolve()
    for number in range(1,through+1):
        if (root/'rounds'/f't{number:03d}'/'complete.json').exists():
            if not (root/f't{number+1:03d}'/'plan.json').exists():prepare_next(root,number)
            continue
        status=run(root/'controller_config.json',number)
        if status['stage']!='complete':return status
        prepare_next(root,number)
    return dict(stage='sequential_replay_complete',through=through,revision=SceneStore(root/'scene').current()[0])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source');p.add_argument('--output',required=True)
    p.add_argument('--through',type=int,default=3);p.add_argument('--advance',action='store_true')
    a=p.parse_args()
    if a.source:print(configure(a.source,a.output))
    if a.advance:print(advance(a.output,a.through))
