"""Initialize and advance an actual sequential R2V run using the scene harness."""
import argparse
from copy import deepcopy
from pathlib import Path
from world_harness.core import read,write,sha


def configure(task_case,template,output,worker=None):
    from .configure import configure as initialize
    from .live import bootstrap
    task_case=Path(task_case).resolve();output=Path(output).resolve();first=task_case/'t01'
    initialize(first/'reference/planned_world.json',first/'input/initial.png',[first/'output/generated.mp4'],output)
    cfg=read(output/'config.json');cfg['policy']['skip_world_update_on_revisit']=True
    from .placement import MODE
    cfg['policy']['placement_mode']=MODE
    cfg['scope']='Actual sequential closed-loop generation; only the first historical clip is reused.'
    write(output/'config.json',cfg)
    from .conditioning import POLICY, STAGES
    control=deepcopy(read(template));control.update(root=str(output),replay_config=str(output/'config.json'),
        task_case=str(task_case),execution_mode='live_closed_loop',conditioning_policy=POLICY,sam_cache=str(output/'controller/sam'),sam_batch=True)
    if worker:control['generation_worker']=str(Path(worker).resolve())
    if control.get('generation_transport')=='ssh_copy':
        from .remote_generation import isolated_root
        control['generation_remote_root']=isolated_root(output,control['generation_remote_root'])
    write(output/'controller_config.json',control)
    write(output/'pipeline.json',dict(conditioning_policy=POLICY,required_agent_stages=list(STAGES),
        video_attempt_limit=1,geometry_policy='persistent_world_fixed_reference_camera',legacy_template_fallback=False))
    write(output/'live_run.json',dict(conditioning_policy=POLICY,task_case=str(task_case),task_sha256=sha(task_case/'config.json'),
        segments=len(read(task_case/'config.json')['segments']),reused_first_video_sha256=cfg['videos'][0]['sha256'],
        update_policy='per_observation_except_fully_visited_reference_paths'))
    from .workflow import configure as configure_workflow
    configure_workflow(output)
    bootstrap(output,task_case)
    return output


def advance(root,through):
    from .controller import run
    from .live import prepare
    root=Path(root).resolve();cfg=read(root/'controller_config.json')
    task=read(Path(cfg['task_case'])/'config.json')
    if sha(Path(cfg['task_case'])/'config.json')!=read(root/'live_run.json')['task_sha256']:
        raise ValueError('Frozen live task trajectory changed')
    if not 1<=through<=len(task['segments']):raise ValueError('Invalid live sequence length')
    for number in range(1,through+1):
        if not (root/'rounds'/f't{number:03d}'/'complete.json').exists():
            result=run(root/'controller_config.json',number)
            if result['stage']!='complete':return result
        from .conditioning import enabled,review_output
        if enabled(root):review_output(root,number)
        if number<through and not (root/f't{number+1:03d}'/'input/manifest.json').exists():
            prepare(root,cfg['task_case'],number+1)
        if number>=2:
            from .live_compare import run as compare
            preview=root/'previews'/f'through_{number:02d}'
            if not (preview/'manifest.json').exists():compare(root,number,preview)
    return dict(stage='live_sequence_complete',through=through)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task-case',required=True);p.add_argument('--controller-template',required=True)
    p.add_argument('--output',required=True);p.add_argument('--worker')
    a=p.parse_args();print(configure(a.task_case,a.controller_template,a.output,a.worker))
