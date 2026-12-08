"""One-command creation, service preflight and resumable full live inference."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time
import urllib.request
from world_harness.core import read,write,sha
from .conditioning import POLICY,STAGES,enabled

PROJECT=Path(__file__).resolve().parents[2]
RETIRED={'lyg0241','lyg0270','lyg0169'}


def validate_config(control,task_case,through=None,fresh_first=False):
    from world_harness.mbench_inference import validate_parallel_worker
    task_case=Path(task_case).resolve();task=read(task_case/'config.json')
    total=len(task['segments']);through=total if through is None else through
    if not 1<=through<=total:raise ValueError('Invalid segment count')
    for field in ('generation_host','sam_host','geometry_host'):
        if control[field] in RETIRED:raise ValueError('Retired compute host: '+control[field])
    worker=Path(control['generation_worker'])
    if any(host in str(worker) for host in RETIRED):raise ValueError('Retired generation worker')
    validate_parallel_worker(read(worker/'launch.json'))
    for field in ('ssh_config','vlm_config'):
        if not Path(control[field]).is_file():raise ValueError('Missing runtime configuration: '+field)
    names=['reference/planned_world.json','input/initial.png']
    if not fresh_first:names+=['input/reference.mp4','output/generated.mp4']
    for name in names:
        if not (task_case/'t01'/name).is_file():raise ValueError('Missing reusable first segment: '+name)
    if any(len(s['cameras'])!=124 for s in task['segments'][:through]):
        raise ValueError('Current H3 adapter expects 124 frames per segment')
    return through


def service_preflight(root):
    """Read-only checks; never restart shared services or evict another task."""
    from .services import health,ssh
    root=Path(root);cfg=read(root/'controller_config.json')
    registry=read(PROJECT/'artifacts/harness_services/perception_workers.json')
    if registry['vlm']['host'] in RETIRED:raise ValueError('Retired resident VLM host')
    result={}
    for kind in ('sam3','vggt'):
        worker=registry[kind]
        if worker['host'] in RETIRED:raise ValueError('Retired resident worker')
        result[kind]=health(cfg,worker)
        if not result[kind].get('ok'):raise RuntimeError('Resident service unavailable: '+kind+' '+str(result[kind]))
    if registry['sam3']['host']!=cfg['sam_host']:
        raise ValueError('Configured SAM host differs from resident registry')
    vlm=read(cfg['vlm_config']);endpoint=vlm['endpoint'].split('/v1/')[0]+'/v1/models'
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(endpoint,timeout=15) as connection:models=json.load(connection)
    if vlm['model'] not in [m['id'] for m in models['data']]:raise ValueError('Resident VLM model differs')
    result['vlm']=dict(ok=True,model=vlm['model'])
    launch=read(Path(cfg['generation_worker'])/'launch.json')
    code=('import json,urllib.request; o=urllib.request.build_opener(urllib.request.ProxyHandler({})); '
          'r=o.open('+repr('http://127.0.0.1:'+str(launch['port'])+'/health')+',timeout=15); '
          'print(json.dumps({"ok":r.status==200}))')
    response=subprocess.run(ssh(cfg,dict(host=cfg['generation_host']))+
        ['python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=45,check=True)
    result['generation']=json.loads(response.stdout)
    if not result['generation']['ok']:raise RuntimeError('Generation service unavailable')
    result.update(at=time.time(),policy=POLICY,required_agent_stages=list(STAGES),
        generation_worker_launch_sha256=sha(Path(cfg['generation_worker'])/'launch.json'),
        no_services_started=True,no_video_submitted=True)
    write(root/'startup_checks.json',result);return result


def run(root,task_case=None,template=None,worker=None,through=None,prepare_only=False,fresh_first=False,rebuild_initial=False):
    root=Path(root).resolve()
    if rebuild_initial:
        fresh_first=True
        if (root/'controller_config.json').exists():
            receipt=root/'initial_build/complete.json'
            if not receipt.exists():raise ValueError('Existing run was not initialized from raw RGB')
            if task_case and sha(Path(task_case)/'config.json')!=read(root/'initial_build/request.json')['task_sha256']:
                raise ValueError('Initial-build source task changed')
            task_case=str(root/'initial_build/task')
        else:
            if not task_case or not template:raise ValueError('Initial rebuild needs a source task and controller template')
            from .initial_build import build
            task_case=str(build(task_case,template,root/'initial_build'))
    if (root/'controller_config.json').exists():
        control=read(root/'controller_config.json')
        if not enabled(root) or control.get('execution_mode')!='live_closed_loop':
            raise ValueError('Use a fresh output for the full harness; archived/replay runs stay unchanged')
        if task_case and Path(task_case).resolve()!=Path(control['task_case']).resolve():raise ValueError('Resume task changed')
        if worker and Path(worker).resolve()!=Path(control['generation_worker']).resolve():raise ValueError('Resume worker changed')
        from .fresh import is_fresh
        if fresh_first and not is_fresh(root):raise ValueError('Cannot change an existing reused-first run')
        through=validate_config(control,control['task_case'],through,is_fresh(root))
    else:
        if not task_case or not template:raise ValueError('New runs need --task-case and --controller-template')
        control=read(template)
        if worker:control['generation_worker']=str(Path(worker).resolve())
        through=validate_config(control,task_case,through,fresh_first)
        if fresh_first:
            from .fresh import configure
        else:
            from .live_loop import configure
        configure(task_case,template,root,worker)
    # Finish a first-segment import interrupted after configuration was saved.
    from .live import bootstrap
    bootstrap(root,read(root/'controller_config.json')['task_case'])
    from .agent_config import ensure
    from world_harness.agent_policy import selection
    ensure(root)
    if selection(root,'gpt-6-luna','medium')['requested_model']!='gpt-6-luna':
        raise ValueError('Full harness must use Luna')
    from .workflow import bind
    bind(root)
    if prepare_only:return dict(stage='configured',root=str(root),segments=through,new_video_model_calls=0)
    service_preflight(root)
    from .launch import run as launch
    return dict(stage='launched',root=str(root),**launch(root,through))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    p.add_argument('--task-case');p.add_argument('--controller-template');p.add_argument('--worker')
    p.add_argument('--through',type=int);p.add_argument('--prepare-only',action='store_true');p.add_argument('--fresh-first',action='store_true')
    p.add_argument('--rebuild-initial',action='store_true',help='Rebuild the initial world from original RGB with fresh resident perception, then run fresh video inference')
    a=p.parse_args();print(json.dumps(run(a.root,a.task_case,a.controller_template,a.worker,a.through,a.prepare_only,a.fresh_first,a.rebuild_initial),indent=2))
