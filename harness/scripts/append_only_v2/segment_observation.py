"""Run the existing SAM3 worker on a new generated observation, independently.

Uses the auxiliary single GPU admission rules and never mutates base perception.
Raw masks are candidates, not approved objects or automatic world additions.
"""
import argparse
import fcntl
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

from repair_static_perception import REMOTE_CODE
from world_harness.auxiliary_gpu import inspect
from world_harness.core import read, write, sha, freeze_copy



def probe_completed(ssh, remote, out, attempts=3):
    """Retry only a read-only status query; never infer absence from SSH failure."""
    records=[]
    for attempt in range(attempts):
        try:
            result=subprocess.run(ssh+['test -s '+shlex.quote(remote+'/segmentation_new.json')],
                                  capture_output=True,timeout=30)
            records.append(dict(at=time.time(),returncode=result.returncode,
                                stderr=result.stderr.decode(errors='replace')[-2000:]))
        except subprocess.TimeoutExpired:
            result=None;records.append(dict(at=time.time(),returncode=None,error='read_only_probe_timeout'))
        write(Path(out)/'remote_completion_probe.json',dict(host=ssh[-1],remote=remote,attempts=records,
            operation='read_only_completion_probe',new_gpu_invocations=0))
        if result is not None and result.returncode in (0,1):return result
        if result is not None and result.returncode!=255:break
        if attempt+1<attempts:time.sleep(attempt+1)
    raise RuntimeError('Remote completion probe failed after bounded read-only retries; '
                       'do not restart GPU work; see '+str(Path(out)/'remote_completion_probe.json'))


def segment(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    request=dict(queries=args.query,query_variants=[[q] for q in args.query],
        query_prefix='observed_',loader_root='/mnt/workspace/yangbo/memobench_eval',
        initial_sha256=sha(args.image),remote_code_sha256=__import__('hashlib').sha256(REMOTE_CODE.encode()).hexdigest(),
        origin='generated_observation',approval=False)
    if getattr(args,'cache_namespace',None):
        request.update(cache_namespace=args.cache_namespace,origin=getattr(args,'origin','generated_observation'))
    if (out/'request.json').exists() and read(out/'request.json')!=request:
        raise ValueError('Observation segmentation request changed')
    write(out/'request.json',request);freeze_copy(args.image,out/'initial.png')
    (out/'run.py').write_text(REMOTE_CODE)
    ssh=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10',
         '-o','ControlMaster=auto','-o','ControlPersist=120',
         '-o','ControlPath=/tmp/vla_contact_tool_mux/%C','-F',str(args.ssh_config),args.host]
    remote='/mnt/workspace/append_only_sam/'+sha(out/'request.json')[:24]
    def local_complete():
        if not (out/'segmentation_new.json').exists():return False
        try:report=read(out/'segmentation_new.json')
        except json.JSONDecodeError:return False
        return all((out/c['path']).is_file() and sha(out/c['path'])==c['sha256']
                   for q in report['queries'] for c in q['candidates'])
    if not local_complete():
        # A failed archive extraction can leave the JSON but only some masks.
        # Retrieve the already-completed remote result before any GPU admission.
        ready=probe_completed(ssh,remote,out)
        if ready.returncode==0:
            data=subprocess.check_output(ssh+['tar -cf - -C '+shlex.quote(remote)+' segmentation_new.json masks'])
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(out,filter='data')
            write(out/'recovery.json',dict(source='completed_remote_result',host=args.host,remote=remote,new_gpu_invocation=False))
        elif ready.returncode!=1:
            raise RuntimeError('Remote completion probe failed; do not assume work needs restarting')
    if not local_complete():
        config=read(args.vlm_config)
        if config['server_host']!=args.host:raise ValueError('Wrong auxiliary VLM host')
        with open('/tmp/inductivewm_static_sam_'+__import__('hashlib').sha256(args.host.encode()).hexdigest()[:12]+'.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            registry=Path(__file__).resolve().parents[2]/'artifacts/harness_services/perception_workers.json'
            service=read(registry).get('sam3') if registry.exists() else None
            if service:
                if service['host']!=args.host:raise ValueError('Resident SAM host differs')
                health=json.loads(subprocess.check_output(ssh+[shlex.join(['python3',service['script'],'health','--socket',service['socket']])],text=True))
                if health.get('kind')!='sam3' or health.get('model_loads')!=1:raise ValueError('Unexpected resident SAM identity')
                write(out/'gpu_admission.json',dict(admission='verified_resident_sam3',worker=health))
            else:write(out/'gpu_admission.json',inspect(ssh,config['sam_cohost']))
            pack=io.BytesIO()
            with tarfile.open(fileobj=pack,mode='w') as archive:
                for name in ('request.json','initial.png','run.py'):
                    archive.add(out/name,arcname=name)
            subprocess.run(ssh+['mkdir -p '+shlex.quote(remote)+' && tar -xf - -C '+shlex.quote(remote)],
                           input=pack.getvalue(),check=True)
            # Remote lock and success file permit retrieving completed work
            # after transport interruption, without a second GPU invocation.
            worker=(shlex.join(['python3',service['script'],'infer','--socket',service['socket'],'--root',remote]) if service else
                'CUDA_VISIBLE_DEVICES=0 /mnt/workspace/yangbo/memobench_eval/.venv-sam3/bin/python run.py .')
            command='cd '+shlex.quote(remote)+' && flock -n worker.lock sh -c '+shlex.quote(
                'test -f segmentation_new.json || '+worker)
            write(out/'invocation.json',dict(host=args.host,remote=remote,command=command))
            with (out/'sam.log').open('a') as log:
                subprocess.run(ssh+[command],stdout=log,stderr=subprocess.STDOUT,check=True)
            data=subprocess.check_output(ssh+['tar -cf - -C '+shlex.quote(remote)+' segmentation_new.json masks'])
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(out,filter='data')
    report=read(out/'segmentation_new.json')
    for query in report['queries']:
        for candidate in query['candidates']:
            if sha(out/candidate['path'])!=candidate['sha256']:raise ValueError('SAM mask changed')
    write(out/'complete.json',dict(request_sha256=sha(out/'request.json'),
        segmentation_sha256=sha(out/'segmentation_new.json'),approved_for_world=False))
    print([(q['label'],len(q['candidates'])) for q in report['queries']])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--query',action='append',required=True)
    p.add_argument('--host',default='gpu5090_1019')
    p.add_argument('--ssh-config',type=Path,default=Path('artifacts/worldmark_harness_full_v2_20261021/ssh_config'))
    p.add_argument('--vlm-config',type=Path,default=Path('artifacts/harness_local_vlm_20261022/client_v2.json'))
    segment(p.parse_args())
