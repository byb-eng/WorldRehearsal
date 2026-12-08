"""Ship approved inputs to an existing remote H3 worker, recover its single job."""
import argparse
import fcntl
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from world_harness.core import read,write,sha,freeze_copy

PROJECT=Path(__file__).resolve().parents[2]


def isolated_root(root,configured):
    """A copied controller template must never reuse another run's remote job files."""
    from world_harness.core import fingerprint
    root=Path(root).resolve()
    return str(Path(configured).parent/(root.name+'_'+fingerprint(str(root))[:12]))


def execute(specfile):
    from world_harness.view_memory import verify_submission
    from world_harness.agent_policy import validate_model_record
    from world_harness.mbench_inference import run_once
    specfile=Path(specfile).resolve();folder=specfile.parent;spec=read(specfile)
    with (folder/'executor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,digest in spec['files_sha256'].items():
            path=(folder/name).resolve()
            if not path.is_relative_to(folder) or sha(path)!=digest:raise ValueError('Remote approved input changed')
        stages=('agent_memory','agent_preflight') if (folder/'prompt_contract_check.json').exists() else ('agent_memory','agent_preflight','agent_prompt_guard')
        for stage in stages:
            response=read(folder/stage/'response.json')
            if (response.get('status')!='ok' or response.get('backend')!='logged_in_codex_cli'
                    or response['request_sha256']!=sha(folder/stage/'request.json')
                    or validate_model_record(response)[0]!='gpt-6-luna'):
                raise ValueError('Remote submission requires actual Luna conditioning approvals')
        request=dict(spec['approval_contract'],approval=str(folder/'approval.json'),review_request=str(folder/'review_request.json'),
            memory_image=str(folder/'input/memory.png') if spec['use_image_memory'] else None,
            input_sha256={n:sha(folder/'input'/n) for n in ('initial.png','reference.mp4','prompt.txt')})
        approval=read(folder/'approval.json');reviewed=read(folder/'review_request.json')
        if approval!=read(folder/'agent_preflight/response.json') or reviewed!=read(folder/'agent_preflight/request.json'):
            raise ValueError('Remote preflight binding changed')
        if approval['request_sha256']!=sha(folder/'review_request.json') or not approval['result']['ready_for_generation']:
            raise ValueError('Remote preflight did not approve')
        if (folder/'input/prompt.txt').read_text()!=approval['result']['segment_prompt']+'\n':
            raise ValueError('Remote prompt differs from agent approval')
        if reviewed['input_sha256']!={n:sha(folder/'input'/n) for n in ('initial.png','reference.mp4')}:
            raise ValueError('Remote agent reviewed different inputs')
        verify_submission(request)
        return run_once(folder/'input',folder/'output',spec['worker'],frames=spec['frames'],seed=42,
                        memory=request['memory_image'],memory_position='return_end')


def run(root,number,config):
    from .live import authorize
    from .services import ssh
    from .conditioning import frozen
    root=Path(root).resolve();folder=root/f't{number:03d}'
    plan,memory=authorize(root,number,config['generation_worker'])
    remote=Path(config['generation_remote_root'])/f't{number:03d}'
    export=folder/'remote_packet';export.mkdir(exist_ok=True)
    single_writer=(folder/'prompt_contract_check.json').exists()
    names=['approval.json','review_request.json','prompt_contract_check.json' if single_writer else 'prompt_guard.json','memory_scope.json']
    stages=('agent_memory','agent_preflight') if single_writer else ('agent_memory','agent_preflight','agent_prompt_guard')
    names += [f'{s}/{n}.json' for s in stages for n in ('request','response')]
    names += ['input/initial.png','input/reference.mp4','input/prompt.txt']
    if memory:names.append('input/memory.png')
    for name in names:freeze_copy(folder/name,export/name)
    request=read(folder/'conditioning_request.json')
    spec=dict(worker=config['generation_remote_worker'],frames=plan['frames'],use_image_memory=bool(memory),
        approval_contract={k:request[k] for k in ('memory_policy','prompt_policy','conditioning_policy')},
        source_conditioning_request_sha256=sha(folder/'conditioning_request.json'),
        files_sha256={n:sha(export/n) for n in names})
    frozen(export/'spec.json',spec)
    # Frozen per-run client source avoids changing any existing server or runtime.
    code=folder/'remote_client_source'
    for package in ('world_harness','scene_harness'):
        selected=(PROJECT/'scripts'/package).glob('*.py') if package=='world_harness' else [PROJECT/'scripts/scene_harness/__init__.py',Path(__file__)]
        for path in selected:freeze_copy(path,code/package/path.name)
    frozen(folder/'remote_execution.json',dict(host=config['generation_host'],folder=str(remote),
        spec_sha256=sha(export/'spec.json'),source_sha256={str(p.relative_to(code)):sha(p) for p in code.rglob('*.py')}))
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as archive:
        for path in export.rglob('*'):
            if path.is_file():archive.add(path,arcname=str(path.relative_to(export)))
        for path in code.rglob('*.py'):archive.add(path,arcname='client/'+str(path.relative_to(code)))
    # Receiver freezes each file and confines extraction to this private run.
    receive='''import sys,tarfile,io
from pathlib import Path
root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as archive:
 for member in archive.getmembers():
  path=(root/member.name).resolve()
  if not member.isfile() or not path.is_relative_to(root.resolve()):raise ValueError('Unsafe packet')
  data=archive.extractfile(member).read();path.parent.mkdir(parents=True,exist_ok=True)
  if path.exists():
   if path.read_bytes()!=data:raise ValueError('Frozen remote packet changed')
  else:path.write_bytes(data)
'''
    sshargs=ssh(config,dict(host=config['generation_host']))
    subprocess.run(sshargs+[shlex.join(['python3','-c',receive,str(remote)])],input=buf.getvalue(),check=True,timeout=120)
    command=shlex.join(['env','PYTHONPATH='+str(remote/'client'),config['generation_remote_python'],
        '-u','-m','scene_harness.remote_generation','execute',str(remote/'spec.json')])
    with (folder/'controller_generation.log').open('a') as log:
        result=subprocess.run(sshargs+[command],stdout=log,stderr=subprocess.STDOUT)
    pull=subprocess.run(sshargs+[shlex.join(['tar','-C',str(remote),'-cf','-','output'])],capture_output=True)
    if pull.returncode==0:
        with tarfile.open(fileobj=io.BytesIO(pull.stdout)) as archive:
            for member in archive.getmembers():
                if member.isdir():continue
                target=(folder/member.name).resolve()
                if not member.isfile() or not target.is_relative_to(folder/'output'):raise ValueError('Unsafe remote result')
                data=archive.extractfile(member).read();target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists() and target.read_bytes()!=data:raise ValueError('Existing remote output changed')
                target.write_bytes(data)
    if result.returncode:raise RuntimeError('Remote inference stopped; preserve/recover its existing job: '+str(remote))
    pull.check_returncode()
    done=read(folder/'output/complete.json')
    if sha(folder/'output/generated.mp4')!=done['sha256']:raise ValueError('Remote generated video changed')
    return done


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['execute']);p.add_argument('spec');a=p.parse_args()
    print(execute(a.spec),flush=True)
