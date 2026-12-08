"""Explicit transport-only preflight for frozen harness_v1 on repaired LightX2V.

Runs two outbound segments. The historical VAE memory extension is explicit:
this preflight does not itself authorize the full 125-case campaign.
The frozen world builder, renderer, prompt agents and approval checks are used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from h3_remote_job_status import probe_source, classify
from h3_worker_profile import load as load_worker, shell_prefix
from h3_transport_retry import run as retry_idempotent

ROOT = Path('/mnt/users/yangbo/inductiveWM')
BATCH = ROOT/'artifacts/worldmark_harness_v1_lightx2v_20261103'
FROZEN = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(FROZEN/'scripts'))
WORKER = None

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(value,indent=2)); t.replace(p)

def ssh(command, **kwargs):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        '-o','ControlMaster=auto','-o','ControlPersist=120','-o','ControlPath=/tmp/vla_contact_tool_mux/%C',
        '-F',WORKER['ssh_config'],WORKER['host'],command],
        check=True,**kwargs)

def transfer(root, number, config):
    from scene_harness.live import authorize
    plan,memory=authorize(root,number,config['generation_worker'])
    assert plan['frames']==124
    return run_job(root,number,memory=memory,guide=True)


def run_job(root, number, *, memory=None, guide=True):
    from historical_image_policy import reject_generation_memory
    reject_generation_memory(memory)
    global WORKER
    current=WORKER
    output=Path(root)/f't{number:03d}'/'output'
    # Reconcile the exact submitted job across a rolling resident deployment.
    # Already completed outputs return before checking any new worker profile.
    if (output/'request.json').exists() and not (output/'complete.json').exists():
        pinned=json.loads((output/'request.json').read_text())
        if 'worker_profile' in pinned:WORKER=pinned['worker_profile']
    try:return _run_job(root,number,memory=memory,guide=guide)
    finally:WORKER=current


def _run_job(root, number, *, memory=None, guide=True):
    from historical_image_policy import reject_generation_memory
    reject_generation_memory(memory)
    from world_harness.mbench_inference import probe
    from world_harness.core import read, freeze_copy
    assert guide or memory is None
    root=Path(root); folder=root/f't{number:03d}'
    names=['initial.png','reference.mp4','prompt.txt'] if guide else ['initial.png','prompt.txt']
    entry='run_lightx2v_harness.py' if guide else 'run_lightx2v_baseline.py'
    sources=[entry,'lightx2v_harness_memory.py'] if guide else [entry]
    if WORKER.get('resident'):sources.append('lightx2v_resident.py')
    output=folder/'output';output.mkdir(exist_ok=True)
    if (output/'job.json').exists():
        job=read(output/'job.json')
        if 'id' not in job:
            job['id']=Path(job['remote']).name
            save(output/'job.json',job)
    if (output/'complete.json').exists():
        result=read(output/'complete.json'); assert digest(output/'generated.mp4')==result['sha256'];return result
    def retry_record(operation,event):
        with (output/'transport_retries.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event,operation=operation,worker=WORKER['id']))+'\n')
    def safe_ssh(command,**kwargs):
        # Read-only checks and mkdir only. Model launch below deliberately uses ssh.
        return retry_idempotent(lambda:ssh(command,**kwargs),lambda event:retry_record('remote_read_or_prepare',event))
    def safe_copy(argv,**kwargs):
        return retry_idempotent(lambda:subprocess.run(argv,**kwargs),lambda event:retry_record('copy_identical_payload',event))
    tag=('wm_v1_' if guide else 'wm_baseline42_')+root.name+f'_t{number:03d}_'+digest(folder/'input/manifest.json')[:12]
    remote=Path(WORKER['jobs_root'])/tag
    pinned=read(ROOT/'configs/h3_runtime/default.json')
    request=dict(worker_profile=WORKER,engine='LightX2V',seed=42,frames=124,steps=50,guide=guide,memory=digest(memory) if memory else None,
        config_sha256=digest(ROOT/pinned['config']),runtime_sources_sha256=pinned['runtime_sources_sha256'],
        transport_sources_sha256={n:digest(ROOT/'scripts'/n) for n in sources},
        files_sha256={n:digest(folder/'input'/n) for n in names},
        approved_input_manifest_sha256=digest(folder/'input/manifest.json'),remote=str(remote),tag=tag)
    if (output/'request.json').exists():assert read(output/'request.json')==request
    else:save(output/'request.json',request)
    if not (output/'job.json').exists():
        if (output/'submitting.json').exists():
            # Recover the original launch receipt after a lost SSH response. Absence
            # is ambiguous, so it must never trigger a second model submission.
            check='from pathlib import Path;p=Path('+repr(str(remote/'launch.json'))+');print(p.read_text())'
            response=safe_ssh(shlex.join(['python3','-c',check]),timeout=30,capture_output=True,text=True)
            recovered=json.loads(response.stdout)
            assert recovered['remote']==str(remote) and recovered['pid']>0
            recovered['id']=tag
            save(output/'job.json',recovered)
            save(output/'submission_recovery.json',dict(at=time.time(),remote=str(remote),resubmitted=False))
    if not (output/'job.json').exists():
        safe_ssh(shlex.join(['mkdir','-p',str(remote)]),timeout=30,capture_output=True)
        args=['scp','-o','BatchMode=yes','-o','ControlMaster=auto','-o','ControlPersist=120',
            '-o','ControlPath=/tmp/vla_contact_tool_mux/%C','-F',WORKER['ssh_config']]
        safe_copy(args+['-r',str(folder/'input'),WORKER['host']+':'+str(remote)+'/'],check=True,timeout=180,capture_output=True)
        if memory:
            safe_copy(args+[str(memory),WORKER['host']+':'+str(remote/'memory.png')],check=True,timeout=60,capture_output=True)
        for name in request['transport_sources_sha256']:
            safe_copy(args+[str(ROOT/'scripts'/name),WORKER['host']+':'+str(remote/name)],check=True,timeout=60,capture_output=True)
        effective_config=read(ROOT/pinned['config'])
        assert 'adaln_cache_dir' in pinned['config_overrides_allowed_without_numeric_change']
        effective_config['adaln_cache_dir']=WORKER['adaln_cache_dir']
        save(output/'effective_config.json',effective_config)
        safe_copy(args+[str(output/'effective_config.json'),WORKER['host']+':'+str(remote/'config.json')],check=True,timeout=60,capture_output=True)
        uploaded={str(Path('input')/name):value for name,value in request['files_sha256'].items()}
        uploaded.update(request['transport_sources_sha256'])
        uploaded['config.json']=digest(output/'effective_config.json')
        if memory:uploaded['memory.png']=digest(memory)
        check='import hashlib,shutil;from pathlib import Path;p=Path('+repr(str(remote))+');expected='+repr(uploaded)+';assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in expected.items());assert shutil.disk_usage(p).free>='+str(WORKER['minimum_free_disk_bytes'])+',"Insufficient job scratch space"'
        safe_ssh(shlex.join(['python3','-c',check]),timeout=30,capture_output=True)
        # Check the actual remote implementation, including the stream fix.
        check='import json,hashlib;from pathlib import Path;r=Path('+repr(WORKER['runtime_root'])+');e=json.loads('+repr(json.dumps(pinned['runtime_sources_sha256']))+');assert all(hashlib.sha256((r/Path(n).name).read_bytes()).hexdigest()==h for n,h in e.items())'
        safe_ssh(shlex.join(['python3','-c',check]),timeout=30,capture_output=True)
        script=shell_prefix(WORKER,remote)
        model_args=(['--model-path',WORKER['model'],'--config',str(remote/'config.json'),
            '--input',str(remote/'input'),'--output',str(remote/'run'),'--seed','42']+
            (['--memory',str(remote/'memory.png')] if memory else []))
        if WORKER.get('resident'):
            command=[WORKER['python'],str(remote/'lightx2v_resident.py'),'client','--root',WORKER['resident']['root'],'--remote',str(remote),'--entry',Path(entry).stem,'--',*model_args]
        else:
            command=[WORKER['python'],'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(remote/entry),*model_args]
        script += shlex.join(command)+'\n'
        (output/'launch.sh').write_text(script)
        safe_copy(args+[str(output/'launch.sh'),WORKER['host']+':'+str(remote/'launch.sh')],check=True,timeout=60,capture_output=True)
        launch='import subprocess,json;from pathlib import Path;p=Path('+repr(str(remote))+');assert not (p/"launch.json").exists();f=(p/"launch.log").open("ab");c=subprocess.Popen(["bash",str(p/"launch.sh")],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=c.pid,remote=str(p),resident_root='+repr(WORKER.get('resident',{}).get('root'))+');(p/"launch.json").write_text(json.dumps(v));print(json.dumps(v))'
        save(output/'submitting.json',dict(at=time.time(),remote=str(remote)))
        result=ssh(shlex.join(['python3','-c',launch]),timeout=30,capture_output=True,text=True)
        launched=json.loads(result.stdout);launched['id']=tag
        save(output/'job.json',launched)
    deadline=time.monotonic()+4*3600
    while time.monotonic()<deadline:
        try:
            response=ssh(shlex.join(['python3','-c',probe_source(remote)]),timeout=30,capture_output=True,text=True)
            observation=json.loads(response.stdout)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            # Re-observe this exact job after transient SSH/receipt errors, never launch again.
            with (output/'observation_errors.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(at=time.time(),error=type(exc).__name__,detail=str(exc)))+'\n')
            time.sleep(10)
            continue
        save(output/'observation.json',observation)
        status=observation['receipt'];save(output/'status.json',status)
        outcome=classify(observation)
        if outcome=='complete':break
        if outcome!='running':
            save(output/'transport_failure.json',dict(at=time.time(),outcome=outcome,remote=str(remote),observation=observation))
            raise RuntimeError(f'Remote job {outcome}; preserve job identity and outputs for reconciliation')
        time.sleep(10)
    else:raise TimeoutError('Preserve existing remote job, do not resubmit')
    args=['scp','-o','BatchMode=yes','-o','ControlMaster=auto','-o','ControlPersist=120',
        '-o','ControlPath=/tmp/vla_contact_tool_mux/%C','-F',WORKER['ssh_config']]
    (output/'engine').mkdir(exist_ok=True)
    from h3_result_collection import collect
    retry_idempotent(lambda:collect(remote/'run',output/'engine',ssh),
        lambda event:retry_record('hash_verified_resumable_collection',event))
    receipt=read(output/'engine/receipt.json');trial=receipt['trials'][0]
    assert receipt['config']==read(output/'effective_config.json'), 'Actual runtime differs from pinned effective config'
    assert receipt['seed']==42 and receipt['guide']==guide and receipt['config']['sage_stream_bridge']
    assert trial['actual_forwards']==50 and len(receipt['trials'])==1
    video=output/'engine/generation_00.mp4';assert digest(video)==trial['sha256']
    expected=dict(width=1344,height=768,frames=124,fps=24.)
    assert probe(video)==expected
    subprocess.run(['/usr/bin/ffmpeg','-v','error','-xerror','-i',str(video),'-f','null','-'],check=True)
    events=[]
    if guide:
        events=[json.loads(x) for x in (output/'engine/guide_rank0.jsonl').read_text().splitlines()]
        assert any(e.get('event')=='guide_encoded' and e['qwen_references_unchanged'] for e in events)
        assert any(e.get('event')=='guide_layout' and e['target_noise_preserved'] and e['target_positions_preserved'] for e in events)
    if memory:
        assert receipt['memory_sha256']==digest(memory)
        assert any(e.get('event')=='memory_encoded' and e['source_sha256']==digest(memory) and e['qwen_references_unchanged'] for e in events)
        assert any(e.get('event')=='memory_layout' and e['old_positions_preserved'] and e['target_noise_preserved'] and e['position']=='return_end' for e in events)
    freeze_copy(video,output/'generated.mp4')
    save(output/'runtime_audit.json',dict(passed=True,engine='LightX2V',seed=42,full_steps=50,stream_fix=True,guide_events=events,memory=bool(memory)))
    complete=dict(sha256=digest(video),probe=expected,frames=124,guide_verified=guide,inference_s=trial['seconds'],
        new_model_call=True,output_trimmed=False,attempts=1,quality_review='pending',worker=str(remote),engine='LightX2V')
    save(output/'complete.json',complete)
    archived_numeric={p.name:digest(p) for p in (output/'engine').glob('numeric_rank*_predecode.pt')}
    # The verified local video and inputs are durable. Retain remote receipts and
    # logs, but release only these known large payloads so long batches stay bounded.
    cleanup='''import hashlib,json
from pathlib import Path
p=Path(REMOTE)
assert p.is_relative_to(Path(JOBS_ROOT))
r=json.loads((p/'run/receipt.json').read_text());assert r['status']=='complete'
video=p/'run/generation_00.mp4'
assert hashlib.sha256(video.read_bytes()).hexdigest()==VIDEO_SHA
removed=[]
for name in ['run/generation_00.mp4','input/initial.png','input/reference.mp4','input/prompt.txt','memory.png']:
    target=p/name
    if target.exists():target.unlink();removed.append(name)
for name,expected in ARCHIVED_NUMERIC.items():
    target=p/'run'/name
    if target.exists():
        assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
        target.unlink();removed.append('run/'+name)
print(json.dumps({'removed':removed,'receipts_preserved':True,'numeric_archived_locally':ARCHIVED_NUMERIC}))
'''.replace('ARCHIVED_NUMERIC',repr(archived_numeric)).replace('REMOTE',repr(str(remote)),1).replace('JOBS_ROOT',repr(WORKER['jobs_root']),1).replace('VIDEO_SHA',repr(complete['sha256']),1)
    try:
        response=ssh(shlex.join(['python3','-c',cleanup]),timeout=60,capture_output=True,text=True)
        save(output/'remote_cleanup.json',json.loads(response.stdout))
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError,json.JSONDecodeError) as error:
        save(output/'remote_cleanup_pending.json',dict(at=time.time(),error=repr(error),remote=str(remote)))
    return complete

def main():
    global WORKER
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--through',type=int,required=True);p.add_argument('--worker-profile',required=True);a=p.parse_args()
    WORKER=load_worker(a.worker_profile)
    if WORKER.get("deployment_status")!="admitted":raise RuntimeError("Worker preflight/admission incomplete")
    root=BATCH/os.environ.get('WORLDMARK_HARNESS_DIR','harness')/a.case
    if not (root/'initial_build/complete.json').exists():raise RuntimeError('Initial world preparation not complete')
    from scene_harness.run import run
    import scene_harness
    assert Path(scene_harness.__file__).resolve().is_relative_to(FROZEN)
    from scene_harness import remote_generation
    from scene_harness.autonomous import run as advance
    remote_generation.run=transfer
    from harness_guard_context_fix import install as fix_guard
    fix_guard()
    from harness_sam_admission_fix import install as fix_sam_admission
    fix_sam_admission()
    from harness_agent_contract_fix import install as fix_agent_contract
    fix_agent_contract()
    save(root/'transport_adapter.json',dict(source=str(Path(__file__).resolve()),sha256=digest(__file__),
        scope='Versioned C harness with explicit LightX2V transport and logged contract fixes',frozen_harness=FROZEN.name,guard_context_fix_sha256=digest(ROOT/'scripts/harness_guard_context_fix.py'),
        sam_admission_fix_sha256=digest(ROOT/'scripts/harness_sam_admission_fix.py'),agent_contract_fix_sha256=digest(ROOT/'scripts/harness_agent_contract_fix.py')))
    run(root,BATCH/'tasks'/a.case,ROOT/'artifacts/harness/mask_first_live_20261102/002_007/controller_config.json',
        through=a.through,prepare_only=True,rebuild_initial=True)
    advance(root,a.through)

if __name__=='__main__':main()
