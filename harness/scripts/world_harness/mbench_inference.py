"""Single-attempt Base50 client for dedicated MBench workers; durable job recovery."""
import base64
from contextlib import ExitStack
import fcntl
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from PIL import Image
import requests
from .core import read, write, sha, freeze_copy, verify_files
from .video_jobs import all_video_jobs


def probe(path):
    row=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_read_frames,r_frame_rate','-of','json',str(path)],text=True))['streams'][0]
    return dict(width=int(row['width']),height=int(row['height']),frames=int(row['nb_read_frames']),fps=float(Fraction(row['r_frame_rate'])))


def validate_parallel_worker(launch):
    if launch.get('original_weights') is not True:
        raise ValueError('Expected original base weights')
    if launch.get('tensor_parallel_size') == 2:
        return
    if (launch.get('tensor_parallel_size') == 4
            and launch.get('capacity_profile') == 'lyg0270_four_gpu_memory_v1'
            and launch.get('gpu_ids') == [4, 5, 6, 7]):
        return
    raise ValueError('Expected TP2 or explicitly approved capacity TP4 base worker')


def run_once(inputs, output, worker, frames=124, seed=0, memory=None, memory_position='return_end', *, reference_video=True, guide=True):
    inputs,output,worker=map(Path,(inputs,output,worker));output.mkdir(parents=True,exist_ok=True)
    launch=read(worker/'launch.json');endpoint='http://127.0.0.1:'+str(launch['port'])
    validate_parallel_worker(launch)
    initial,reference=inputs/'initial.png',inputs/'reference.mp4'
    expected=dict(width=1344,height=768,frames=frames,fps=24.)
    if not reference_video and (guide or memory):raise ValueError('Image/text baseline excludes guide and historical memory')
    if reference_video and probe(reference)!=expected:raise ValueError('Reference canvas/native duration mismatch')
    input_names=['initial.png','reference.mp4','prompt.txt'] if reference_video else ['initial.png','prompt.txt']
    for name in input_names:freeze_copy(inputs/name,output/'source'/name)
    extra=dict(task='ref2va',duration=frames/24,aspect_ratio='16:9',short_edge=768,audio_flow_shift=3.,wbench_first_frame_guide=guide)
    tag=hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:40]
    if memory:
        memory=Path(memory);freeze_copy(memory,output/'memory_source.png')
        with Image.open(memory) as im:im.convert('RGB').resize((672,384),Image.Resampling.LANCZOS).save(output/'memory.png')
        extra['h3_image_memory']=dict(png_base64=base64.b64encode((output/'memory.png').read_bytes()).decode(),
            sha256=sha(output/'memory.png'),tag=tag,position=memory_position)
    fields=dict(model='/mnt/minimax-h3/Ref2VA',prompt=(inputs/'prompt.txt').read_text().strip(),width='1344',height='768',
        fps='24',num_inference_steps='51',seed=str(seed),generate_sound='false',flow_shift='12',quality='lossless',extra_params=json.dumps(extra))
    request=dict(fields=fields,endpoint=endpoint,launch_sha256=sha(worker/'launch.json'),
        files_sha256={n:sha(inputs/n) for n in input_names},expected=expected,
        memory_source_sha256=sha(memory) if memory else None,attempt_limit=1)
    if (output/'request.json').exists():
        if read(output/'request.json')!=request:raise ValueError('Frozen model request changed')
    else:write(output/'request.json',request)
    if (output/'complete.json').exists():
        result=read(output/'complete.json')
        if sha(output/'generated.mp4')!=result['sha256']:raise ValueError('Generated output changed')
        return result
    session=requests.Session();session.trust_env=False
    with (worker/'request.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if launch.get('shared_owner'):
            from .pixel_worker import verify_worker
            owner=Path(launch['shared_owner'])
            checked=verify_worker(owner,launch['bundle'])
            if checked['launch_sha256']!=launch['owner_launch_sha256']:
                raise ValueError('Shared H3 worker restarted; explicit rebinding required')
            if (worker/'request.lock').resolve()!=(owner/'request.lock').resolve():
                raise ValueError('Shared worker must use its existing request lock')
        if not (output/'job.json').exists():
            if (output/'submitting.json').exists():raise RuntimeError('Ambiguous submission: inspect saved request; never resubmit')
            response=session.get(endpoint+'/health',timeout=15);response.raise_for_status()
            jobs=all_video_jobs(session,endpoint,timeout=15)
            if any(j['status'] not in ['completed','failed','cancelled','canceled'] for j in jobs):
                raise RuntimeError('Dedicated worker has a live or uninspected job')
            write(output/'submitting.json',dict(at=time.time(),server_log_offset=(worker/'server.log').stat().st_size))
            with ExitStack() as stack:
                media=[(initial,'image/png')]+([(reference,'video/mp4')] if reference_video else [])
                files=[('input_references',(p.name,stack.enter_context(p.open('rb')),mime)) for p,mime in media]
                response=session.post(endpoint+'/v1/videos',data=fields,files=files,timeout=180)
            if not response.ok:write(output/'submission_error.json',dict(status=response.status_code,body=response.text))
            response.raise_for_status();write(output/'job.json',response.json())
        job=read(output/'job.json');print('JOB',job['id'],str(output),flush=True)
        deadline=time.monotonic()+4*3600
        poll_errors=0
        while time.monotonic()<deadline:
            try:
                response=session.get(endpoint+'/v1/videos/'+job['id'],timeout=30);response.raise_for_status();status=response.json()
            except (requests.RequestException,ValueError) as error:
                poll_errors+=1
                write(output/'poll_error.json',dict(at=time.time(),job_id=job['id'],consecutive_errors=poll_errors,error=str(error)))
                # A dead engine may return HTTP 500 for a terminal failed job.
                # Do not spend four hours hiding that failure as network retries.
                if poll_errors>=3:
                    try:
                        listing=all_video_jobs(session,endpoint,timeout=10)
                        terminal=next((j for j in listing if j.get('id')==job['id'] and j.get('status') in ('failed','cancelled','canceled')),None)
                    except (requests.RequestException,ValueError):
                        terminal=None
                    if terminal:
                        write(output/'infrastructure_failure.json',dict(at=time.time(),job=terminal,request_sha256=sha(output/'request.json')))
                        raise RuntimeError('InfrastructureFailure: terminal failed job confirmed by listing; saved identity '+job['id']) from error
                if poll_errors>=12:
                    raise RuntimeError('InfrastructureUnavailable: repeated polling errors; preserve job identity for reconciliation, never blindly resubmit') from error
                time.sleep(5);continue
            poll_errors=0
            write(output/'status.json',status)
            if status.get('status') in ['failed','cancelled','canceled']:raise RuntimeError('Model failed; no resubmission: '+str(status))
            if status.get('status')=='completed':break
            time.sleep(3)
        else:raise TimeoutError('Polling deadline exceeded; job identity preserved')
        if not (output/'generated.mp4').exists():
            temporary=output/'download.mp4'
            with session.get(endpoint+'/v1/videos/'+job['id']+'/content',stream=True,timeout=300) as response:
                response.raise_for_status()
                with temporary.open('wb') as f:
                    for chunk in response.iter_content(1024*1024):f.write(chunk)
            if probe(temporary)!=expected:raise ValueError('Native output shape mismatch; output retained')
            subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(temporary),'-f','null','-'],check=True)
            temporary.replace(output/'generated.mp4')
        since=read(output/'submitting.json');events=[]
        for path in (worker/'audit').glob('*.jsonl'):
            for line in path.read_text().splitlines():
                try:e=json.loads(line)
                except ValueError:continue
                if e.get('at',0)>=since['at']:events.append(e)
        with (worker/'server.log').open('rb') as f:
            f.seek(since['server_log_offset']);log=re.sub(r'\x1b\[[0-9;]*m','',f.read().decode(errors='replace'))
        (output/'server_request.log').write_text(log)
        with Image.open(initial) as im:
            guide_sha=hashlib.sha256(im.convert('RGB').resize((1344,768),Image.Resampling.LANCZOS).tobytes()).hexdigest()
        checks=dict(fifty_forwards='50/50' in log,no_lora_requested='lora' not in fields,
            no_adapter_activation='Activating adapter:' not in log and 'LoRA activation skipped:' not in log,
            guide_encoded=any(e.get('event')=='guide_prepared' and e.get('guide_rgb_sha256')==guide_sha for e in events),
            guide_layout=any(e.get('event')=='guide_layout' and e.get('guide_rows')==1008 and e.get('target_time')==e.get('anchor_time') for e in events))
        if launch.get('shared_owner'):
            pixel_events=[]
            for path in (worker/'audit/pixel').glob('*.jsonl'):
                for line in path.read_text().splitlines():
                    try:event=json.loads(line)
                    except ValueError:continue
                    if event.get('at',0)>=since['at']:pixel_events.append(event)
            checks['pixel_projection_inactive']=not pixel_events and not any('projection' in k for k in extra)
        if not guide:
            del checks['guide_encoded'];del checks['guide_layout']
            checks['guide_not_encoded']=not any(e.get('event') in ['guide_prepared','guide_layout'] for e in events)
        if not reference_video:
            checks['image_only_request']=set(request['files_sha256'])=={'initial.png','prompt.txt'}
            checks['no_history_encoded']=not any(e.get('event') in ['memory_encoded','memory_layout'] for e in events)
            checks['no_projection_encoded']=not any(str(e.get('event','')).startswith('projection_') for e in events)
        if memory:
            checks.update(memory_encoded=any(e.get('event')=='memory_encoded' and e.get('tag')==tag and e.get('sha256')==extra['h3_image_memory']['sha256'] and e.get('num_frames')==frames for e in events),
                memory_layout=any(e.get('event')=='memory_layout' and e.get('tag')==tag and e.get('old_positions_preserved') and e.get('position_policy')==memory_position for e in events))
        write(output/'runtime_audit.json',dict(checks=checks,passed=all(checks.values()),events=events,
            scope='verified base weights and serialized request interval; optional shared pixel hook must be inactive; not tensor-level proof of no adapter'))
        if not all(checks.values()):raise RuntimeError('Output preserved; runtime audit failed, no model retry')
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(output/'generated.mp4'),'-vf',f'select=eq(n\\,{frames-1})','-frames:v','1',str(output/'generated_last.png')],check=True)
        result=dict(sha256=sha(output/'generated.mp4'),probe=expected,frames=frames,guide_verified=guide,
            inference_s=status.get('inference_time_s'),client_elapsed_s=time.time()-since['at'],new_model_call=True,
            output_trimmed=False,attempts=1,quality_review='pending',worker=str(worker))
        write(output/'complete.json',result)
        return result
