"""Persistent local broker: fetch evidence, run a read-only visual agent, reply.

Credentials remain on this host. A hash-bound response is delivered once;
transport retries reuse the saved response instead of running another agent.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tarfile
import time
from world_harness.core import read, write, sha
from world_harness.agent_policy import selection, validate_model_record
from world_harness.agent_context import compose_instructions
from worldmark_visual_agent import SCHEMA, INSTRUCTIONS, validate_result

REMOTE='/mnt/workspace/worldmark_first_real_v1'
HOST='root@47.107.113.47'
CLI='/mnt/users/yangbo/miniconda3/bin/codex'
MODEL='gpt-6-astra'
EFFORT='high'


def ssh(node,code):
    return subprocess.run(['ssh','-p',str(node),'-o','BatchMode=yes','-o','ConnectTimeout=10',HOST,
        'python3 -c '+shlex.quote(code)],check=True,capture_output=True,text=True,timeout=45).stdout


def discover(node):
    return json.loads(ssh(node,f'''import json
from pathlib import Path
r=Path({REMOTE!r})/'agent_requests'
print(json.dumps([json.loads(p.read_text()) for p in sorted(r.glob('*/ready.json'))
 if not (p.parent/'response.json').exists() and not (p.parent/'expired.json').exists()]))'''))


def unpack(pack, folder, ready):
    if sha(pack)!=ready['pack_sha256']:raise ValueError('Evidence archive hash mismatch')
    with tarfile.open(pack) as archive:
        members=archive.getmembers()
        if len(members)>8 or sum(m.size for m in members)>25000000:raise ValueError('Excessive evidence pack')
        for member in members:
            if not member.isfile() or Path(member.name).name!=member.name:
                raise ValueError('Unsafe evidence path')
            if member.name!='request.json' and not re.fullmatch(r'0[1-4]_[a-z_]+\.jpg',member.name):
                raise ValueError('Unexpected evidence asset')
            with archive.extractfile(member) as source:
                (folder/member.name).write_bytes(source.read())
    if sha(folder/'request.json')!=ready['request_sha256']:raise ValueError('Request hash mismatch')
    request=read(folder/'request.json')
    if request['request_id']!=ready['request_id']:raise ValueError('Request identity mismatch')
    for item in request['images']:
        if not re.fullmatch(r'0[1-4]_[a-z_]+\.jpg',item['file']):raise ValueError('Unsafe image path')
        if sha(folder/item['file'])!=item['sha256']:raise ValueError('Image hash mismatch')
    return request


def completed_visual_result(folder):
    """Recover only a completed, tool-free agent turn bound to its saved JSON."""
    events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines() if line.strip()]
    forbidden={'command_execution','mcp_tool_call','web_search','file_change'}
    if not events or events[-1].get('type')!='turn.completed':
        raise RuntimeError('Agent turn incomplete; do not resubmit automatically')
    recovered=[]
    for event in events:
        item=event.get('item',{})
        if event.get('type')=='turn.failed' or item.get('type') in forbidden:
            raise RuntimeError('Agent evidence contains terminal errors or unrequested tool use')
        if event.get('type')=='error' or item.get('type')=='error':
            message=event.get('message',item.get('message',''))
            reconnect=re.fullmatch(r'Reconnecting\.\.\. \d+/\d+ \(stream disconnected before completion: .+\)',message)
            fallback=message.startswith('Falling back from WebSockets to HTTPS transport. stream disconnected before completion: ')
            if not (reconnect or fallback):
                raise RuntimeError('Agent evidence contains an unresolved error: '+message)
            # Only a final turn.completed plus the exact saved final JSON below
            # can recover these transport notices. No semantic/tool error passes.
            recovered.append(event)
    messages=[e['item']['text'] for e in events if e.get('type')=='item.completed' and e.get('item',{}).get('type')=='agent_message']
    result=read(folder/'result.json')
    if not messages or json.loads(messages[-1])!=result:
        raise RuntimeError('Saved result differs from completed agent message')
    timing=read(folder/'execution.json') if (folder/'execution.json').exists() else dict(
        elapsed_s=max(0,(folder/'events.jsonl').stat().st_mtime-read(folder/'started.json')['at']),
        completed_at=(folder/'events.jsonl').stat().st_mtime,timing_source='recovered file timestamps')
    invocation=read(folder/'invocation.json')
    model,effort=validate_model_record(invocation)
    argv=invocation['argv']
    if argv[argv.index('--model')+1]!=model or 'model_reasoning_effort="'+effort+'"' not in argv:
        raise ValueError('Agent model differs from recorded CLI invocation')
    return dict(status='ok',result=result,**timing,backend='logged_in_codex_cli',
                **{k:invocation[k] for k in ('requested_model','reasoning_effort','agent_policy','agent_policy_sha256','harness_context') if k in invocation},
                invocation_sha256=sha(folder/'invocation.json'),
                usage=[e.get('usage') for e in events if e.get('usage')],
                recovered_transport_events=recovered,
                agent_input_sha256=sha(folder/'agent_input.txt'),schema_sha256=sha(folder/'schema.json'))


def infer(folder,request,timeout,*,schema=None,instructions=None,validator=None):
    schema=SCHEMA if schema is None else schema
    instructions=INSTRUCTIONS if instructions is None else instructions
    validator=validate_result if validator is None else validator
    chosen=selection(folder,MODEL,EFFORT)
    if any(p.name=='agent_review' for p in (Path(folder), *Path(folder).parents)):
        instructions+='\n'+chosen.get('agent_policy',{}).get('review_instructions','')
    instructions,harness_context=compose_instructions(folder,instructions)
    write(folder/'schema.json',schema)
    prompt=instructions+'\nImage attachment order: '+', '.join(i['file'] for i in request['images'])+'\nInput record:\n'+json.dumps(request,ensure_ascii=False)
    (folder/'agent_input.txt').write_text(prompt)
    command=[CLI,'exec','--skip-git-repo-check','--ephemeral','--sandbox','read-only',
        '--model',chosen['requested_model'],'-c','model_reasoning_effort="'+chosen['reasoning_effort']+'"',
        '-c','approval_policy="never"','--color','never','--json','--cd',str(folder.resolve()),
        '--output-schema',str((folder/'schema.json').resolve()),'--output-last-message',str((folder/'result.json').resolve())]
    for item in request['images']:command+=['--image',str((folder/item['file']).resolve())]
    # --image accepts multiple paths; terminate options before the stdin sentinel.
    # Otherwise '-' can be consumed as one more image and contaminate the prompt.
    command+=['--','-']
    write(folder/'invocation.json',dict(argv=command,**chosen,
        harness_context=harness_context,
        model_evidence='explicit CLI selection; not a server-side model attestation',
        image_sha256={i['file']:sha(folder/i['file']) for i in request['images']}))
    started=time.monotonic()
    with (folder/'events.jsonl').open('w') as out,(folder/'stderr.log').open('w') as err:
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=out,stderr=err,text=True,start_new_session=True)
        try:
            child.communicate(prompt,timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise TimeoutError('Visual agent exceeded time budget')
    if child.returncode:raise RuntimeError(f'Visual agent exited {child.returncode}; see local stderr.log')
    write(folder/'execution.json',dict(elapsed_s=time.monotonic()-started,completed_at=time.time()))
    result=completed_visual_result(folder)
    result['result']=validator(result['result'],request)
    return result


def process(node,ready,base,timeout):
    rid=ready['request_id']
    if not re.fullmatch('[0-9a-f]{32}',rid):raise ValueError('Unsafe request ID')
    folder=base/str(node)/rid;folder.mkdir(parents=True,exist_ok=True)
    response=folder/'response.json'
    if not response.exists():
        subprocess.run(['scp','-q','-P',str(node),'-o','BatchMode=yes','-o','ConnectTimeout=10',
                        f'{HOST}:{REMOTE}/agent_requests/{rid}/pack.tar.gz',str(folder/'pack.tar.gz')],check=True,timeout=60)
        request=unpack(folder/'pack.tar.gz',folder,ready)
        write(folder/'ready.json',ready)
        if (folder/'started.json').exists():
            result=dict(status='error',error='Broker restarted during agent call; no automatic second attempt',elapsed_s=0)
        else:
            write(folder/'started.json',dict(at=time.time(),node=node,request_id=rid))
            try:result=infer(folder,request,timeout)
            except Exception as error:result=dict(status='error',error=repr(error),elapsed_s=0)
        result.update(request_sha256=ready['request_sha256'],request_id=rid)
        write(response,result)
    if read(response)['request_sha256']!=ready['request_sha256']:raise ValueError('Saved response identity mismatch')
    remote=f'{REMOTE}/agent_requests/{rid}'
    subprocess.run(['scp','-q','-P',str(node),'-o','BatchMode=yes','-o','ConnectTimeout=10',str(response),
                    f'{HOST}:{remote}/response.upload'],check=True,timeout=30)
    status=ssh(node,f'''import hashlib,json
from pathlib import Path
p=Path({remote!r}); r=json.loads((p/'response.upload').read_text())
assert hashlib.sha256((p/'request.json').read_bytes()).hexdigest()==r['request_sha256']
if (p/'expired.json').exists():
 (p/'response.upload').unlink(); print('expired_not_applied')
elif (p/'response.json').exists():
 assert (p/'response.json').read_bytes()==(p/'response.upload').read_bytes()
 (p/'response.upload').unlink(); print('already_delivered')
else:
 (p/'response.upload').replace(p/'response.json'); print('delivered')''').strip()
    write(folder/'delivery.json',dict(status=status,at=time.time()))
    return dict(node=node,request_id=rid,status=read(response)['status'],delivery=status)


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--nodes',type=int,nargs='+',default=[1014,1019]);p.add_argument('--concurrency',type=int,default=4)
    p.add_argument('--timeout',type=int,default=240);p.add_argument('--once',action='store_true')
    a=p.parse_args();a.base.mkdir(parents=True,exist_ok=True)
    consent=read(a.base/'consent.json')
    if consent.get('destination')!='logged_in_codex_service' or consent.get('allowed') is not True:
        raise ValueError('Explicit project-image transmission consent required')
    with (a.base/'broker.lock').open('a') as lock,ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active={};errors=[]
        while True:
            for key,future in list(active.items()):
                if future.done():
                    try:print(json.dumps(future.result()),flush=True)
                    except Exception as error:errors.append(dict(at=time.time(),request=str(key),error=repr(error)))
                    del active[key]
            for node in a.nodes:
                try:
                    for ready in discover(node):
                        key=(node,ready['request_id'])
                        if key not in active:active[key]=pool.submit(process,node,ready,a.base,a.timeout)
                except Exception as error:errors.append(dict(at=time.time(),node=node,error=repr(error)))
            write(a.base/'heartbeat.json',dict(at=time.time(),pid=os.getpid(),active=[list(k) for k in active],recent_errors=errors[-10:]))
            if a.once:
                for future in active.values():print(json.dumps(future.result()),flush=True)
                break
            time.sleep(3)


if __name__=='__main__':main()
