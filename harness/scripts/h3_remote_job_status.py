"""Read-only job observation; an observation failure never authorizes resubmission."""
import json


def probe_source(remote):
    return '''import json
from pathlib import Path
p=Path(REMOTE)
launch=p/'launch.json'
receipt=p/'run/receipt.json'
job=json.loads(launch.read_text()) if launch.exists() else None
alive=False
if job:
    proc=Path('/proc')/str(job['pid'])
    try:
        command=(proc/'cmdline').read_bytes().replace(b'\\0',b' ').decode()
        state=(proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        alive=str(p/'launch.sh') in command and state not in ('Z','X')
    except FileNotFoundError:
        pass
try:
    result=json.loads(receipt.read_text()) if receipt.exists() else {'status':'waiting_for_gpu'}
except json.JSONDecodeError:
    result={'status':'receipt_write_in_progress'}
if job and job.get('resident_root') and result.get('status')=='complete':
    if not (Path(job['resident_root'])/'done'/(p.name+'.json')).exists():
        result=dict(result,status='resident_finalizing')
print(json.dumps({'receipt':result,'launch':job,'process_alive':alive}))
'''.replace('REMOTE', repr(str(remote)), 1)


def classify(observation):
    status = observation['receipt'].get('status')
    if status == 'complete':
        return 'complete'
    if status == 'failed':
        return 'failed'
    if observation['launch'] is None:
        return 'submission_uncertain'
    if not observation['process_alive']:
        return 'process_exited'
    return 'running'
