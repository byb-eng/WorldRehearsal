"""Admit SAM beside the verified, owned VLM; never evict another workload."""
import json
import subprocess
from pathlib import Path


def admit(snapshot, minimum_free_mib=12288):
    if snapshot['gpu_count']!=1:
        raise RuntimeError('Auxiliary SAM requires its configured single GPU')
    if snapshot['used_mib']<=500:
        return 'idle_gpu'
    if snapshot['free_mib']<minimum_free_mib:
        raise RuntimeError('Insufficient free memory beside local VLM')
    if not snapshot.get('owned_server_verified'):
        raise RuntimeError('Resident server identity was not verified')
    if not snapshot['compute_pids'] or not all(snapshot['owned_compute'].get(str(pid),False) for pid in snapshot['compute_pids']):
        raise RuntimeError('Unrelated GPU process; defer SAM without eviction')
    return 'verified_local_vlm_coexistence'


REMOTE_SNAPSHOT=r'''
import json,subprocess,sys
from pathlib import Path
cfg=json.loads(sys.stdin.read())
rows=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
used,free=map(int,rows[0].split(','))
snapshot=dict(gpu_count=len(rows),used_mib=used,free_mib=free,compute_pids=[],owned_compute={},owned_server_verified=False)
if used>500 and cfg:
 launch=json.loads(Path(cfg['launch_file']).read_text());server=int(launch['pid'])
 argv=Path('/proc/'+str(server)+'/cmdline').read_bytes().decode().split('\0')
 snapshot['owned_server_verified']=('vllm.entrypoints.openai.api_server' in argv and '--model' in argv and argv[argv.index('--model')+1]==cfg['model_path'])
 pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines()
 snapshot['compute_pids']=[int(p.strip()) for p in pids if p.strip()]
 for pid in snapshot['compute_pids']:
  current=pid;seen=set()
  while current>1 and current!=server and current not in seen:
   seen.add(current)
   try:current=int(Path('/proc/'+str(current)+'/stat').read_text().rsplit(')',1)[1].split()[1])
   except FileNotFoundError:break
  snapshot['owned_compute'][str(pid)]=current==server
 snapshot['server_pid']=server
print(json.dumps(snapshot))
'''


def inspect(ssh, cohost=None):
    import shlex
    result=subprocess.run(ssh+['python3 -c '+shlex.quote(REMOTE_SNAPSHOT)],
        input=json.dumps(cohost or {}),text=True,capture_output=True,check=True,timeout=30)
    snapshot=json.loads(result.stdout)
    return dict(snapshot=snapshot,admission=admit(snapshot),minimum_free_mib=12288)
