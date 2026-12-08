"""Inspect or start configured resident perception workers without evicting work."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time
from world_harness.core import read,write

RETIRED={'lyg0241','lyg0270','lyg0169'}


def ssh(config,worker):
    if worker['host'] in RETIRED:raise ValueError('Retired compute host')
    return ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ControlMaster=auto',
        '-o','ControlPersist=120','-o','ControlPath=/tmp/vla_contact_tool_mux/%C','-F',config['ssh_config'],worker['host']]


def health(config,worker):
    result=subprocess.run(ssh(config,worker)+[shlex.join(['python3',worker['script'],'health','--socket',worker['socket']])],
        capture_output=True,text=True,timeout=60)
    if result.returncode:return dict(ok=False,error=result.stderr[-1500:])
    return json.loads(result.stdout)


def ensure(config):
    result={}
    for kind,worker in config['workers'].items():
        status=health(config,worker)
        if not status.get('ok'):
            # Never start a second loading/running process just because its socket is not ready.
            code='import json,os; from pathlib import Path; p=Path('+repr(worker['state'])+'); r=json.loads(p.read_text()) if p.exists() else {}; print(json.dumps({"alive":bool(r.get("pid") and Path("/proc/"+str(r["pid"])).exists())}))'
            alive=json.loads(subprocess.check_output(ssh(config,worker)+['python3 -c '+shlex.quote(code)],text=True))['alive']
            if not alive:
                if kind=='sam3':
                    from world_harness.auxiliary_gpu import inspect
                    inspect(ssh(config,worker),read(config['vlm_config'])['sam_cohost'])
                    subprocess.run(ssh(config,worker)+['cat > '+shlex.quote(worker['script'])],input=Path(config['worker_source']).read_bytes(),check=True)
                code='import os,subprocess,json; e=dict(os.environ); e.update('+repr(worker['env'])+'); f=open('+repr(worker['log'])+',"a"); p=subprocess.Popen('+repr(worker['argv'])+',stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=e,start_new_session=True); print(json.dumps({"pid":p.pid}))'
                subprocess.run(ssh(config,worker)+['python3 -c '+shlex.quote(code)],check=True)
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                status=health(config,worker)
                if status.get('ok'):break
                time.sleep(2)
        if not status.get('ok') or status.get('kind')!=kind:raise RuntimeError('Resident worker not ready: '+str(status))
        result[kind]=status
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['health','ensure']);p.add_argument('--config',required=True)
    a=p.parse_args();config=read(a.config)
    result=ensure(config) if a.action=='ensure' else {kind:health(config,worker) for kind,worker in config['workers'].items()}
    print(json.dumps(result,indent=2))
