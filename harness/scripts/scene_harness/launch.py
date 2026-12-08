"""Detach/resume the complete harness using the project's actual virtualenv."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time
from world_harness.core import read,write,sha,freeze_copy

PROJECT=Path(__file__).resolve().parents[2]



def prepare_extension(folder,through):
    """Archive a shorter completion before resuming the same persistent run."""
    folder=Path(folder);complete=folder/'complete.json'
    if complete.exists():
        old=read(complete)
        if old['through']<through:
            target=folder/'completion_history'/f'through_{old["through"]:03d}_{sha(complete)[:12]}.json'
            freeze_copy(complete,target);complete.unlink()
            write(folder/'progress.json',dict(stage='launching_continuation',through=through,
                previously_completed_through=old['through'],previous_completion=str(target),at=time.time()))


def run(root,through):
    root=Path(root).resolve();folder=root/'autonomous';folder.mkdir(exist_ok=True)
    from .workflow import verify
    verify(root)
    with (folder/'launch.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (folder/'run.lock').open('a') as running:
            fcntl.flock(running,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=root/'launch.json'
        if previous.exists():
            old=read(previous);cmd=Path('/proc')/str(old['pid'])/'cmdline'
            if cmd.exists() and b'scene_harness.autonomous' in cmd.read_bytes().split(b'\0'):
                raise RuntimeError('This harness is already running')
            write(root/'launch_history'/f'{old["pid"]}_{int(old["at"])}.json',old)
        prepare_extension(folder,through)
        # Resolving this symlink would discard pyvenv.cfg and load base packages.
        python=PROJECT/'.venv-h3-vllm/bin/python'
        argv=[str(python),'-u','-m','scene_harness.autonomous','--root',str(root),'--through',str(through)]
        env=dict(os.environ);env.update(PYTHONPATH=str(PROJECT/'scripts'),OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with (root/'autonomous_run.log').open('a') as log:
            child=subprocess.Popen(argv,cwd=PROJECT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                env=env,start_new_session=True)
        record=dict(pid=child.pid,at=time.time(),argv=argv,segments=through,
            controller_sha256=sha(root/'controller_config.json'),
            source_sha256={str(p.relative_to(PROJECT)):sha(p) for p in (PROJECT/'scripts/scene_harness').glob('*.py') if not p.name.startswith('test_')})
        write(previous,record)
        write(folder/'progress.json',dict(stage='launched',through=through,pid=child.pid,at=record['at']))
        return record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--through',type=int,required=True)
    a=p.parse_args();record=run(a.root,a.through);print(dict(pid=record['pid'],segments=record['segments']))
