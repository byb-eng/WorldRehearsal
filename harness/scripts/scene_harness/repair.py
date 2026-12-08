"""Reopen a deferred, unchanged final observation without resampling its video."""
import argparse
import fcntl
from pathlib import Path
from world_harness.core import read,write,sha,fingerprint,freeze_copy
from .store import SceneStore


def reopen_deferred(root,number,reason):
    root=Path(root).resolve();store=SceneStore(root/'scene')
    if not reason.strip():raise ValueError('Repair needs a reason')
    with (root/'autonomous/run.lock').open('a') as run_lock,store.lock():
        fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        head,record=store.current();folder=root/'rounds'/f't{number:03d}'
        receipt=read(folder/'complete.json')
        if (record['round']!=number or receipt['revision']!=head
                or not receipt.get('geometry_update_deferred') or receipt['operations']!=0):
            raise ValueError('Only the latest deferred geometry update can be reopened')
        previous=store.snapshot(receipt['parent'])
        if fingerprint(record['world'])!=fingerprint(previous['world']):
            raise ValueError('Cannot reopen a published geometry change')
        later=sorted(p for p in root.glob('t[0-9][0-9][0-9]') if int(p.name[1:])>number)
        for p in later:
            if any((p/n).exists() for n in ('remote_execution.json','output/submitting.json','output/job.json','output/complete.json')):
                raise ValueError('Downstream inference already submitted; preserve its scene history')
        audit=root/'repairs'/f't{number:03d}_{head[:12]}'
        audit.mkdir(parents=True,exist_ok=True)
        freeze_copy(folder/'complete.json',audit/'prior_complete.json')
        for p in later:p.rename(audit/p.name)
        note=dict(round=number,previous_revision=head,reason=reason,video_resampled=False,
            source_video_sha256=receipt['video_sha256'],archived_unsubmitted_segments=[p.name for p in later])
        write(audit/'request.json',note)
        revision=store._commit(dict(parent=head,world=record['world'],round=number-1,
            action='reopen_deferred_observation',reason=reason,evidence=[
                dict(path=str(audit/'prior_complete.json'),sha256=sha(audit/'prior_complete.json')),
                dict(path=str(audit/'request.json'),sha256=sha(audit/'request.json'))],physical_truth_verified=False))
        (folder/'complete.json').unlink()
        write(audit/'complete.json',dict(revision=revision,**note))
        return revision


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--round',type=int,required=True)
    p.add_argument('--reason',required=True);a=p.parse_args();print(reopen_deferred(a.root,a.round,a.reason))
