"""One entry point: sequential scene replay, internal agents, references and delivery."""
import argparse
import fcntl
from pathlib import Path
import time
from world_harness.core import read,write
from .reprocess import advance
from .decision_agent import answer,retry_timeout
from .vlm_transport import VisualToolFailure


def run(root,through):
    from .agent_config import ensure
    ensure(root)
    root=Path(root).resolve();config=read(root/'controller_config.json');folder=root/'autonomous';folder.mkdir(exist_ok=True)
    with (folder/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for step in range(200):
            from .workflow import verify as verify_workflow
            verify_workflow(root)
            if config.get('execution_mode')=='live_closed_loop':
                from .live_loop import advance as advance_live
                result=advance_live(root,through)
            else:result=advance(root,through)
            write(folder/'progress.json',dict(at=time.time(),step=step,**result));print(result,flush=True)
            if result['stage']=='needs_geometry_repair':return result
            if result['stage']=='needs_agent_review':
                try:answer(result['folder'],config)
                except VisualToolFailure as error:
                    failure=dict(stage='visual_tool_failed',round=result.get('round'),
                        folder=error.folder,error=str(error),at=time.time(),video_retried=False)
                    write(folder/'progress.json',failure)
                    write(root/'controller/progress.json',failure)
                    print(failure,flush=True)
                    return failure
                except TimeoutError as error:
                    retry_timeout(result['folder'],error)
                    print(dict(stage='agent_timeout_retry',folder=result['folder']),flush=True)
                continue
            if result['stage'] in ('sequential_replay_complete','live_sequence_complete'):
                live=result['stage']=='live_sequence_complete'
                if live:
                    from .live_compare import run as compare
                else:
                    from .reprocess_compare import run as compare
                output=root/'delivery'
                if live and (output/'manifest.json').exists():
                    previous_delivery=read(output/'manifest.json')
                    if len(previous_delivery.get('sources',[]))!=through:
                        output=root/'deliveries'/f'through_{through:02d}'
                if not (output/'manifest.json').exists():compare(root,through,output)
                from .fresh import is_fresh
                reused_first=not is_fresh(root)
                final=dict(stage='complete',through=through,video=str(output/'reference_generation.mp4'),
                    next_reference=None if live else str(root/f't{through+1:03d}'/'input/reference.mp4'),
                    new_video_model_calls=through-int(reused_first) if live else 0,actual_conditioning=live)
                from .conditioning import enabled,history,verify,POLICY
                if live and enabled(root):
                    history(root,through+1)
                    for number in range(2 if reused_first else 1,through+1):verify(root,number)
                    final.update(conditioning_policy=POLICY,output_reviews=through,
                        dynamic_prompts=through-int(reused_first),first_segment_reused=reused_first)
                if (root/'regeneration.json').exists():
                    regeneration=read(root/'regeneration.json')
                    final.update(run_kind='authorized_regeneration',first_segment_reused=True,
                        new_video_model_calls=through-regeneration['segment']+1,
                        prior_attempt_evidence_used=regeneration['prior_attempt_evidence_used'])
                write(folder/'complete.json',final);write(folder/'progress.json',final);print(final,flush=True);return final
            if result['stage'] in ('segmentation_failed','segmentation_review_rejected','update_deferred'):
                from .replay import revise
                number=result.get('round',result.get('details',{}).get('round'))
                attempts=sorted((root/'rounds'/f't{number:03d}'/'attempts').glob('[0-9][0-9][0-9]'))
                if attempts:
                    write(attempts[-1]/'tool_failure.json',dict(accepted=False,stage=result['stage'],details=result))
                    try:revise(root,number,'Autonomous tool/visual feedback: '+str(result))
                    except ValueError as error:
                        from .conditioning import enabled
                        if not enabled(root) or str(error)!='Draft budget exhausted':raise
                        from .deferred import retain
                        retain(root,number,result)
                    continue
            raise RuntimeError('Autonomous stage needs a supported recovery: '+str(result))
        raise RuntimeError('Autonomous decision budget exhausted')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--through',type=int,default=3)
    a=p.parse_args();run(a.root,a.through)
