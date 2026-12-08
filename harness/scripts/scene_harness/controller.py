"""One resumable scene-maintenance entry point with bounded automatic tool work.

The controlling agent only receives semantic plan/mask/candidate review packets.
It never has to sequence VGGT, SAM retries, fitting, publication or generation.
No job resubmission, service restart or compute-host fallback is automatic.
"""
import argparse
import fcntl
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
import cv2
import numpy as np
from PIL import Image
from world_harness.core import read,write,sha,fingerprint
from world_harness.integrated import obj,STRING
from append_only_v2.primary_review import review,PendingReview
from . import replay
from .surface_masks import associate,directory
from .evidence import joint
from .edit import masks_for

PROJECT=Path(__file__).resolve().parents[2]
RETIRED={'lyg0241','lyg0270','lyg0169'}
REVIEW_SCHEMA=obj(dict(decision=dict(type='string',enum=['accept','reject']),reason=STRING))


def remote(config,host,argv,log):
    if host in RETIRED:raise ValueError('Retired compute host')
    command='cd '+shlex.quote(str(PROJECT))+' && '+shlex.join(argv)
    ssh=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ControlMaster=auto',
         '-o','ControlPersist=120','-o','ControlPath=/tmp/vla_contact_tool_mux/%C','-F',config['ssh_config'],host]
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:subprocess.run(ssh+[command],check=True,stdout=stream,stderr=subprocess.STDOUT)


def usable(folder,image,hint,data,coarse=False):
    from .surface_masks import candidate_supported
    request=read(folder/'request.json')
    if request['initial_sha256']!=image['sha256']:raise ValueError('SAM input changed')
    best=0.;accepted=False
    for query in read(folder/'segmentation_new.json')['queries']:
        for row in query['candidates']:
            path=folder/row['path']
            if sha(path)!=row['sha256']:raise ValueError('SAM output changed')
            mask=cv2.warpPerspective((np.asarray(Image.open(path))>0).astype('uint8'),
                data['source_to_processed'],hint.shape[::-1],flags=cv2.INTER_NEAREST)>0
            overlap=int((mask&hint).sum());iou=float(overlap/max((mask|hint).sum(),1))
            coverage=overlap/max(int(mask.sum()),1)
            accepted|=candidate_supported(row['score'],iou,coverage,coarse)
            best=max(best,iou)
    return accepted,best


def masks(config,plan_path,out):
    from append_only_v2.segment_observation import segment
    out=Path(out);data=joint(out);images=read(out/'views.json')['images'];plan=read(plan_path)
    from .sam_batch import cache_root,prefetch
    cache=cache_root(config);host=config['sam_host']
    if host in RETIRED:raise ValueError('Retired compute host')
    replay_policy=read(config['replay_config']).get('policy',{}) if config.get('replay_config') else {}
    from .expansion import enabled as expansion_enabled
    observation=read(out/'request.json') if (out/'request.json').exists() else {}
    partial_entities=expansion_enabled(observation.get('policy',replay_policy))
    def defer_entity(target,operation,reason):
        write(target/'operation_deferred.json',dict(operation_sha256=fingerprint(operation),
            accepted=False,reason=reason,geometry_published=False))
    partial_views=replay_policy.get('publication_standard')=='coarse_reference' and replay_policy.get('allow_single_view',False)
    if config.get('sam_batch'):prefetch(config,plan,out)
    for operation in plan['operations']:
        if operation['representation']!='depth_surface':continue
        target=directory(operation,out)
        if partial_entities and (target/'operation_deferred.json').exists():
            if read(target/'operation_deferred.json')['operation_sha256']!=fingerprint(operation):
                raise ValueError('Deferred mask operation changed')
            continue
        if (target/'review.json').exists():continue
        if not (target/'selection.json').exists():
            queries=operation.get('segmentation_queries')
            if queries is None:
                # Compatibility with older plans. The instance remains bound
                # to the agent's image polygon and requires visual review.
                query=operation['description'];queries=list(dict.fromkeys([query,query.split()[-1]]))
            if not 1<=len(queries)<=2:raise ValueError('SAM query retry budget exceeded')
            hints=masks_for(operation,len(data['depth']),data['depth'].shape[1:]);folders={};attempts=[]
            for i,hint in sorted(hints.items()):
                for query in queries:
                    key=fingerprint(dict(image=images[i]['sha256'],query=query))[:24];folder=cache/key
                    segment(SimpleNamespace(image=Path(images[i]['path']),output=folder,query=[query],host=host,
                        ssh_config=Path(config['ssh_config']),vlm_config=Path(config['vlm_config'])))
                    ok,overlap=usable(folder,images[i],hint,data,coarse=partial_views)
                    attempts.append(dict(view=i,query=query,folder=str(folder),accepted=ok,hint_iou=overlap))
                    write(target/'sam_attempts.json',dict(attempts=attempts,max_queries_per_view=2))
                    if ok:folders[i]=folder;break
                if i not in folders and not partial_views:
                    write(target/'failure.json',dict(reason='bounded_sam_queries_exhausted',view=i,attempts=attempts))
                    return dict(stage='segmentation_failed',folder=str(target),view=i)
            if not folders:
                write(target/'failure.json',dict(reason='no_segmented_support_views',attempts=attempts))
                if partial_entities:
                    defer_entity(target,operation,'No usable SAM mask after bounded queries')
                    continue
                return dict(stage='segmentation_failed',folder=str(target),view=None)
            associate(operation,out,folders,allow_partial=partial_views)
        context=dict(selection_sha256=sha(target/'selection.json'),operation_sha256=fingerprint(operation))
        instructions='Pink/red tint on RGB marks the selected SAM mask, not natural object color. Inspect every labeled view. Accept useful coarse-reference masks covering the intended visible instance, excluding neighboring objects and preserving real openings. Minor boundary imperfections are acceptable. Masks are evidence, not approval. Reject incorrect instances or severe omissions.'
        if (target/'agent_review/request.json').exists():instructions=(target/'agent_review/instructions.txt').read_text()
        response=review(target/'agent_review',context,[target/'selection.jpg'],schema=REVIEW_SCHEMA,instructions=instructions)
        decision=response['result']
        review_folder=target/'agent_review'
        if decision['decision']!='accept':
            # One fresh, explicit-mask inspection before changing a valid SAM result.
            # Keep the rejected packet intact; this is additional visual evidence.
            from .visual_tools import mask_check_image,MASK_INSTRUCTIONS
            review_folder=target/'agent_review_detail'
            detail=target/'mask_detail.jpg'
            if not (review_folder/'request.json').exists():mask_check_image(target,detail,enlarge=True)
            response=review(review_folder,dict(context,prior_review_sha256=sha(target/'agent_review/response.json')),
                [target/'selection.jpg',detail],schema=REVIEW_SCHEMA,
                instructions=MASK_INSTRUCTIONS+' Inspect the enlarged binary mask directly and independently; an earlier review may have misread a small overlay.')
            decision=response['result']
        if decision['decision']!='accept':
            if partial_entities:
                defer_entity(target,operation,decision['reason'])
                continue
            return dict(stage='segmentation_review_rejected',folder=str(target),reason=decision['reason'])
        write(target/'review.json',dict(accepted=True,selection_sha256=context['selection_sha256'],reason=decision['reason'],
            review_response_path=str((review_folder/'response.json').resolve()),review_response_sha256=sha(review_folder/'response.json')))
    return None


def run(config_path,through):
    config_path=Path(config_path).resolve();config=read(config_path);root=Path(config['root']).resolve()
    folder=root/'controller';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/'config.json').exists() and read(folder/'config.json')!=config:raise ValueError('Controller configuration changed')
        write(folder/'config.json',config)
        def status(stage,**extra):
            value=dict(stage=stage,**extra);write(folder/'progress.json',value);print(value,flush=True);return value
        python=str(PROJECT/'.venv-h3-vllm/bin/python')
        common=['env','PATH=/usr/bin:/bin','OPENBLAS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','PYTHONPATH=scripts',python]
        cfg_path=Path(config['replay_config'])
        if Path(read(cfg_path)['output']).resolve()!=root:raise ValueError('Controller and observation roots differ')
        if through<1:raise ValueError('Invalid round count')
        for number in range(1,through+1):
            if len(read(cfg_path)['videos'])<number:
                if config.get('execution_mode')!='live_closed_loop':
                    raise ValueError('Recorded replay cannot submit video inference')
                from .fresh import is_fresh
                if number==1 and not is_fresh(root):raise ValueError('Import the existing first video before running')
                from .live import prepare,collect,bootstrap
                if number==2:bootstrap(root,config['task_case'])
                segment=root/f't{number:03d}'
                if not (segment/'output/complete.json').exists():
                    if not (segment/'output/job.json').exists():
                        if (segment/'output/submitting.json').exists():raise ValueError('Ambiguous submission; reconcile existing job')
                        status('prepare_reference',round=number);prepare(root,config['task_case'],number)
                    status('generate_or_recover',round=number)
                    if config.get('generation_transport')=='ssh_copy':
                        from .remote_generation import run as remote_generation
                        remote_generation(root,number,config)
                    else:
                        remote(config,config['generation_host'],common+['-m','scene_harness.live','generate','--root',str(root),
                            '--round',str(number),'--worker',config['generation_worker']],segment/'controller_generation.log')
                collect(root,number)
            from .conditioning import enabled,review_output
            if enabled(root):
                status('review_generated_memory',round=number)
                review_output(root,number)
            # Each loop must advance a durable stage or yield to a scene decision.
            for _ in range(12):
                replay.run(cfg_path,number);progress=read(root/'progress.json');stage=progress['stage']
                if stage=='replay_updates_complete':break
                if stage=='needs_vggt':
                    status('joint_vggt',round=number)
                    registry=PROJECT/'artifacts/harness_services/perception_workers.json'
                    resident=read(registry).get('vggt') if registry.exists() else None
                    if resident:
                        remote(config,resident['host'],['python3',resident['script'],'infer','--socket',resident['socket'],
                            '--root',progress['folder']],Path(progress['folder'])/'controller_gpu.log')
                    else:
                        remote(config,config['geometry_host'],['flock','-n',config['geometry_lock']]+common[:-1]+[
                            'CUDA_VISIBLE_DEVICES='+str(config['geometry_gpu']),python,'scripts/prepare_append_only_overlap.py',
                            'infer','--output',progress['folder']],Path(progress['folder'])/'controller_gpu.log')
                    continue
                if stage=='needs_surface_masks':
                    status('segment_and_check',round=number)
                    try:failure=masks(config,progress['plan'],progress['evidence'])
                    except PendingReview as pending:return status('needs_agent_review',round=number,role='mask_review',folder=pending.folder)
                    if failure:return status(**failure,round=number)
                    continue
                if stage in ('needs_scene_plan','needs_scene_visual_review'):
                    return status('needs_agent_review',round=number,role=stage,folder=progress['folder'])
                if enabled(root) and stage in ('alignment_rejected','camera_boundary_rejected','needs_fixed_world_localization',
                        'needs_geometry_repair','scene_visual_review_rejected'):
                    from .deferred import retain
                    retain(root,number,progress)
                    break
                if stage in ('candidate_rejected','needs_existing_region_review'):
                    try:replay.revise(root,number,'Automatic bounded retry after '+stage)
                    except ValueError as error:
                        if enabled(root) and str(error)=='Draft budget exhausted':
                            from .deferred import retain
                            retain(root,number,dict(reason=str(error),details=progress))
                            break
                        return status('update_deferred',round=number,reason=str(error),details=progress)
                    continue
                return status('update_deferred',round=number,details=progress)
            else:raise RuntimeError('Controller transition budget exhausted')
        receipts=[read(p) for p in (root/'rounds').glob('t*/complete.json') if int(p.parent.name[1:])<=through]
        updates=sum(r['action']=='update' for r in receipts);keeps=sum(r['action']=='keep' for r in receipts)
        return status('complete',through=through,revision=read(root/'scene/HEAD.json')['revision'],
            published_updates=updates,retained_world_rounds=keeps,
            outcome='updates_applied' if updates else 'world_retained')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--through',type=int,required=True)
    a=p.parse_args();run(a.config,a.through)
