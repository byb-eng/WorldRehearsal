"""Publish C's unchanged support-union builder inside the persistent live loop.

The upstream mask-selection agent owns the semantic choice. There is no second
whole-scene semantic review. Localization and asset integrity remain required.
"""
from pathlib import Path
from world_harness.core import read,write,sha,fingerprint
from append_only_v2.primary_review import PendingReview
from .extreme_reference import build,POLICY
from .store import verify_world


def check_candidate(before,after):
    verify_world(before);verify_world(after)
    for key in ('coordinate_frame','intrinsics','render_scale','background','source'):
        if before.get(key)!=after.get(key):raise ValueError('C update changed world '+key)
    if any(after['objects'].get(k)!=v for k,v in before['objects'].items()):
        raise ValueError('C update changed a historical object')
    return sorted(set(after['objects'])-set(before['objects']))


def update(root,number,config,store,parent,record,out,policy,history):
    from .mask_first import prepare,verify_catalog,POLICY as FRONTEND
    from .world_anchor import run as localize
    from .evidence import joint
    root=Path(root);out=Path(out);folder=root/'rounds'/f't{number:03d}'
    execution=folder/'high_coverage_v1_9';execution.mkdir(parents=True,exist_ok=True)
    def status(stage,**kw):
        write(root/'progress.json',dict(stage=stage,round=number,old_scene_retained=True,**kw));return False
    if not policy['_placement']['eligible_views']:
        return status('needs_geometry_repair',reason='No localized observation views',next_generation_blocked=True)
    if policy.get('placement_mode')=='observed_shared_world_v1':
        anchored=read(out/'alignment.json')
        write(execution/'world_anchor/report.json',dict(accepted=anchored['accepted'],mode='shared_observation_similarity_v1',parent_world_sha256=fingerprint(record['world']),legacy_proxy_depth_gate_required=False,alignment_sha256=sha(out/'alignment.json'),metric_truth_claimed=False))
    else:
        anchored=localize(record['world'],out,history,execution/'world_anchor')
    if not anchored['accepted']:
        return status('needs_fixed_world_localization',audit=str(execution/'world_anchor/report.json'))
    images=read(out/'views.json')['images'];views=([len(policy['frames'])] if policy.get('mask_observation')=='last_current_frame' else list(range(1,len(policy['frames'])+1)))
    control=read(root/'controller_config.json')
    cache=root/'controller/mask_first'/fingerprint(dict(images=[images[i]['sha256'] for i in views],frontend_policy=FRONTEND))[:24]
    from .reference_roles import dynamics
    control=dict(control,task_instruction=read(root/f't{number:03d}'/'plan.json')['instruction'])
    task_config=read(Path(read(root/'live_run.json')['task_case'])/'config.json')
    if task_config.get('protocol','').startswith('WorldMark first_view/real'):
        control['task_scope']='camera_navigation_only'
    prepare(cache,images,views,control);catalog=verify_catalog(cache/'catalog.json')
    if not any(r['view'] in policy['_placement']['eligible_views'] for r in catalog['selected']):
        return status('needs_geometry_repair',reason='No reviewed mask in localized views',next_generation_blocked=True)
    request=dict(policy=POLICY,parent_revision=parent,catalog_sha256=sha(cache/'catalog.json'),
        geometry_sha256=sha(out/'joint_geometry.npz'),placement_sha256=policy['_placement']['sha256'])
    if (execution/'request.json').exists() and read(execution/'request.json')!=request:
        raise ValueError('Frozen C update inputs changed')
    write(execution/'request.json',request)
    draft=execution/'draft'
    if not (execution/'draft_receipt.json').exists():
        candidate=build(record['world'],joint(out),policy,out,catalog,draft)
        candidate['secondary_dynamic']=dynamics(catalog)
        write(draft/'world.json',candidate)
        write(execution/'draft_receipt.json',dict(world_sha256=sha(draft/'world.json'),
            hierarchy_sha256=sha(draft/'hierarchy.json'),report_sha256=sha(draft/'build_report.json')))
    receipt=read(execution/'draft_receipt.json')
    for name,key in [('world.json','world_sha256'),('hierarchy.json','hierarchy_sha256'),('build_report.json','report_sha256')]:
        if sha(draft/name)!=receipt[key]:raise ValueError('Frozen C draft changed')
    candidate=read(draft/'world.json');added=check_candidate(record['world'],candidate)
    plan=dict(policy=POLICY,operations=[dict(action='add',region_id=k,replace_ids=[],
        representation='observed_support_patch',description=candidate['objects'][k]['label'],
        support=[dict(view=candidate['objects'][k]['evidence']['view'])]) for k in added],
        physical_identity_inferred=False)
    write(execution/'plan.json',plan)
    check=dict(accepted=True,parent_revision=parent,candidate_sha256=fingerprint(candidate),plan_sha256=fingerprint(plan),
        checks=dict(old_objects_unchanged=True,fixed_world_unchanged=True,reviewed_masks_bound=True),
        world_anchor=dict(path=str((execution/'world_anchor/report.json').resolve()),sha256=sha(execution/'world_anchor/report.json')),
        scope='C support-union publication; no sparse per-object centroid gate; not metric truth')
    evidence=[dict(path=str(p.resolve()),sha256=sha(p)) for p in
        [execution/'request.json',execution/'draft_receipt.json',draft/'world.json',draft/'hierarchy.json',
         draft/'build_report.json',cache/'catalog.json',out/'views.json',out/'alignment.json',out/'joint_geometry.npz',
         execution/'world_anchor/report.json',Path(policy['_placement']['path'])]]
    # The real upstream mask-selection agent is the sole semantic decision.
    # Bind its evidence to this exact candidate; this is NOT a visual approval.
    from .mask_admission import create
    admission=create(parent,candidate,cache/'catalog.json',draft/'hierarchy.json',
                     execution/'mask_admission.json')
    check['mask_selection_admission']=admission
    evidence.append(admission)
    write(execution/'validation.json',check)
    revision=store.publish(parent,candidate,number,evidence,plan,check)
    write(folder/'complete.json',dict(revision=revision,parent=parent,round=number,
        action='update' if added else 'keep',operations=len(added),video_sha256=config['videos'][number-1]['sha256'],
        new_video_calls=0,observation_path=str(out.resolve()),observation_alignment_sha256=sha(out/'alignment.json'),
        validation_sha256=sha(execution/'validation.json'),execution=str(execution),world_update_policy=POLICY,
        causal_closed_loop_generation=config['videos'][number-1].get('generation',{}).get('provider')=='scene_harness.live',
        general_method_validated=False))
    return True
