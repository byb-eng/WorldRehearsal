"""Causal visual memory, actual prompt agents, and durable output reviews.

This adapter reuses world_harness contracts. It never edits world/camera state,
submits a video, or treats a commanded pose as a measured pose.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from world_harness.core import read, write, sha, fingerprint, freeze_copy

POLICY = 'persistent_scene_conditioning_v1'
STAGES = ('agent_memory', 'agent_preflight', 'agent_review')


def frozen(path, value):
    path = Path(path)
    if path.exists() and read(path) != value:
        raise ValueError('Frozen conditioning record changed: '+str(path))
    if not path.exists():
        write(path, value)
    return value


def enabled(root):
    root = Path(root)
    # Independent markers prevent deleting a segment flag from bypassing approval.
    values = [read(p).get('conditioning_policy') for p in
              (root/'controller_config.json', root/'live_run.json', root/'pipeline.json') if p.exists()]
    if not any(values):
        return False  # Archived, explicitly unconverted runs keep their old behavior.
    if len(values) != 3 or any(v != POLICY for v in values):
        raise ValueError('Missing or inconsistent full-harness conditioning policy')
    return True


def agent(*args, **kwargs):
    from run_harness_memory_ablation import agent as call
    # Output-review VLM evidence is explicitly supplied and hash-bound here.
    import os,time
    stage=Path(args[0]).resolve()
    root=next(p for p in stage.parents if (p/'pipeline.json').exists())
    started=time.time();status=dict(stage=stage.name,folder=str(stage),at=started,status='running')
    write(root/'conditioning_progress.json',status)
    old=os.environ.pop('HARNESS_LOCAL_VLM_CONFIG',None)
    try:
        result=call(*args, **kwargs)
        write(root/'conditioning_progress.json',dict(status,status='complete',elapsed_s=time.time()-started))
        return result
    except Exception as error:
        write(root/'conditioning_progress.json',dict(status,status='failed',error=str(error),elapsed_s=time.time()-started))
        raise
    finally:
        if old is not None:os.environ['HARNESS_LOCAL_VLM_CONFIG']=old


def checked_agent(folder):
    from world_harness.agent_policy import validate_model_record
    folder = Path(folder); response = read(folder/'response.json')
    if (response.get('status') != 'ok' or response.get('backend') != 'logged_in_codex_cli'
            or response['request_sha256'] != sha(folder/'request.json')):
        raise ValueError('Missing/stale actual conditioning agent response')
    if validate_model_record(response)[0] != 'gpt-6-luna':
        raise ValueError('Full scene harness requires the configured Luna agent')
    return response


def sample_video(video, output, frames):
    """Fixed-budget, labeled evidence, always decoded from the supplied video."""
    import av
    from world_harness.video_color import frame_image, ACCURATE
    output = Path(output); video = Path(video)
    selected = np.linspace(0, frames-1, 5).astype(int).tolist()
    identity = dict(video_sha256=sha(video), frames=frames, selected=selected)
    receipt = output.with_suffix('.json')
    if receipt.exists():
        old = read(receipt)
        if old['identity'] != identity or old['image_sha256'] != sha(output):
            raise ValueError('Video preview source changed')
        return output
    sheet = Image.new('RGB', (672*3, (384+28)*2), 'white'); draw = ImageDraw.Draw(sheet)
    count = 0
    with av.open(str(video)) as stream:
        for index, frame in enumerate(stream.decode(video=0)):
            count += 1
            if index in selected:
                slot = selected.index(index); x = slot % 3*672; y = slot//3*412
                sheet.paste(frame_image(frame, ACCURATE).resize((672,384)), (x,y+28))
                draw.text((x+8,y+8), f'frame {index} / {frames-1}', fill='black')
    if count != frames:
        raise ValueError('Video preview frame count changed')
    output.parent.mkdir(parents=True, exist_ok=True); sheet.save(output, quality=94)
    frozen(receipt, dict(identity=identity, image_sha256=sha(output)))
    return output



def opening_comparison(initial,video,folder):
    """Make the seam explicit; a contact sheet's final panel is not its opening."""
    import av
    from world_harness.video_color import frame_image,ACCURATE
    folder=Path(folder);target=folder/'opening_comparison.jpg'
    with av.open(str(video)) as stream:first=frame_image(next(stream.decode(video=0)),ACCURATE)
    before=Image.open(initial).convert('RGB').resize((672,384))
    first=first.convert('RGB').resize((672,384))
    error=float(np.abs(np.asarray(before,dtype=float)-np.asarray(first,dtype=float)).mean()/255)
    canvas=Image.new('RGB',(1344,416),'white');draw=ImageDraw.Draw(canvas)
    canvas.paste(before,(0,32));canvas.paste(first,(672,32))
    draw.text((8,8),'SUPPLIED START IMAGE',fill='black')
    draw.text((680,8),'ACTUAL GENERATED FRAME 0 (not final frame)',fill='black')
    folder.mkdir(parents=True,exist_ok=True);canvas.save(target,quality=94)
    diagnostics=dict(initial_sha256=sha(initial),video_sha256=sha(video),
        opening_rgb_mean_absolute_error_0_to_1=error,
        interpretation='Same-size pixel difference supports opening continuity inspection only; not a pose estimate or semantic approval.')
    frozen(folder/'opening_comparison.json',dict(diagnostics,image_sha256=sha(target)))
    return target,diagnostics


def segment_inputs(root, number):
    root = Path(root); folder = root/f't{number:03d}'; cfg = read(root/'config.json')
    from .fresh import is_fresh
    if number == 1 and not is_fresh(root):
        with np.load(folder/'historical_camera.npz') as data:
            cameras = data['c2w'].tolist()
        world = read(cfg['base_world'])
        task = read(Path(read(root/'controller_config.json')['task_case'])/'config.json')['segments'][0]
        return dict(world=world, cameras=cameras, instruction=task['instruction'],
                    initial=folder/'initial.png', reference=folder/'historical_reference.mp4')
    plan = read(folder/'plan.json'); world = read(folder/'world_before.json')
    if fingerprint(world) != plan['world_sha256']:
        raise ValueError('Conditioning world differs from frozen reference')
    return dict(world=world, cameras=plan['cameras'], instruction=plan['instruction'],
                initial=folder/'input/initial.png', reference=folder/'input/reference.mp4')


def inventory(world):
    return [dict(id=key, label=o.get('label',key), evidence_origin=o.get('evidence_origin','unknown'),
                 identity_roots=o.get('identity_roots',[key])) for key,o in world['objects'].items()]


def identities(world):
    return sorted({identity for key,o in world['objects'].items()
                   for identity in [key]+o.get('identity_roots',[])})


def initial_memory(root):
    root = Path(root); cfg = read(root/'config.json'); data = segment_inputs(root,1)
    if data['world'].get('original_image_sha256') and data['world']['original_image_sha256']!=sha(cfg['initial_image']):
        raise ValueError('Initial identity image changed')
    return dict(segment=0, path=str(Path(cfg['initial_image']).resolve()), sha256=sha(cfg['initial_image']),
                origin='external_initial_observation', object_ids=identities(data['world']),
                commanded_pose=data['cameras'][0], pose_chain_consistent=True,
                observed_pose=False, memory_eligible=True)


def history(root, before):
    """Only completed earlier reviews; never inspect future outputs."""
    root = Path(root); memories = [initial_memory(root)]; reviews = []
    for number in range(1,before):
        path = root/f't{number:03d}/memory_commit.json'; row = read(path)
        if row['segment'] != number or row['policy'] != POLICY:
            raise ValueError('Invalid memory sequence')
        for source in row['sources']:
            if sha(source['path']) != source['sha256']:
                raise ValueError('Committed memory evidence changed')
        expected=sha(root/f't{number-1:03d}/memory_commit.json') if number>1 else None
        if row['parent_commit_sha256']!=expected:raise ValueError('Memory parent changed')
        reviewed=checked_agent(root/f't{number:03d}/agent_review')['result']
        if row['review']!=reviewed:raise ValueError('Committed review changed')
        prior_ok=reviews[-1]['memory']['pose_chain_consistent'] if reviews else True
        chain_ok=bool(prior_ok and reviewed['camera_motion']=='consistent' and reviewed['continuity']=='consistent')
        if (row['memory']['pose_chain_consistent']!=chain_ok or
                row['memory']['memory_eligible']!=bool(reviewed['memory_eligible'] and chain_ok)):
            raise ValueError('Memory eligibility differs from actual reviews')
        reviews.append(row)
        update_path=root/'rounds'/f't{number:03d}'/'complete.json'
        geometry_deferred=update_path.exists() and read(update_path).get('geometry_update_deferred',False)
        if row['memory']['memory_eligible'] and not geometry_deferred:
            memories.append(row['memory'])
    return memories, reviews


def select_memory(memories, world, camera_end, before):
    ids = set(identities(world))
    candidates = [m for m in memories if m['segment'] < before and m['memory_eligible']
                  and ids.intersection(m['object_ids'])]
    if not candidates:
        return None, False
    # Adding unrelated objects does not invalidate an existing object's identity.
    selected = min(candidates, key=lambda m: (float(np.linalg.norm(
        np.asarray(m['commanded_pose'])-camera_end)), -m['segment']))
    if sha(selected['path']) != selected['sha256']:
        raise ValueError('Retrieved memory changed')
    match = bool(selected['pose_chain_consistent'] and
                 np.allclose(selected['commanded_pose'],camera_end,atol=1e-6,rtol=0))
    return selected, match


def original_ids(root):
    root = Path(root); cfg = read(root/'config.json'); world = read(cfg['base_world'])
    target = root/'visual_memory/original_ids.jpg'
    identity = dict(image_sha256=sha(cfg['initial_image']),world_sha256=fingerprint(world))
    receipt = target.with_suffix('.json')
    if receipt.exists():
        if read(receipt) != dict(identity=identity,sha256=sha(target)):
            raise ValueError('Original identity evidence changed')
        return target
    im = Image.open(cfg['initial_image']).convert('RGB'); draw = ImageDraw.Draw(im)
    for key,o in world['objects'].items():
        box = o.get('initial_bbox')
        if box:
            draw.rectangle(box,outline='red',width=2); draw.text((box[0]+2,box[1]+2),key,fill='red')
    target.parent.mkdir(parents=True,exist_ok=True); im.save(target,quality=94)
    frozen(receipt,dict(identity=identity,sha256=sha(target)))
    return target


def object_plan(world):
    from world_harness.integrated import REFERENCE_POLICY
    objects=[dict(object_id=key,mobility='static',behavior='keep',direction='none',
        direction_frame='camera',target_id='',distance_in_widths=0,
        local_activity='Persistent spatial structure; preserve ambient activity separately.',
        selection='include',identity_memory=True,reference_role='layout',reference_geometry='include',
        state_tracking=True,reference_reason='Published persistent geometry') for key in world['objects']]
    for item in world.get('secondary_dynamic',[]):
        objects.append(dict(item,mobility='movable',behavior='local_activity',direction='none',
            direction_frame='camera',target_id='',distance_in_widths=0,selection='keep'))
    return dict(source='published_geometry_and_agent_reference_roles',reference_policy=REFERENCE_POLICY,objects=objects)


def review_output(root, number, call=None):
    root = Path(root); folder = root/f't{number:03d}'; cfg = read(root/'config.json')
    item = cfg['videos'][number-1]; data = segment_inputs(root,number)
    if sha(item['path']) != item['sha256']:
        raise ValueError('Output review video changed')
    if (folder/'memory_commit.json').exists():
        history(root,number+1)
        return read(folder/'memory_commit.json')
    memories, prior = history(root,number)
    video = Path(item['path']); frames = item['frames']; world = data['world']
    generated = sample_video(video,folder/'review/generated_preview.jpg',frames)
    reference = sample_video(data['reference'],folder/'review/reference_preview.jpg',frames)
    sources = [dict(path=str(Path(p).resolve()),sha256=sha(p)) for p in
               [video,data['initial'],data['reference'],folder/'last.png']]
    if number>1:
        sources.append(dict(path=str(folder/'world_before.json'),sha256=sha(folder/'world_before.json')))
    else:
        sources.append(dict(path=cfg['base_world'],sha256=sha(cfg['base_world'])))
    opening,opening_diagnostics=opening_comparison(data['initial'],video,folder/'review')
    from world_harness.camera_motion import summarize_camera_path
    context = dict(case=root.name,segment=number,objects=inventory(world),task_instruction=data['instruction'],
        opening_comparison=opening_diagnostics,
        output_sha256=item['sha256'],camera_motion=summarize_camera_path(data['cameras']),
        prior_review=prior[-1]['review'] if prior else None,
        prior_pose_chain_consistent=prior[-1]['memory']['pose_chain_consistent'] if prior else True,
        original_ids_only=memories[0]['object_ids'],
        evidence_limit='Commanded trajectory is not measured localization. Persistent prior drift is unresolved; a locally correct turn does not prove return to the original pose.')
    from world_harness.integrated import review_schema,validate_review,REVIEW_INSTRUCTIONS
    from . import motion_review
    saved_request=folder/'agent_review/request.json'
    detailed_review=(not saved_request.exists() or
                     read(saved_request).get('motion_review_policy')==motion_review.POLICY)
    if detailed_review:
        context['motion_review_policy']=motion_review.POLICY
        review_schema=motion_review.schema
        validate_review=motion_review.validate
        REVIEW_INSTRUCTIONS+=motion_review.INSTRUCTIONS
    # Resident VLM is explicit and its response is bound into the actual agent request.
    from world_harness.local_vlm import observe,SUPERVISION
    vlm = observe(folder/'local_vlm_review','change_observation',
                  [('before',data['initial']),('after_generated',generated)],
                  {k:context[k] for k in ('case','segment','task_instruction')},
                  read(root/'controller_config.json')['vlm_config'])
    context['local_vlm_tool'] = vlm
    (call or agent)(folder/'agent_review',context,
        [('generated',generated),('reference',reference),('start',data['initial']),('original_ids',original_ids(root)),('opening_seam_start_then_frame_zero',opening)],
        review_schema([o['id'] for o in context['objects']]),REVIEW_INSTRUCTIONS+SUPERVISION+' Compare the SUPPLIED START only to ACTUAL FRAME 0 in the explicitly labeled opening pair. Later sampled views intentionally differ during a camera turn. Do not call normal viewpoint change a cut; distinguish minor image synthesis changes from scene corruption. The original ID image labels only original objects, not later additions.',validate_review)
    result = checked_agent(folder/'agent_review')['result']
    validate_review(result,context)
    consistent = bool(context['prior_pose_chain_consistent'] and result['camera_motion']=='consistent'
                      and result['continuity']=='consistent')
    memory = dict(segment=number,path=str(folder/'last.png'),sha256=sha(folder/'last.png'),
        origin='reviewed_generated_observation',observed_pose=False,
        commanded_pose=data['cameras'][-1],pose_chain_consistent=consistent,
        memory_eligible=bool(result['memory_eligible'] and consistent),
        object_ids=[o['object_id'] for o in result['objects']
                    if o['visibility']=='visible' and o['identity']=='consistent'],
        note='Generated view evidence only; never external ground truth. Raw tail remains continuation input.')
    for p in [folder/'agent_review/request.json',folder/'agent_review/response.json',
              folder/'local_vlm_review/request.json',folder/'local_vlm_review/response.json']:
        sources.append(dict(path=str(p),sha256=sha(p)))
    row = dict(policy=POLICY,segment=number,sources=sources,review=result,memory=memory,
               parent_commit_sha256=sha(root/f't{number-1:03d}/memory_commit.json') if number>1 else None,
               new_video_model_calls=0)
    return frozen(folder/'memory_commit.json',row)


def prepare(root, number, call=None):
    from world_harness.view_memory import run_preflight, project_visibility
    from world_harness.camera_motion import summarize_camera_path
    root = Path(root); folder = root/f't{number:03d}'; data = segment_inputs(root,number)
    world = data['world']; cameras = data['cameras']; memories, reviews = history(root,number)
    memory, match = select_memory(memories,world,np.asarray(cameras[-1]),number)
    frames = len(cameras); preview = sample_video(data['reference'],folder/'reference/conditioning_preview.jpg',frames)
    projection = project_visibility(world,cameras)
    frozen(folder/'reference/view_projection.json',projection)
    context = dict(case=root.name,segment=number,task_instruction=data['instruction'],frames=frames,fps=read(folder/'plan.json')['fps'],
        camera_start=cameras[0],camera_end=cameras[-1],camera_motion=summarize_camera_path(cameras),
        objects=inventory(world),object_plan=object_plan(world),
        reference_policy=object_plan(world)['reference_policy'],
        input_sha256={name:sha(folder/'input'/name) for name in ('initial.png','reference.mp4')},
        frozen=dict(world_sha256=fingerprint(world),plan_sha256=sha(folder/'plan.json'),
                    reference_cameras='fixed; observations must adapt to them'),
        render_receipt=dict(reference_sha256=sha(data['reference'])),
        reference_execution=dict(policy='persistent_scene_published',world_sha256=fingerprint(world)),
        memory=dict(selected=memory,match_to_commanded_target=match,
                    mode='return_end only after visual approval; commanded poses are not localization'),
        last_review=reviews[-1]['review'] if reviews else None,
        unresolved_pose_drift=bool(reviews and not reviews[-1]['memory']['pose_chain_consistent']),
        original_id_image_scope=memories[0]['object_ids'],
        historical_identity_observations=[dict(segment=r['segment'],objects=r['review']['objects'])
            for r in reviews if r['memory']['memory_eligible']][-3:])
    previous_update=root/'rounds'/f't{number-1:03d}'/'complete.json'
    if number>1 and previous_update.exists() and read(previous_update).get('geometry_update_deferred'):
        context['unresolved_pose_drift']=True
        context['geometry_update_deferred']=True
    if context['unresolved_pose_drift']:
        context['memory']['match_to_commanded_target'] = False
    frozen(folder/'conditioning_context.json',context)
    approval, use_image = run_preflight(call or agent,folder,context,projection,
        data['initial'],preview,original_ids(root),memory)
    for stage in STAGES[:2]: checked_agent(folder/stage)
    frozen(folder/'approval.json',approval)
    frozen(folder/'review_request.json',read(folder/'agent_preflight/request.json'))
    text = approval['result']['segment_prompt']+'\n'; prompt = folder/'input/prompt.txt'
    if prompt.exists() and prompt.read_text()!=text: raise ValueError('Frozen dynamic prompt changed')
    prompt.write_text(text)
    selected = None
    if use_image:
        selected = folder/'input/memory.png'; freeze_copy(memory['path'],selected)
    from world_harness.view_memory import POLICY as MEMORY_POLICY
    prompt_policy=read(folder/'agent_preflight/request.json')['prompt_policy']
    request = dict(conditioning_policy=POLICY,memory_policy=MEMORY_POLICY,prompt_policy=prompt_policy,
        approval=str(folder/'approval.json'),review_request=str(folder/'review_request.json'),
        memory_image=str(selected) if selected else None,
        input_sha256={name:sha(folder/'input'/name) for name in ('initial.png','reference.mp4','prompt.txt')},
        previous_memory_commit_sha256=sha(root/f't{number-1:03d}/memory_commit.json') if number>1 else None)
    frozen(folder/'conditioning_request.json',request)
    verify(root,number)
    return dict(policy=POLICY,path=str(folder/'conditioning_request.json'),sha256=sha(folder/'conditioning_request.json'))


def verify(root, number):
    from world_harness.view_memory import verify_submission
    root = Path(root); folder = root/f't{number:03d}'; request = read(folder/'conditioning_request.json')
    from historical_image_policy import reject_conditioning_request
    reject_conditioning_request(request)
    if request['conditioning_policy']!=POLICY:raise ValueError('Missing full conditioning contract')
    if request['approval']!=str(folder/'approval.json') or request['review_request']!=str(folder/'review_request.json'):
        raise ValueError('Conditioning approval points outside segment')
    for stage in STAGES[:2]:checked_agent(folder/stage)
    approval=read(folder/'approval.json'); reviewed=read(folder/'review_request.json')
    if approval!=read(folder/'agent_preflight/response.json') or reviewed!=read(folder/'agent_preflight/request.json'):
        raise ValueError('Preflight approval changed')
    if not approval['result']['ready_for_generation'] or approval['result']['alignment']=='conflict':
        raise ValueError('Preflight did not authorize generation')
    if approval['request_sha256']!=sha(folder/'review_request.json'):raise ValueError('Stale preflight approval')
    if (folder/'input/prompt.txt').read_text()!=approval['result']['segment_prompt']+'\n':
        raise ValueError('Submitted prompt differs from approved prompt')
    for name,digest in request['input_sha256'].items():
        if sha(folder/'input'/name)!=digest:raise ValueError('Approved conditioning input changed')
    if set(request['input_sha256'])!={'initial.png','reference.mp4','prompt.txt'}:
        raise ValueError('Missing conditioning inputs')
    if reviewed['input_sha256']!={name:request['input_sha256'][name] for name in ('initial.png','reference.mp4')}:
        raise ValueError('Agent reviewed different conditioning inputs')
    history(root,number)
    expected_commit=sha(root/f't{number-1:03d}/memory_commit.json') if number>1 else None
    if request['previous_memory_commit_sha256']!=expected_commit:
        raise ValueError('Previous output review changed')
    context=read(folder/'conditioning_context.json')
    if context['frozen']['plan_sha256']!=sha(folder/'plan.json'):
        raise ValueError('Conditioning trajectory changed')
    verify_submission(request)
    return request.get('memory_image')
