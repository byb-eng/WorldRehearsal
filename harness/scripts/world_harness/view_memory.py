"""View-scoped memory and missing-object proposals, without changing geometry.

Projection is commanded frustum evidence, NOT measured pose or occlusion. A real
visual agent reconciles it with current RGB before prompt authorship. This module
never promotes a generated object to trusted geometry or changes actor handling.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from .core import fingerprint, read, sha, write
from .integrated import obj, STRING, STRINGS, BOOL, strict, preflight_schema
from .h3_prompt_contract import (POLICY as PROMPT_POLICY, contract as prompt_contract,
    validate_prompt, AUTHOR_INSTRUCTIONS as PROMPT_AUTHOR, GUARD_INSTRUCTIONS as PROMPT_GUARD)

POLICY = 'view_scoped_agent_only_memory_v3'


def project_visibility(world, cameras, width=1344, height=768):
    cams = np.asarray(cameras, dtype=float)
    k = np.asarray(world['intrinsics'], dtype=float)
    if cams.ndim != 3 or cams.shape[1:] != (4, 4) or not len(cams) or not np.isfinite(cams).all():
        raise ValueError('Invalid camera path')
    if k.shape != (3, 3) or not np.isfinite(k).all() or width <= 0 or height <= 0:
        raise ValueError('Invalid projection canvas/intrinsics')
    root = Path(world['source']); rows = []
    for key, item in world['objects'].items():
        asset = root / item['geometry']['path']
        if sha(asset) != item['geometry']['sha256']:
            raise ValueError('Projection geometry hash mismatch: '+key)
        with np.load(asset) as data:
            xyz = data['xyz'].copy()
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError('Invalid geometry: '+key)
        tr = np.asarray(item['transform'], float)
        points = xyz @ tr[:3, :3].T + tr[:3, 3]
        track = world.get('spatial_reference', {}).get('tracks', {}).get(key)
        if track:
            from .spatial_reference import validate_track
            validate_track(track)
            keys = track['keyframes']; times = [v['frame'] for v in keys]
            if times[-1] < len(cams)-1:
                raise ValueError('Track does not cover projected segment')
        samples = []
        for index, cam in enumerate(cams):
            placed = points
            if track:
                offset = np.array([np.interp(index, times, [v['offset'][a] for v in keys]) for a in range(3)])
                yaw = np.deg2rad(np.interp(index, times, [v.get('yaw_deg', 0) for v in keys]))
                c, s = np.cos(yaw), np.sin(yaw)
                rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                centre = points.mean(0)
                placed = (points-centre) @ rotation.T + centre + offset
            local = (placed-cam[:3, 3]) @ cam[:3, :3]
            positive = local[:, 2] > 1e-5
            bbox = None; status = 'outside'
            if positive.any():
                # Conservative around the near plane: cannot assert exclusion.
                if not positive.all():
                    status = 'uncertain_near_plane'
                else:
                    uvw = local @ k.T
                    uv = uvw[:, :2] / uvw[:, 2:3]
                    lo, hi = uv.min(0), uv.max(0)
                    if hi[0] >= 0 and hi[1] >= 0 and lo[0] < width and lo[1] < height:
                        status = 'potentially_visible'
                        bbox = [float(np.clip(lo[0]/width, 0, 1)), float(np.clip(lo[1]/height, 0, 1)),
                                float(np.clip(hi[0]/width, 0, 1)), float(np.clip(hi[1]/height, 0, 1))]
            samples.append(dict(frame=index, status=status, bbox_normalized=bbox))
        visible = [s['frame'] for s in samples if s['status'] == 'potentially_visible']
        uncertain = any(s['status'] == 'uncertain_near_plane' for s in samples)
        phase = ('uncertain' if uncertain else 'outside_segment' if not visible else
                 'visible_at_start' if visible[0] == 0 else 'entering_segment')
        rows.append(dict(object_id=key, phase=phase, rendered_in_reference=item['visible'],
                         first_visible_frame=visible[0] if visible else None,
                         last_visible_frame=visible[-1] if visible else None, samples=samples))
    return dict(policy=POLICY, world_sha256=fingerprint(world), cameras_sha256=fingerprint(cams.tolist()),
                resolution=[width, height], objects=rows, occlusion_tested=False, observed_pose=False,
                basis='projected existing surfaces along commanded path; not visibility ground truth')


def scope_schema(ids):
    item = obj(dict(object_id=dict(type='string', enum=ids),
                    relevance=dict(type='string', enum=['current', 'upcoming', 'omit', 'uncertain']),
                    evidence=dict(type='string', enum=['current_image', 'projected_reentry', 'conflict', 'none']),
                    appearance_text=STRING, reason=STRING))
    missing = obj(dict(label=STRING, description=STRING, sam_query=STRING,
                       bbox_normalized=dict(type='array', items=dict(type='number', minimum=0, maximum=1)),
                       mobility=dict(type='string', enum=['static', 'movable', 'uncertain']),
                       priority=dict(type='string', enum=['required_before_generation', 'record_for_later']),
                       reason=STRING))
    return obj(dict(scene_text=STRING, objects=dict(type='array', items=item),
                    missing_objects=dict(type='array', items=missing),
                    use_image_memory=dict(type='boolean', const=False), image_memory_reason=STRING,
                    image_alignment=dict(type='string', enum=['supported', 'uncertain', 'conflict']),
                    findings=STRINGS))


def projection_for_agent(projection):
    """Keep full-frame projection on disk; send entry/exit and representative bounds."""
    result=deepcopy(projection)
    for item in result['objects']:
        samples=item.pop('samples')
        frames=[s['frame'] for s in samples if s['status']=='potentially_visible']
        intervals=[]
        for frame in frames:
            if intervals and frame==intervals[-1][1]+1:intervals[-1][1]=frame
            else:intervals.append([frame,frame])
        selected={0,len(samples)//2,len(samples)-1}
        if frames:selected.update([frames[0],frames[-1]])
        item['visible_frame_intervals']=intervals
        item['representative_samples']=[s for s in samples if s['frame'] in selected]
    return result


def validate_scope(value, request):
    from historical_image_policy import reject_conditioning_request
    reject_conditioning_request(value)
    ids = [o['id'] for o in request['objects']]
    strict(value, scope_schema(ids))
    if len(value['objects']) != len(ids) or {o['object_id'] for o in value['objects']} != set(ids):
        raise ValueError('Memory scope must cover each canonical object once')
    projected = {o['object_id']: o for o in request['view_projection']['objects']}
    for item in value['objects']:
        if not item['reason'].strip():
            raise ValueError('Memory decisions require evidence')
        if item['relevance'] in ('omit', 'uncertain') and item['appearance_text'].strip():
            raise ValueError('Omitted/uncertain object cannot contribute appearance text')
        if item['relevance'] == 'current' and item['evidence'] != 'current_image':
            raise ValueError('Current appearance requires visual correspondence')
        if item['relevance'] == 'upcoming' and (item['evidence'] != 'projected_reentry' or
                projected[item['object_id']]['phase'] != 'entering_segment'):
            raise ValueError('Upcoming history needs projected entry within THIS segment. Object='+item['object_id']+'; projected phase='+str(projected[item['object_id']]['phase'])+'; declared evidence='+str(item['evidence'])+'. upcoming requires phase entering_segment AND evidence projected_reentry. If visible now use current with actual current-image correspondence; otherwise use uncertain/omit with empty appearance_text. Do not claim visibility or alter the projection to pass.')
        plan=next((o for o in request.get('object_plan',{}).get('objects',[]) if o['object_id']==item['object_id']),{})
        if item['relevance']=='upcoming' and plan.get('identity_memory') is False:
            raise ValueError('Task plan did not request historical identity for this object')
    for item in value['missing_objects']:
        box = item['bbox_normalized']
        if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Missing object needs a valid current-image bounding box')
        if not all(item[k].strip() for k in ('label', 'description', 'sam_query', 'reason')):
            raise ValueError('Missing-object proposal lacks evidence/query')
        if item['mobility'] != 'static' and item['priority'] == 'required_before_generation':
            raise ValueError('Dynamic-object geometry is deferred; record proposal without blocking')
    if value['use_image_memory']:
        if not request['image_memory_candidate_eligible'] or value['image_alignment'] != 'supported':
            raise ValueError('Commanded pose alone cannot authorize whole-image memory')
        if not any(o['relevance'] == 'upcoming' for o in value['objects']):
            raise ValueError('No upcoming object requires historical image conditioning')
    return value


SCOPE_INSTRUCTIONS = '''You select evidence for ONE segment of a world-model harness. Return JSON only; no tools.
Inspect the CURRENT photo, ORIGINAL object-ID photo, NEXT reference preview and optional retrieved history.
Projecting the reference trajectory predicts frustum entry, not measured generated pose or occlusion. Original boxes never locate objects in the current image. Reconcile the projection with visual evidence; do not force identities onto similar objects.
Some secondary dynamics intentionally have reference_geometry=omit_secondary_dynamic. They remain real scene objects and may be visible in CURRENT RGB; their absence from reference must NOT be treated as deletion, a missing-model defect, or a reason to freeze them. Do not propose rebuilding these known objects. Honor task-based identity_memory/state_tracking choices; current appearance remains usable even without historical identity retrieval.
For EVERY canonical object choose current (identified in current RGB), upcoming (projected entry during THIS segment), omit (not relevant to this segment), or uncertain. Preserve omitted objects in long-term state, but give them EMPTY appearance_text. Uncertain correspondence also gets EMPTY appearance_text. Do not mention omitted appearances in scene_text, even in negative instructions. scene_text describes only currently supported environment; do not copy the original caption wholesale.
For current objects describe actual current evidence; for upcoming objects retrieve identity while respecting the latest observed state and unresolved prior drift. Never restore an old ownership/activity state just because it is in an older picture. Do not turn an observation of corruption into a trusted fact.
Seeing an object is not enough to identify its persistent ID. If correspondence to that ID is unclear, choose uncertain with empty appearance_text; generic current appearance may remain in scene_text without assigning the ID. Never mark current while your reason says the individual identity is unresolved. Use supplied historical identity observations to detect inconsistent ID assignments; do not swap similar storefront or bicycle identities between segments.
Discover salient CURRENT objects missing from the inventory, particularly landmarks relevant to identity, interaction or return. Give a current-image normalized bbox [x0,y0,x1,y1], SAM query and priority. Do not invent a world position or equate a new object with an offscreen original. A proposal is not new trusted geometry. required_before_generation is reserved for a STATIC missing target whose geometry is indispensable for an explicitly requested spatial action/contact. Salience alone is NOT such a dependency: an appearance landmark during camera-only navigation is record_for_later, maintained from current RGB meanwhile. Human and other dynamic-object geometry changes are DEFERRED: always record_for_later, never request a new human model or make its construction a blocker. Existing motion/representation stays unchanged. Do not demand all scenery be modeled.
Historical images are agent evidence for text memory only. All models require use_image_memory=false, regardless of visual correspondence or revisit pose. Never provide a historical endpoint/return_end image or historical VAE condition. Current RGB and reference video inputs remain available.
This is evidence selection, not predicted success. Do not use future outputs, benchmark answers or case-specific exception rules.'''


def scoped_context(context, scope):
    """Allowlist, not redaction: historical prose cannot silently reach authorship."""
    relevant = {o['object_id']: o for o in scope['objects'] if o['relevance'] in ('current', 'upcoming')}
    plan = context['object_plan']
    fields = ['object_id', 'mobility', 'behavior', 'direction', 'direction_frame', 'target_id',
              'distance_in_widths', 'local_activity', 'selection']
    motions = []
    for item in plan['objects']:
        if item['object_id'] in relevant:
            motion={k:item[k] for k in fields}
            if item.get('reference_geometry')=='omit_secondary_dynamic':
                motion={k:item[k] for k in ['object_id','mobility','local_activity','selection']}
                motion.update(behavior='delegated_activity',reference_geometry='intentionally_omitted',
                              geometry_root_trajectory='unspecified; do not freeze the actor')
            motions.append(motion)
    result = {k: deepcopy(context[k]) for k in ('case', 'segment', 'task_instruction', 'frames', 'fps',
              'camera_start', 'camera_end', 'input_sha256', 'frozen')}
    result.update(memory_policy=POLICY, scene_text=scope['scene_text'],
        relevant_objects=list(relevant.values()), object_motion=motions,
        unmodeled_current_objects=[dict(label=o['label'], description=o['description']) for o in scope['missing_objects']],
        backend_memory_mode=('extra historical image at target END position (return_end); potential endpoint constraint'
                             if scope['use_image_memory'] else 'no extra historical image supplied to video model'),
        input_limitations='Reference geometry is coarse; unsupported motions remain textual assumptions. Preserve original scaffold.',
        reference_representation=dict(grid='Synthetic coordinate scaffold used in all scenes, including outdoors; grid planes are not evidence of an indoor room.',gray_surfaces='Coarse visible-depth proxies; labels/identity require current-image evidence. Sparse geometry is a coverage limitation, not by itself a different scene.',failure_rule='Still report specific object/camera contradictions when supported. Do not infer indoor location merely from the grid.'),
        render_reference_sha256=context['render_receipt']['reference_sha256'])
    if context.get('camera_motion'):
        result['camera_motion']=deepcopy(context['camera_motion'])
    if context.get('reference_policy'):
        result['reference_policy']=context['reference_policy']
        result['secondary_dynamic_activity']=[dict(local_activity=o['local_activity'],
            identity_correspondence='use current RGB; uncertain canonical IDs need not be assigned',
            reference_geometry='intentionally omitted, not an instruction to erase or freeze')
            for o in plan['objects'] if o.get('reference_geometry')=='omit_secondary_dynamic']
    return result


SCOPED_PREFLIGHT = '''Inspect CURRENT RGB and NEXT reference preview and write the final English prompt. JSON only; no tools.
Use <Picture 1> as actual current appearance and <Video 1> as prescribed spatial and camera-motion guidance, including progression, extent and ending view. Coarse surface detail does not relax motion following. Do not predict named static objects' screen movement, entry/exit or occlusion in prose; the reference already supplies those changes. The input is deliberately view-scoped: do not reconstruct an initial scene caption or introduce historical identities not supplied here. Describe camera separately from activity. Respect exact frozen motions. Preserve geometry/scaffold as guidance, not photographic texture.
Secondary dynamics intentionally omitted from reference still belong in the generated scene. Preserve natural ongoing activity from CURRENT RGB and supplied activity descriptions. Do not infer stationary roots from absence of geometric tracks, do not say "no independent movement" for these actors, and do not erase them. Empty reference object areas are not evidence that the scene is empty. Avoid inventing identity mappings for uncertain actors.
Only relevant_objects may contribute historical identity/appearance. Current unmodeled objects may be described from CURRENT RGB; they have no verified world geometry. Do not substitute one visible object for an upcoming object. Maintain latest observed state and separate uncertain assumptions from fact. Offscreen excluded identities must not appear even in prohibitions. Do not invent historical image input. If backend_memory_mode says return_end, it is a target-END image condition, not merely identity context; reject incompatible endpoint requirements.
Check current/reference/condition consistency and set ready_for_generation=false for meaningful conflict. No future success claims; no new geometry or human rigging. Return ready_for_generation, alignment, findings, segment_prompt, reason.'''


def guard_schema():
    return obj(dict(approved=BOOL, violations=STRINGS, reason=STRING))


def validate_guard(value, request):
    strict(value, guard_schema())
    if value['approved'] and value['violations']:
        raise ValueError('Cannot approve a prompt with unresolved violations')
    if not value['reason'].strip() or (not value['approved'] and not value['violations']):
        raise ValueError('Guard decision requires explicit reasons')
    return value


GUARD_INSTRUCTIONS = '''Independently audit the exact final video-model prompt against CURRENT RGB, NEXT reference, memory scope and source context. JSON only, no tools.
Do not rewrite the prompt or supply extra descriptors. Reject if it contains omitted/uncertain historical appearances (including negative instructions), maps an old identity onto a different current object, asserts a stale state despite conflict, changes camera/action, or misstates the actual image-memory mechanism. The source context may contain irrelevant historical words: they are for checking ONLY, not suggestions for the prompt. A static world object may persist without being described in every segment. Check scene_text and local_activity for indirect leakage too. Permit genuinely current observations even if they resemble old objects, but never infer identity from resemblance alone. Reject missing reference geometry only if essential to the requested action; record proposals are not trusted geometry. A correct JSON schema alone is not approval. approved=true only with no violations. This audits input consistency, not future generation success.'''


def save_discoveries(folder, scope, current, context, scope_response):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    current = Path(current); digest = sha(current)
    records = []
    with Image.open(current) as im:
        for item in scope['missing_objects']:
            proposal = dict(item, source_image_sha256=digest, segment=context['segment'],
                            source_origin='current generated observation' if context['segment'] > 1 else 'initial observation',
                            agent_request_sha256=scope_response['request_sha256'])
            pid = fingerprint(proposal)[:20]
            box = item['bbox_normalized']; w, h = im.size
            pixels = [max(0, int(box[0]*w)), max(0, int(box[1]*h)),
                      min(w, int(np.ceil(box[2]*w))), min(h, int(np.ceil(box[3]*h)))]
            crop = folder/(pid+'.png'); im.crop(pixels).save(crop)
            records.append(dict(proposal, candidate_id=pid, crop=str(crop), crop_sha256=sha(crop),
                status='pending_perception_and_registration', trusted=False,
                registration_requirement='current-view geometry must be aligned to existing world before admission',
                perception_query=dict(id='candidate_'+pid, role='object', label=item['label'],
                                      prompts=[item['sam_query']], geometry_mode='depth_surface')))
    write(folder/'proposals.json', dict(policy=POLICY, source_image=str(current),
        source_image_sha256=digest, records=records, modifies_world=False,
        blocked=any(o['priority']=='required_before_generation' for o in records) and not context.get('reference_execution'),
        reference_edit_already_executed=bool(context.get('reference_execution'))))
    write(folder/'sam_queries.json', [o['perception_query'] for o in records])
    return records


def run_preflight(agent, seg, context, projection, current, reference, original_ids, memory):
    """Real selection -> scoped author -> separate audit, before any model call."""
    seg = Path(seg)
    if memory and sha(memory['path']) != memory['sha256']:
        raise ValueError('Selected memory source changed')
    eligible = False  # All historical RGB is agent-only, independent of model or pose.
    payload = dict(context, view_projection=projection_for_agent(projection), image_memory_candidate_eligible=eligible)
    images = [('current', current), ('next_reference', reference), ('original_ids', original_ids)]
    if memory:
        images.append(('retrieved_memory', Path(memory['path'])))
    scope_instructions=SCOPE_INSTRUCTIONS
    if context.get('reference_execution'):
        from .single_edit_reference import RUNTIME_INSTRUCTIONS
        scope_instructions+=RUNTIME_INSTRUCTIONS
    selected = agent(seg/'agent_memory', payload, images, scope_schema([o['id'] for o in context['objects']]),
                     scope_instructions, validate_scope)
    scope = selected['result']; write(seg/'memory_scope.json', scope)
    discoveries = save_discoveries(seg/'discoveries', scope, current, context, selected)
    if any(o['priority']=='required_before_generation' for o in discoveries) and not context.get('reference_execution'):
        raise ValueError('Required missing geometry pending perception/registration; see discoveries/proposals.json')
    return author_and_guard(agent, seg, payload, scope, current, reference, original_ids, memory)


def _author_and_guard_once(agent, seg, context, scope, current, reference, original_ids, memory,
                     profile='ref2va'):
    """Shared production/diagnostic writer; fixed scope can be replayed honestly."""
    seg = Path(seg)
    if read(seg/'memory_scope.json') != scope:
        raise ValueError('Saved scope differs from prompt authorship input')
    if scope['use_image_memory'] and not memory:
        raise ValueError('Image memory requested without an actual image')
    if memory and sha(memory['path']) != memory['sha256']:
        raise ValueError('Selected memory source changed')
    clean = scoped_context(context, scope)
    saved=seg/'agent_preflight/request.json'
    policy=read(saved).get('prompt_policy',PROMPT_POLICY) if saved.exists() else PROMPT_POLICY
    clean['prompt_contract'] = prompt_contract(profile,policy)
    clean['prompt_policy'] = policy
    single_writer=not (seg/'agent_prompt_guard/request.json').exists()
    if single_writer:
        clean.update(prompt_authorship_mode='single_writer_v1',scope_sha256=sha(seg/'memory_scope.json'))
    feedback=seg/'prompt_repair_state.json'
    if feedback.exists() and read(feedback)['failures']:
        clean['condition_repair_feedback']=read(feedback)['failures'][-1]
    final_images = [('current', current), ('next_reference', reference)]
    if scope['use_image_memory']:
        final_images.append(('return_end_memory', Path(memory['path'])))
    def validate_authorship(value, request):
        strict(value, preflight_schema())
        if value['ready_for_generation'] and value['alignment'] != 'conflict':
            validate_prompt(value['segment_prompt'], request['prompt_contract'])
        return value
    from .condition_repair import REPAIR_INSTRUCTIONS
    writer_instructions=SCOPED_PREFLIGHT+PROMPT_AUTHOR+(REPAIR_INSTRUCTIONS if 'condition_repair_feedback' in clean else '')
    if single_writer:
        writer_instructions+='''\nYou are the sole prompt author; there is no second semantic prompt judge.
The reference uses a synthetic coordinate grid for indoor AND outdoor scenes.
Grid walls/floor are coordinate scaffold, not photographed room walls or evidence
of a different scene. Gray proxies are incomplete geometry, not final appearance.
Use the supplied reference_representation when interpreting it. Report actual
object/camera contradictions with evidence; do not force approval.
Self-check appearance/reference roles, supported current facts and requested motion
before returning the final prompt. Gray/grid proxy appearance must not transfer.
Keep uncertainties in findings/reason. Retention analysis contains ONLY labeled
retention entries; move other prose to the appropriate section. Length is guidance,
not a quota: never invent details or repeat commands to fill 350-500 words.
'''
    if context.get('reference_execution'):
        from .single_edit_reference import RUNTIME_INSTRUCTIONS
        writer_instructions+=RUNTIME_INSTRUCTIONS
    approved = agent(seg/'agent_preflight', clean, final_images, preflight_schema(),
                     writer_instructions, validate_authorship)
    if not approved['result']['ready_for_generation'] or approved['result']['alignment'] == 'conflict':
        raise ValueError('Scoped preflight blocked generation')
    prompt = approved['result']['segment_prompt']
    validate_prompt(prompt, clean['prompt_contract'])
    from .h3_prompt_contract import format_audit
    if single_writer:
        audit=format_audit(prompt,clean['prompt_contract'])
        write(seg/'prompt_contract_check.json',dict(mode='single_writer_v1',semantic_judge_called=False,
            deterministic_format=audit,prompt_policy=policy,prompt_profile=profile,
            prompt_sha256=fingerprint(prompt),scope_sha256=sha(seg/'memory_scope.json'),
            author_request_sha256=sha(seg/'agent_preflight/request.json'),
            author_response_sha256=sha(seg/'agent_preflight/response.json'),
            input_sha256=clean['input_sha256'],use_image_memory=scope['use_image_memory'],
            memory_sha256=memory['sha256'] if scope['use_image_memory'] else None))
        write(seg/'prompt_format_audit.json',dict(audit,author_findings=approved['result']['findings'],
            author_reason=approved['result']['reason'],prompt_sha256=fingerprint(prompt),semantic_judge_called=False))
        return approved,scope['use_image_memory']
    guard_context = dict(context, scope=scope, actual_backend_memory_mode=clean['backend_memory_mode'],
                         prompt_policy=policy, prompt_contract=clean['prompt_contract'],
                         final_prompt=prompt, preflight_request_sha256=approved['request_sha256'])
    if policy==PROMPT_POLICY:
        guard_context['deterministic_prompt_format']=format_audit(prompt,clean['prompt_contract'])
    images = [('current', current), ('next_reference', reference), ('original_ids', original_ids)]
    if memory:
        images.append(('retrieved_memory', Path(memory['path'])))
    guard_instructions=GUARD_INSTRUCTIONS+PROMPT_GUARD
    if context.get('reference_execution'):
        from .single_edit_reference import RUNTIME_INSTRUCTIONS
        guard_instructions+=RUNTIME_INSTRUCTIONS
    guard = agent(seg/'agent_prompt_guard', guard_context, images, guard_schema(),
                  guard_instructions, validate_guard)
    write(seg/'prompt_guard.json', dict(policy=POLICY, approved=guard['result']['approved'],
        prompt_policy=policy, prompt_profile=profile,
        prompt_contract_sha256=fingerprint(clean['prompt_contract']),
        prompt_sha256=fingerprint(prompt), scope_sha256=sha(seg/'memory_scope.json'),
        preflight_request_sha256=approved['request_sha256'],
        guard_request_sha256=guard['request_sha256'], guard_response_sha256=sha(seg/'agent_prompt_guard/response.json'),
        use_image_memory=scope['use_image_memory']))
    if not guard['result']['approved']:
        raise ValueError('Final prompt guard rejected conditions; inspect agent_prompt_guard/response.json')
    write(seg/'prompt_format_audit.json',dict(format_audit(prompt,clean['prompt_contract']),
        author_findings=approved['result']['findings'],author_reason=approved['result']['reason'],
        prompt_sha256=fingerprint(prompt),guard_response_sha256=sha(seg/'agent_prompt_guard/response.json')))
    return approved, scope['use_image_memory']


def author_and_guard(agent, seg, context, scope, current, reference, original_ids, memory, profile='ref2va'):
    from .condition_repair import repair_authorship
    return repair_authorship(_author_and_guard_once,agent,seg,context,scope,current,reference,original_ids,memory,profile)


def verify_submission(request):
    from historical_image_policy import reject_conditioning_request
    reject_conditioning_request(request)
    """GPU-side fail-closed check: a controller flag is not an agent approval."""
    if request.get('memory_policy') != POLICY:
        raise ValueError('Unknown view-memory policy')
    root = Path(request['approval']).parent
    if (root/'prompt_contract_check.json').exists():
        return verify_single_writer(request,root)
    record = read(root/'prompt_guard.json')
    scope = read(root/'memory_scope.json')
    guard = read(root/'agent_prompt_guard/response.json')
    guard_request = read(root/'agent_prompt_guard/request.json')
    text = read(request['approval'])['result']['segment_prompt']
    if (not record['approved'] or record['policy'] != POLICY or
            record['prompt_sha256'] != fingerprint(text) or record['scope_sha256'] != sha(root/'memory_scope.json') or
            record['preflight_request_sha256'] != sha(request['review_request']) or
            record['guard_response_sha256'] != sha(root/'agent_prompt_guard/response.json') or
            record['guard_request_sha256'] != sha(root/'agent_prompt_guard/request.json') or
            guard['request_sha256'] != record['guard_request_sha256'] or
            guard.get('backend') != 'logged_in_codex_cli' or guard.get('status') != 'ok' or
            not guard['result']['approved'] or guard['result']['violations'] or
            guard_request['final_prompt'] != text or guard_request['scope'] != scope):
        raise ValueError('Missing/stale visual prompt approval')
    from .agent_policy import validate_model_record
    validate_model_record(guard)
    reviewed=read(request['review_request'])
    # Archived v2 runs without a prompt-contract marker retain their old verifier.
    # Any new marker requires the complete, hash-bound policy on all records.
    if any(item.get('prompt_policy') or item.get('prompt_contract') for item in
           (request, record, reviewed, guard_request)):
        policy=record.get('prompt_policy')
        expected = prompt_contract(record.get('prompt_profile'),policy)
        if (any(item.get('prompt_policy') != policy for item in
                (request, record, reviewed, guard_request)) or
                reviewed.get('prompt_contract') != expected or
                guard_request.get('prompt_contract') != expected or
                record.get('prompt_contract_sha256') != fingerprint(expected)):
            raise ValueError('Missing/stale H3 prompt contract')
        validate_prompt(text, expected)
    if not reviewed.get('input_sha256') or guard_request.get('input_sha256') != reviewed['input_sha256']:
        raise ValueError('Prompt guard reviewed different image/reference inputs')
    if bool(request.get('memory_image')) != scope['use_image_memory'] or record['use_image_memory'] != scope['use_image_memory']:
        raise ValueError('Image memory differs from approved scope')
    if request.get('memory_image'):
        if sha(request['memory_image']) != guard_request['memory']['selected']['sha256']:
            raise ValueError('Approved historical image changed')


def verify_single_writer(request,root):
    from historical_image_policy import reject_conditioning_request
    reject_conditioning_request(request)
    """Bind a real author response and deterministic checks; no fabricated guard."""
    from .agent_policy import validate_model_record
    record=read(root/'prompt_contract_check.json');author=read(root/'agent_preflight/response.json')
    reviewed=read(root/'agent_preflight/request.json');scope=read(root/'memory_scope.json')
    validate_model_record(author)
    text=author['result']['segment_prompt']
    if (record['mode']!='single_writer_v1' or record['semantic_judge_called'] is not False or
        author.get('status')!='ok' or author.get('backend')!='logged_in_codex_cli' or
        not author['result']['ready_for_generation'] or author['result']['alignment']=='conflict' or
        author['request_sha256']!=sha(root/'agent_preflight/request.json') or
        record['author_request_sha256']!=sha(request['review_request']) or
        record['author_response_sha256']!=sha(request['approval']) or
        record['prompt_sha256']!=fingerprint(text) or
        record['scope_sha256']!=sha(root/'memory_scope.json') or
        reviewed.get('scope_sha256')!=record['scope_sha256'] or
        reviewed.get('prompt_authorship_mode')!='single_writer_v1' or
        record['input_sha256']!=reviewed['input_sha256'] or
        any(request['input_sha256'].get(k)!=v for k,v in record['input_sha256'].items()) or
        bool(request.get('memory_image'))!=scope['use_image_memory'] or
        record['use_image_memory']!=scope['use_image_memory']):
        raise ValueError('Single-writer input/author binding changed')
    expected=prompt_contract(record['prompt_profile'],record['prompt_policy'])
    if reviewed['prompt_contract']!=expected or request['prompt_policy']!=record['prompt_policy']:
        raise ValueError('Single-writer prompt contract changed')
    validate_prompt(text,expected)
    if request.get('memory_image') and sha(request['memory_image'])!=record['memory_sha256']:
        raise ValueError('Historical image changed')
