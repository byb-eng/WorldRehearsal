"""Object-only contracts and durable state for the integrated visual harness.

The original renderer and world assets remain authoritative. Generated observations
and planned trajectories are explicitly different from trusted scene facts.
"""
from copy import deepcopy
import math
from pathlib import Path

import numpy as np

from .agent_motion import schema as motion_schema, validate_plan, compile_plan
from .core import fingerprint, read, sha, write

VERSION = 'integrated_object_harness_v1'
REFERENCE_POLICY = 'task_relevant_geometry_v1'
REFERENCE_FIELDS = ('reference_role', 'reference_geometry', 'identity_memory', 'state_tracking', 'reference_reason')


def strict(value, spec, path='result'):
    kind = spec['type']
    valid = {'object': isinstance(value, dict), 'array': isinstance(value, list),
             'string': isinstance(value, str), 'boolean': type(value) is bool,
             'integer': type(value) is int,
             'number': type(value) in (int, float) and math.isfinite(value)}
    if not valid[kind]:
        raise ValueError(f'{path}: expected {kind}')
    if 'enum' in spec and value not in spec['enum']:
        raise ValueError(f'{path}: invalid enum')
    if kind in ('number', 'integer'):
        if value < spec.get('minimum', -math.inf) or value > spec.get('maximum', math.inf):
            raise ValueError(f'{path}: out of bounds')
    if kind == 'object':
        if set(value) != set(spec['properties']):
            raise ValueError(f'{path}: unknown/missing fields')
        for key, field in spec['properties'].items():
            strict(value[key], field, path+'.'+key)
    if kind == 'array':
        for index, item in enumerate(value):
            strict(item, spec['items'], f'{path}[{index}]')
    return value


def obj(fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


STRING = dict(type='string')
STRINGS = dict(type='array', items=STRING)
BOOL = dict(type='boolean')


def protected(world):
    """Only per-object visibility/transform and motion tracks may differ."""
    value = deepcopy(world)
    for item in value['objects'].values():
        for field in ('transform', 'visible', 'state_version'):
            item.pop(field, None)
    spatial = value.get('spatial_reference', {})
    for field in ('tracks', 'dynamic_object_ids'):
        spatial.pop(field, None)
    return fingerprint(value)


def assert_boundary(base, candidate):
    if protected(base) != protected(candidate):
        raise ValueError('Protected reference foundation changed')
    for key, item in candidate['objects'].items():
        transform = np.asarray(item['transform'], float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError('Invalid object transform: '+key)
        if not np.array_equal(transform[:3, :3], np.asarray(base['objects'][key]['transform'])[:3, :3]):
            raise ValueError('This executor only supports object translation')
        if not np.array_equal(transform[3], [0, 0, 0, 1]) or type(item['visible']) is not bool:
            raise ValueError('Invalid object placement/visibility')


def plan_schema(ids, reference_policy=None):
    result = motion_schema(ids)
    fields = result['properties']['objects']['items']['properties']
    fields.update(selection=dict(type='string', enum=['keep', 'exclude_duplicate', 'exclude_invalid']),
                  duplicate_of=STRING, selection_reason=STRING)
    if reference_policy:
        if reference_policy != REFERENCE_POLICY:raise ValueError('Unknown reference selection policy')
        fields.update(reference_role=dict(type='string',enum=['layout','landmark','task_actor','background_dynamic','uncertain']),
                      reference_geometry=dict(type='string',enum=['include','omit_secondary_dynamic']),
                      identity_memory=BOOL,state_tracking=BOOL,reference_reason=STRING)
    result['properties']['objects']['items']['required'] = list(fields)
    return result


def validate_object_plan(value, request):
    policy=request.get('reference_policy')
    strict(value, plan_schema([o['id'] for o in request['objects']],policy))
    clean = deepcopy(value)
    known = {o['id'] for o in request['objects']}
    decisions = {o['object_id']: o for o in value['objects']}
    fixed={o['id'] for o in request['objects'] if o.get('observed_mobility')=='static'}
    for item in value['objects']:
        if item['object_id'] in fixed and (item['mobility']!='static' or item['behavior']=='translate'
            or item.get('reference_geometry')=='omit_secondary_dynamic'):
            raise ValueError('Reviewed fixed structure cannot become incidental moving traffic')
    if policy:
        for item in value['objects']:
            if not item['reference_reason'].strip():raise ValueError('Reference selection requires a task-based reason')
            omitted=item['reference_geometry']=='omit_secondary_dynamic'
            secondary=item['reference_role']=='background_dynamic'
            if secondary != omitted:
                raise ValueError('Background dynamics must omit geometry; other roles must retain geometry')
            if omitted and (item['mobility']=='static' or item['selection']!='keep' or item['behavior']=='translate'):
                raise ValueError('Omit only secondary dynamics; keep identity and delegate activity without a rigid track')
            if omitted and not item['local_activity'].strip():
                raise ValueError('Omitted dynamics must retain activity instructions, not vanish or freeze')
        omitted={o['object_id'] for o in value['objects'] if o['reference_geometry']=='omit_secondary_dynamic'}
        if any(o['target_id'] in omitted for o in value['objects']):
            raise ValueError('Interaction target requires geometry; cannot classify it as background dynamic')
    for item in clean['objects']:
        if policy:
            for field in REFERENCE_FIELDS:item.pop(field)
        selection = item.pop('selection'); duplicate = item.pop('duplicate_of')
        reason = item.pop('selection_reason')
        if not reason.strip():
            raise ValueError('Object selection requires a reason')
        if selection != 'keep':
            if item['confidence'] < .8 or item['behavior'] != 'stationary':
                raise ValueError('Exclude only clearly invalid/duplicate stationary geometry')
            if selection == 'exclude_duplicate':
                if duplicate not in known-{item['object_id']} or decisions[duplicate]['selection'] != 'keep':
                    raise ValueError('Duplicate exclusion must retain its canonical object')
        if selection != 'exclude_duplicate' and duplicate:
            raise ValueError('Unexpected duplicate relation')
    validate_plan(clean, request)
    return value


def compile_objects(base, world, plan, request):
    assert_boundary(base, world)
    validate_object_plan(plan, request)
    clean = deepcopy(plan)
    for item in clean['objects']:
        for name in ('selection', 'duplicate_of', 'selection_reason') + (REFERENCE_FIELDS if request.get('reference_policy') else ()):
            item.pop(name)
    candidate, audit = compile_plan(world, clean, request)
    # Reuse trajectory compilation, discard its old hardcoded scaffold defaults.
    spatial = deepcopy(world['spatial_reference'])
    spatial['tracks'] = candidate['spatial_reference']['tracks']
    spatial['dynamic_object_ids'] = candidate['spatial_reference']['dynamic_object_ids']
    candidate['spatial_reference'] = spatial
    for item in plan['objects']:
        key = item['object_id']
        candidate['objects'][key]['visible'] = (world['objects'][key]['visible'] and item['selection'] == 'keep'
            and item.get('reference_geometry') != 'omit_secondary_dynamic')
    assert_boundary(base, candidate)
    audit.update(protected_before=protected(base), protected_after=protected(candidate),
                 selection={o['object_id']: o['selection'] for o in plan['objects']},
                 object_ids_deleted=False, scaffold_policy='exact base renderer grid held fixed')
    if request.get('reference_policy'):
        audit.update(reference_policy=REFERENCE_POLICY,
            reference_decisions={o['object_id']:{k:o[k] for k in REFERENCE_FIELDS} for o in plan['objects']},
            omitted_secondary_dynamic_ids=[o['object_id'] for o in plan['objects'] if o['reference_geometry']=='omit_secondary_dynamic'],
            omission_scope='rendered reference only; world identities, observations and memory records retained')
    return candidate, audit


def preflight_schema():
    return obj(dict(ready_for_generation=BOOL, alignment= dict(type='string', enum=['consistent','uncertain','conflict']),
                    findings=STRINGS, segment_prompt=STRING, reason=STRING))


def review_schema(ids):
    item = obj(dict(object_id=dict(type='string', enum=ids),
                    visibility=dict(type='string', enum=['visible','occluded_or_offscreen','uncertain']),
                    identity=dict(type='string', enum=['consistent','drift','uncertain']),
                    motion=dict(type='string', enum=['supported','conflict','uncertain','not_requested']),
                    observation=STRING, confidence=dict(type='number',minimum=0,maximum=1)))
    return obj(dict(camera_motion=dict(type='string',enum=['consistent','conflict','uncertain']),
                    continuity=dict(type='string',enum=['consistent','cut_or_corruption','uncertain']),
                    memory_eligible=BOOL, scene_observation=STRING, findings=STRINGS,
                    objects=dict(type='array',items=item), next_segment_advice=STRING))


def validate_review(result, request):
    ids = [o['id'] for o in request['objects']]
    strict(result, review_schema(ids))
    if len(result['objects']) != len(ids) or {o['object_id'] for o in result['objects']} != set(ids):
        raise ValueError('Output review must cover all canonical objects')
    if result['memory_eligible'] and (result['continuity'] != 'consistent' or
       result['camera_motion'] != 'consistent' or any(o['identity']=='drift' for o in result['objects'])):
        raise ValueError('Drift/uncertain pose cannot be admitted as reliable view memory')
    return result


def commit_state(state, plan, audit, review, video_sha, last_image, camera_end, review_sha):
    """Advance once, retaining observations and hypotheses without rewriting truth."""
    result = deepcopy(state); revision = state['revision']+1
    result['revision'] = revision
    result['current_observation'] = dict(path=str(last_image), sha256=sha(last_image), origin='generated')
    result['commanded_pose'] = camera_end
    result['observed_pose'] = None
    result['last_review'] = review
    result['history'].append(dict(revision=revision, video_sha256=video_sha, review_sha256=review_sha,
                                 observation=result['current_observation'], findings=review['findings']))
    by_id = {o['object_id']:o for o in review['objects']}
    for key, value in audit['compiled_motion'].items():
        evidence = by_id[key]
        if evidence['motion'] == 'supported' and evidence['identity']=='consistent':
            t = np.asarray(result['world_hypothesis']['objects'][key]['transform'])
            t[:3,3] += np.asarray(value['offset'])
            result['world_hypothesis']['objects'][key]['transform'] = t.tolist()
            result['hypotheses'][key] = dict(basis='planned displacement with qualitative generated-motion support; not measured 3D',
                                            revision=revision, offset=value['offset'])
        else:
            result['hypotheses'][key] = dict(basis='motion not verified; retain prior placement',revision=revision,
                                            proposed_offset=value['offset'],review=evidence['motion'])
    # Original trusted scene and original identity image are NEVER overwritten.
    if review['memory_eligible']:
        result['memories'].append(dict(**result['current_observation'],revision=revision,
                                      commanded_pose=camera_end, observed_pose=None,
                                      world_signature=fingerprint(result['world_hypothesis']['objects']),
                                      review_sha256=review_sha, reliability='agent-reviewed generated evidence, not ground truth'))
    return result


PLAN_INSTRUCTIONS = '''You are the real visual planning agent in an integrated world-model harness.
Inspect current observation, original object-ID evidence, retrieved memory and prior review. These are the only evidence; no tools, future frames or benchmark answers.
Original object-ID boxes belong to the ORIGINAL photo, never assume they locate objects in a later generated view. Camera coordinates and world placements are commanded/hypothesized, not measured.
For every canonical object choose keep, exclude_duplicate or exclude_invalid. Offscreen/occluded objects are not invalid and remain in the world. Keep uncertain geometry. Exclusion needs strong visible evidence; duplicate_of must name a kept object. Never modify background, grid, scaffold, camera, intrinsics or renderer. No new object IDs.
Plan object activity from task and observations. Movable does not mean it must move. Only rigid translations of existing visible surfaces are supported; articulation/gestures go in local_activity and prompt, not claims of physics.
Translation uses direction in current_camera, initial_camera, or target_object coordinates and positive distance_in_widths <=3. State assumptions as model_assumption. Nontranslations: direction=none, distance_in_widths=0, target_id="". No forced motion just to demonstrate functionality. Excluded objects must be stationary.
Write a concise English segment_prompt with <Picture 1> (current photo) and <Video 1> (coarse reference); preserve scene identity, specify camera separately from object activity. Grid and gray surfaces are guidance, not photo texture. Caption is initial context, not a demand to keep everything in view.
Return only the requested JSON. Report uncertainty. ready_for_render means executable coarse guidance, not accurate reconstruction or a successful physical outcome.
'''

REFERENCE_SELECTION_INSTRUCTIONS = '''
Reference selection policy: classify every object by its role in THIS TASK, not by its category alone.
layout: essential scene layout/occlusion; landmark: fixed identity/return anchor; task_actor: object directly involved in the requested action/spatial interaction; background_dynamic: incidental movable actor whose exact spatial path is not required; uncertain: insufficient role evidence.
Objects with observed_mobility=stationary_now (furniture, visibly parked vehicles) remain layout/landmark with included geometry unless the task or new evidence indicates movement. Do not omit them merely because their category is movable.
Background people, travelling traffic and other incidental dynamics DEFAULT to background_dynamic and reference_geometry=omit_secondary_dynamic. Keep selection=keep: geometry omission is NOT deleting the object or removing it from the output. Do not misuse exclude_invalid. Do not classify as task_actor merely because the caption says it is walking/driving: an explicit task interaction or required spatial constraint is needed. A vehicle the task circles or returns to can instead be a landmark/task_actor.
For background_dynamic, preserve current appearance and plausible ongoing activity via local_activity, with behavior=local_activity (or stationary when visibly parked), direction=none, distance_in_widths=0 and no rigid track. This zero displacement is a GEOMETRY API convention only, never an instruction to freeze actors. Video-model activity is unconstrained by a geometric root trajectory. No human rigging.
Retain coarse geometry for layout, landmark, task_actor and uncertain roles; reference_geometry=include. Keep protected grid/background/camera unchanged. Decide identity_memory and state_tracking separately, with a task-based reference_reason. These flags guide evidence use, never authorize deleting observations or claiming a state change has happened. Offscreen static landmarks remain in the world but do not belong in this segment's prompt unless they will enter view.
'''

PREFLIGHT_INSTRUCTIONS = '''Inspect the current photograph, exact NEXT reference previews, original identity evidence and frozen object plan. Return JSON only; no tools.
Check camera/action consistency, gross misalignment, duplicates and obvious preparation mistakes. Preserve the existing black grid/scaffold design: it is intentional geometric guidance, not a defect to remove. Sparse geometry and unseen space are expected. Do not redesign the background or request a photoreal reference.
Write the FINAL English prompt for only this segment using <Picture 1> and <Video 1>. Follow the exact frozen camera action and object plan; local articulation stays text-only. Historical evidence is identity guidance, not permission to reset/cut/teleport. Mention current visibility honestly. Original caption is provided as initial context.
If meaningful input conflict prevents execution, set ready_for_generation=false. Otherwise record limitations and proceed. Do not claim future success. Do not invent a hidden image supplied to the video model: read backend_memory_mode in request.
'''

REVIEW_INSTRUCTIONS = '''Inspect actual generated frames, the input reference, current starting photo and original/retrieved identity evidence. Return JSON only, no tools.
Describe camera motion, continuity and each canonical object's visible identity/activity. Do not infer measured 3D pose or successful physics from prompts/reference. Offscreen is not deleted. Planned movement may be unobservable in small/distant objects; report uncertain. Distinguish appearance drift from intended task changes. Unexpected changes must not replace trusted facts.
memory_eligible only if camera and continuity are consistent and no visible identity drift is found. This admits reviewed generated view evidence, never ground truth. Uncertain/corrupt outputs remain archived and may continue as actual current observations with explicit risks; do not resample until success. Give next_segment_advice without changing the requested action or the protected reference foundations.
'''
