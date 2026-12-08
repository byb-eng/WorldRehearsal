"""Frozen interventions for platform memory / planning ablations.

The rules arm replaces planning and prompt authorship only. The same visual
observer reviews outputs and admits memories in both full and rules arms.
"""
from copy import deepcopy
from .core import fingerprint, sha, write
from .integrated import validate_object_plan, strict, preflight_schema

ARMS = ('full', 'none', 'static', 'rules')


def restrict_state(state, base, arm, initial_memory):
    if arm not in ARMS:
        raise ValueError('Unknown ablation arm')
    value = deepcopy(state)
    if arm in ('none', 'static'):
        value['world_hypothesis'] = deepcopy(base)
        value['hypotheses'] = {}
        value['last_review'] = None
        value['memories'] = [deepcopy(initial_memory)] if arm == 'static' else []
    return value


def assert_memory_boundary(state, base, arm):
    if arm in ('none', 'static'):
        if state['world_hypothesis'] != base or state['hypotheses'] or state['last_review'] is not None:
            raise ValueError('Restricted arm leaked persistent state')
        expected = 0 if arm == 'none' else 1
        if len(state['memories']) != expected:
            raise ValueError('Restricted arm leaked generated-image memory')
        if arm == 'static' and state['memories'][0]['origin'] != 'external_observation':
            raise ValueError('Static arm contains generated memory')


def rule_prompt(context):
    text = (
        'Generate a continuous photorealistic first-person video starting from <Picture 1>. '
        'Follow the camera trajectory in <Video 1>. Camera action: '
        + context['task_instruction'] +
        ' The reference is coarse spatial guidance; its black grid, white background and gray '
        'surfaces are not scene materials. Preserve photographic appearance and scene identity. '
        'Keep object activity separate from camera motion; the coarse surfaces do not prescribe '
        'frozen people or animals. Initial scene context, not a requirement that everything stay '
        'visible: ' + context['original_caption']
    )
    # Deterministic insertion, no generated text planning in this arm.
    memory = context['memory']['selected']
    if memory:
        text += ' Selected memory source: ' + memory['origin'] + '. '
    prior = context['previous_review']
    if prior:
        text += ' Previous observed scene (uncertain generated evidence): ' + prior['scene_observation'] + '. '
        text += ' Prior visible findings: ' + '; '.join(prior['findings']) + '. '
    if context['backend_memory_mode'].startswith('extra historical image'):
        text += ' An additional historical image is supplied as return-view identity guidance. '
    return text


def rule_plan(context):
    result = dict(
        scene_understanding='Fixed rule: retain all canonical geometry and current world placements.',
        objects=[dict(
            object_id=o['id'],mobility='uncertain',behavior='local_activity',basis='model_assumption',
            direction='none',direction_frame='current_camera',target_id='',distance_in_widths=0,
            confidence=0.,reason='No visual planning; keep coarse placement without inferring root motion.',
            local_activity='Preserve plausible activity specified by the initial caption; no inferred root translation.',
            selection='keep',duplicate_of='',selection_reason='Fixed rule retains every canonical object.')
            for o in context['objects']],
        interactions=[],uncertainties=['Fixed rules do not infer new object trajectories or select invalid geometry.'],
        segment_prompt=rule_prompt(context),ready_for_render=True)
    validate_object_plan(result,context)
    return result


def rule_record(folder, request, result, stage):
    """Honest rule receipt; never claim a GPT call for this branch."""
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/'request.json',request)
    response=dict(status='ok',backend='fixed_rules_v1',result=result,elapsed_s=0.,
                  request_sha256=sha(folder/'request.json'),rule_stage=stage,
                  policy_sha256=fingerprint('retain_all_zero_translation_caption_action_prompt_v1'))
    write(folder/'response.json',response)
    return response


def rule_preflight(context):
    result=dict(ready_for_generation=True,alignment='uncertain',
        findings=['Only deterministic input/hash/camera/geometry checks; no visual planning or visual preflight.'],
        segment_prompt=rule_prompt(context),reason='Fixed rules retain the common scene prior and commanded action.')
    strict(result,preflight_schema())
    return result
