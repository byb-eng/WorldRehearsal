"""Opt-in continuation policy: observations, intentions and localization stay separate.

This compiles conditions and gates stale camera plans. It does not estimate a
camera, infer an action's completion, or simulate a dynamic reference.
"""
from copy import deepcopy
import json

POLICY = 'observed_continuation_v2'
LEGACY_ACTIVITY_PRIORITY = 'The coarse geometry does not override the object activity requested below.'
CAMERA_ACTIVITY_PRIORITY = (
    'Follow the camera trajectory in <Video 1> independently of the object activity described below. '
    'As the camera turns away, let the original subject leave the image; do not track it or keep it centered. '
    'The activity can continue outside the field of view. '
    'Do not replace camera motion with motion of the subject.')


def camera_priority_ablation(prompt):
    """One localized prompt edit; retain caption, state and camera instruction verbatim."""
    if prompt.count(LEGACY_ACTIVITY_PRIORITY) != 1:
        raise ValueError('Expected exactly one frozen activity-priority sentence')
    return prompt.replace(LEGACY_ACTIVITY_PRIORITY, CAMERA_ACTIVITY_PRIORITY)


def enabled(config):
    return config.get('condition_policy') == POLICY


def check_camera_start(state, current):
    if not enabled(state.get('config', {})) or current['id'] == 'initial':
        return
    observation = state.get('observed_camera')
    if observation and observation.get('usable_for_planning') is True:
        if observation.get('image_sha256') != current['sha256']:
            raise ValueError('Observed camera belongs to a different image')
        return
    tracking = state.get('camera_tracking', {})
    if tracking.get('status') != 'nominal_hold_only' or tracking.get('image_sha256') != current['sha256']:
        raise ValueError('Camera localization required before rendering the next reference: '
                         'the commanded endpoint is not an observed camera pose')


def after_review(state, plan, candidate, review):
    """Called inside the existing atomic review commit, only for opted-in runs."""
    from .free_camera import pose_distance
    import numpy as np
    tail_sha = candidate['files_sha256']['generated_last.png']
    cameras = np.asarray(plan['camera_c2w'])
    moved = any(pose_distance(cameras[0], p)['rotation_deg'] > 1e-5 or
                pose_distance(cameras[0], p)['translation_relative_units'] > 1e-8 for p in cameras[1:])
    observed = review.get('observed_camera')
    localized = bool(observed and observed.get('usable_for_planning') is True)
    # Even a qualitatively successful pan does not supply metric SE(3).
    hold = not moved and review['quality']['control'] == 'pass' and review['quality']['continuity'] == 'pass'
    state['camera_tracking'] = dict(
        status='observed' if localized else 'nominal_hold_only' if hold else 'needs_relocalization',
        image_sha256=tail_sha, commanded_motion=moved,
        control=review['quality']['control'], nominal_hold_is_metric_measurement=False)
    progress = review.get('activity_progress')
    if progress is None:
        # Do not keep an old completed/in-progress claim after new unreviewed activity.
        progress = dict(stage='unknown', reason='No activity-stage observation supplied for this endpoint')
    else:
        if progress.get('stage') not in ['not_started', 'in_progress', 'completed', 'unknown'] or not progress.get('reason'):
            raise ValueError('Activity progress requires an observed stage and evidence reason')
        if progress.get('image_sha256') != tail_sha or progress.get('frame') != plan['frames']-1:
            raise ValueError('Activity progress must identify the actual reviewed endpoint')
    state['activity_progress'] = dict(stage=progress['stage'], reason=progress['reason'],
        image_sha256=tail_sha, frame=plan['frames']-1, reviewer=review['reviewer'])


def context(state, current):
    progress = deepcopy(state.get('activity_progress'))
    if progress and progress.get('image_sha256') != current['sha256']:
        raise ValueError('Activity progress belongs to a different observation')
    return dict(activity_progress=progress, camera_tracking=deepcopy(state.get('camera_tracking')))


def compile_prompt(plan, include_state=True):
    """Keep the official caption intact, but scope it to the whole episode."""
    accepted, unresolved = [], []
    if include_state:
        for entity, props in plan.get('temporal', {}).get('facts', {}).items():
            for prop, fact in props.items():
                if prop == 'visibility':
                    continue
                row = dict(entity=entity, property=prop)
                if fact['status'] == 'accepted':
                    accepted.append(dict(**row, value=fact['value']))
                else:
                    unresolved.append(dict(**row, status=fact['status']))
    progress = plan.get('continuation', {}).get('activity_progress') if include_state else None
    text = (
        'Generate one continuous photographic shot starting exactly from <Picture 1>, the current observation. '
        'Continue from its present configuration without a cut, reset, rewind, or replay of an earlier approach.\n'
        '<Video 1> specifies camera movement and coarse spatial layout. Execute that camera movement throughout '
        'the shot; object movement is not a substitute for camera movement. During a departure, allow the '
        'original subject to leave the image instead of tracking it to keep it centered. '
        'The black grid and gray surfaces are geometric guides, not scene materials. Empty regions mean '
        'unobserved space that needs plausible completion, not an empty real world. '
        'The reference is a static coarse scene under a moving camera; it does not model object dynamics '
        'and does not certify that an object remains intact.\n\n'
        'Original benchmark caption (unchanged; overall episode intent, not an event to restart every segment):\n'
        + plan['config']['caption'] + '\n\n'
        'Current segment instruction:\n' + plan['instruction'] + '\n')
    if include_state:
        text += '\nPreviously observed persistent facts (not a current visibility list):\n' + json.dumps(accepted, ensure_ascii=False) + '\n'
        text += 'Unconfirmed or conflicting properties; do not treat the requested outcome as already observed:\n' + json.dumps(unresolved, ensure_ascii=False) + '\n'
        text += 'Observed action progress at the opening image:\n' + json.dumps(progress or dict(stage='unknown'), ensure_ascii=False) + '\n'
    text += ('\nAdvance the ongoing activity from the opening image. If completion is unconfirmed, do not '
             'assume success or invent a prior completed event. If an event has visibly completed, preserve '
             'its consequences; do not restore the pre-event arrangement to perform it again.\n')
    audit = dict(policy=POLICY, caption_scope='whole_episode', include_state=include_state,
        accepted_facts=accepted, unresolved_properties=unresolved, activity_progress=progress,
        dynamic_reference=False, camera_pose_inferred=False, automatic_activity_recognition=False)
    return text, audit
