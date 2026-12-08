"""Audit an existing image-memory hook used with the commanded reference tail.

This is an experimental endpoint condition, not a generated-state observation,
physical target, or an all-frame motion constraint.
"""
import base64
import hashlib
import json
import math

FLAG = 'h3_image_memory'


def compare_request(request, baseline, png):
    for key in ('initial_sha256', 'reference_sha256'):
        if request[key] != baseline[key]:
            raise ValueError('Baseline pixels changed')
    fields, old = dict(request['fields']), dict(baseline['fields'])
    extra = json.loads(fields.pop('extra_params'))
    previous = json.loads(old.pop('extra_params'))
    config = extra.pop(FLAG)
    if fields != old or extra != previous or not previous.get('wbench_first_frame_guide'):
        raise ValueError('Unrelated request condition changed')
    if any(previous.get(k) for k in (FLAG, 'h3_robot_region_alignment', 'h3_fusion_probe', 'h3_semantic_probe')):
        raise ValueError('Baseline already contains another intervention')
    if set(config) != {'png_base64', 'sha256', 'tag', 'position'} or config['position'] != 'return_end':
        raise ValueError('Expected one explicit end-position condition')
    if not isinstance(config['tag'], str) or not 0 < len(config['tag']) <= 120:
        raise ValueError('Invalid condition tag')
    if (base64.b64decode(config['png_base64'], validate=True) != png
            or hashlib.sha256(png).hexdigest() != config['sha256']):
        raise ValueError('Endpoint image bytes changed')
    if len(request['fields']['extra_params'].encode()) > 1_048_576:
        raise ValueError('Condition exceeds form field limit')
    return config


def audit_events(events, config):
    matching = [e for e in events if e.get('tag') == config['tag']]
    encoded = [e for e in matching if e.get('event') == 'memory_encoded']
    layouts = [e for e in matching if e.get('event') == 'memory_layout']
    def end_matches(event):
        times = [event.get(k) for k in ('memory_time', 'last_target_time', 'first_target_time')]
        return (all(isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) for x in times)
                and times[0] == times[1] and times[1] > times[2])
    return dict(
        encoded_source_matched=bool(encoded) and all(e.get('sha256') == config['sha256'] for e in encoded),
        native56_canvas=bool(encoded) and all(e.get('num_frames') == 56 and e.get('canvas') == [1024, 768]
                                            and e.get('rows') == 768 for e in encoded),
        endpoint_position=bool(layouts) and all(e.get('position_policy') == 'return_end' and end_matches(e) for e in layouts),
        single_image_rows=bool(layouts) and all(e.get('added_rows') == 768 and
            e.get('used_len_after', 0) - e.get('used_len_before', 0) == 768 for e in layouts),
        existing_positions_preserved=bool(layouts) and all(e.get('old_positions_preserved') is True for e in layouts),
    )
