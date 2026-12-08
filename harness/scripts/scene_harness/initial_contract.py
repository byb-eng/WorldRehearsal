"""The same SAM mask IDs are used by schema, visual evidence and validation."""
from world_harness.integrated import obj,STRING,STRINGS
from append_only_v2.primary_review import validate


def schema(ids):
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Initial mask IDs must be nonempty and unique')
    # O(N) schema: actual mask IDs are enumerated once, not N times.
    return obj(dict(description=STRING,retained_mask_ids=dict(type='array',
        items=dict(type='string',enum=list(ids)),minItems=1),limitations=STRINGS))


def check(value,ids):
    validate(value,schema(ids));chosen=value['retained_mask_ids']
    if len(chosen)!=len(set(chosen)):raise ValueError('Repeated retained mask IDs')


def retained(value):
    return {key:dict(geometry_mode='observed_surface',motion_state='stationary_now',reason='Retained by the initial scene agent')
        for key in value['retained_mask_ids']}


def review_schema(ids):
    issue=obj(dict(mask_id=dict(type='string',enum=list(ids)),
        kind=dict(type='string',enum=['wrong_mask','gross_misplacement','duplicate_entity','missing_selected_geometry']),
        evidence=STRING))
    return obj(dict(decision=dict(type='string',enum=['approve','reject']),reason=STRING,
        issues=dict(type='array',items=issue),limitations=STRINGS))


def check_review(value,ids):
    validate(value,review_schema(ids))
    if (value['decision']=='reject') != bool(value['issues']):
        raise ValueError('Reject must cite concrete selected mask issues; approve must have no blocking issues')
