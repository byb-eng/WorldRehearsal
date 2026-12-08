"""Separate visible following dimensions without claiming measured camera poses."""
from copy import deepcopy
from world_harness.integrated import review_schema as legacy_schema, validate_review as legacy_validate, strict

POLICY='scene_motion_review_v2'
DIMENSIONS=('direction','progression','extent','ending_view')
INSTRUCTIONS='''
Assess direction, temporal progression, total motion extent and ending view
SEPARATELY against the sampled reference. For each provide a verdict and concrete
visual evidence. Agreeing left/right direction is insufficient for an overall
consistent verdict. An obvious endpoint or motion-extent disagreement is conflict.
Sparse reference, ambiguous correspondences or inadequate sampling means uncertain,
not assumed agreement. These are qualitative image checks, not measured camera poses.
camera_motion must be conflict if ANY dimension conflicts, uncertain if none
conflict but ANY is uncertain, and consistent only if all four are consistent.
Keep opening continuity separate from motion following. Never turn conflict into
consistent because the scene looks plausible. A failure does not authorize video
regeneration; preserve the actual output and report it without admitting trusted
pose-compatible view memory.
'''


def schema(ids):
    spec=deepcopy(legacy_schema(ids))
    item=dict(type='object',properties=dict(
        verdict=dict(type='string',enum=['consistent','conflict','uncertain']),
        evidence=dict(type='string',minLength=1)),required=['verdict','evidence'],additionalProperties=False)
    spec['properties']['camera_following']=dict(type='object',
        properties={name:deepcopy(item) for name in DIMENSIONS},required=list(DIMENSIONS),additionalProperties=False)
    spec['required'].append('camera_following')
    return spec


def validate(result,request):
    strict(result,schema([o['id'] for o in request['objects']]))
    checks=result['camera_following']
    if any(not v['evidence'].strip() for v in checks.values()):
        raise ValueError('Camera following requires evidence for every dimension')
    verdicts=[checks[name]['verdict'] for name in DIMENSIONS]
    overall='conflict' if 'conflict' in verdicts else 'uncertain' if 'uncertain' in verdicts else 'consistent'
    if result['camera_motion']!=overall:
        raise ValueError('Camera motion verdict must include progression, extent and ending view, not direction alone')
    legacy_validate({k:v for k,v in result.items() if k!='camera_following'},request)
    return result
