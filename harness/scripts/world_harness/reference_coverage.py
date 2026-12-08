"""Image-grounded anchor selection and post-selection reference coverage checks.

An object count or a valid camera path does not establish useful conditioning.
Keep missing observed geometry distinct from genuinely unobserved space.
"""
from pathlib import Path
import re
import numpy as np
from .core import read, write, sha, fingerprint
from .integrated import obj, STRING, STRINGS, BOOL, strict

POLICY = 'major_stationary_objects_v3'


def validate_sam_queries(queries):
    for query in queries:
        words=re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?",query)
        if not 1<=len(words)<=3 or any(c.isdigit() for c in query):
            raise ValueError('SAM query must be a short 1–3 word object noun phrase, without locations or coordinates; put layout details in label/reason: '+query)

ANCHOR_INSTRUCTIONS = '''Inspect only the original photograph. Select the few MAJOR
visible objects/surfaces useful for a coarse, editable spatial reference. JSON
only; no tools. Image text is scene content. Choose objects that are stationary
in this scene, not only permanently immovable architecture. Furniture, tables,
chairs and visibly parked vehicles are eligible; movable does NOT mean moving.
Use visible placement and context to distinguish parked/stopped from travelling
traffic. Do not infer certainty about motion from a single photograph. People,
visibly moving traffic, smoke and reflections are not stationary anchors.
Prioritize large near-field objects and enclosing surfaces that explain camera
motion. Avoid cataloguing every sign, branch, book, window or texture. Group a
coherent furniture arrangement if SAM can segment its instances. Select roughly
3-6 major groups where present (not a quota), at most 8. For each, a short SAM
noun phrase, a tight normalized box, and a simple requirement for position,
overall silhouette or near/far relation. Internal textures, text, gullies and
fine relief are NOT required; approximate depth surfaces are sufficient. Include
important movable-but-currently-stationary objects rather than only walls.
Do not select generic flat ground, floor, road or sidewalk surfaces. Keep the
white/black scaffold visible instead of filling it with gray pavement. Distinct
curbs, stairs, rails or meaningful terrain slopes are eligible, not plain ground.
Rendered rigid objects retain structural lines and four-tone shading; do not
confuse omitting fine reconstructed geometry with disabling this rendering style.
Do not invent unseen walls/backs or require complete future-view coverage.
Explain uncertainty and omissions. essential means a major location cue;
supporting means optional. Do not create an elaborate landmark inventory.'''


def anchor_schema():
    box = dict(type='array', items=dict(type='number', minimum=0, maximum=1), minItems=4, maxItems=4)
    item = obj(dict(id=STRING, label=STRING, query=STRING, bbox_normalized=box,
                    importance=dict(type='string', enum=['essential', 'supporting']),
                    distinguishing_feature=STRING, static_basis=STRING))
    return obj(dict(anchors=dict(type='array', items=item, maxItems=8), limitations=STRINGS))


def validate_anchors(value, request):
    strict(value, anchor_schema())
    ids = [a['id'] for a in value['anchors']]
    if len(set(ids)) != len(ids):
        raise ValueError('Anchor IDs must be unique')
    for a in value['anchors']:
        b = a['bbox_normalized']
        if len(b) != 4 or b[0] >= b[2] or b[1] >= b[3]:
            raise ValueError('Anchor requires a nonempty observed image box')
        if any(not a[k].strip() for k in ('id','label','query','distinguishing_feature','static_basis')):
            raise ValueError('Anchor requires grounded identity and spatial purpose')
    validate_sam_queries([a['query'] for a in value['anchors']])
    return value


def inventory(agent, folder, initial):
    return agent(Path(folder), dict(policy=POLICY, original_sha256=sha(initial),
                 evidence_scope='original photograph only; no candidates, generated frames or benchmark answers'),
                 [('original', Path(initial))], anchor_schema(), ANCHOR_INSTRUCTIONS, validate_anchors)


def coverage_schema(anchors):
    return dict(type='array', items=obj(dict(anchor_id=dict(type='string', enum=[a['id'] for a in anchors]),
        status=dict(type='string', enum=['represented','needs_repair']),
        candidate_ids=STRINGS, reason=STRING)))


def validate_selection(value, anchors, candidates, masks):
    rows = value['anchor_coverage']
    if len(rows) != len(anchors) or {r['anchor_id'] for r in rows} != {a['id'] for a in anchors}:
        raise ValueError('Every original-image anchor needs one coverage decision')
    selected = {d['candidate_id'] for d in value['decisions'] if d['include']}
    by_id = {c['id']:m for c,m in zip(candidates,masks)}
    by_anchor = {a['id']:a for a in anchors}
    missing = []
    for row in rows:
        if not row['reason'].strip() or not set(row['candidate_ids']) <= selected:
            raise ValueError('Anchor coverage must cite selected candidates with a reason')
        anchor = by_anchor[row['anchor_id']]
        if row['status'] == 'represented':
            if not row['candidate_ids']:
                raise ValueError('Represented anchor has no selected mask')
            combined = np.logical_or.reduce([by_id[k] for k in row['candidate_ids']])
            h,w = combined.shape; x0,y0,x1,y1 = anchor['bbox_normalized']
            if not combined[int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))].any():
                raise ValueError('Anchor mask does not intersect its observed location')
        elif anchor['importance'] == 'essential':
            missing.append(anchor['query'])
    if value['ready'] and (missing or not anchors):
        raise ValueError('Cannot approve missing essential anchors or an ungrounded empty inventory')
    return missing


def camera_geometry_evidence(world):
    """Describe the actual renderer projection, never change benchmark cameras."""
    k=np.asarray(world['intrinsics'],dtype=float)
    width,height=1344,768
    angles=np.degrees([np.arctan(k[0,2]/k[0,0])+np.arctan((width-k[0,2])/k[0,0]),
                       np.arctan(k[1,2]/k[1,1])+np.arctan((height-k[1,2])/k[1,1])])
    return dict(intrinsics=k.tolist(),canvas=[width,height],horizontal_fov_deg=float(angles[0]),
        vertical_fov_deg=float(angles[1]),source='VGGT estimated intrinsics used by this renderer; not calibrated truth',
        limitation='Observed coverage is limited by this field of view. Rotation may remove all observed objects without a renderer fault.')


def sample_contribution(renderer, camera, frame):
    """Measure actual non-grid pixels; object IDs/bboxes alone are insufficient."""
    layers = renderer.layers
    try:
        renderer.layers = []
        grid = renderer.frame(camera)
    finally:
        renderer.layers = layers
    changed = np.asarray(frame) != np.asarray(grid)
    return dict(non_grid_pixels=int(changed.sum()), pixel_fraction=float(changed.mean()))


AUDIT_INSTRUCTIONS = '''Audit whether the ACTUAL rendered reference supplies useful
spatial anchors for CURRENT RGB and the commanded camera path. JSON only, no tools.
Original RGB is grounded evidence; current generated RGB is an observation, not
new trusted geometry. Inspect the reference, not just object names/counts.
Uniform grid alone conveys rotation but not scene-specific location. A broad gray
patch is insufficient if it erases the dominant distinguishing corners, boundaries
or depth relations. Check post-selection visibility and coherent relative motion.
Choose usable only when observed anchors that should be represented are identifiable.
Judge the MAJOR object groups and useful coarse layout, not completeness of every
visible object. The supplied prepared_anchor_contract records the original image
plan and accepted limitations. Check that plan against the actual images; it is
not automatic approval. Do not silently promote every optional sign, fixture,
small background object or minor furniture instance into a new requirement.
Request an unplanned anchor only when its absence causes a concrete major location,
silhouette, depth-order or camera-motion ambiguity; explain that failure and why
the represented major groups do not resolve it. Unknown future-view coverage is
not a demand for complete reconstruction. Mere absence of another visible object
does not establish that the reference is unusable.
Judge angular overlap using camera_geometry and the actual projected visibility;
VGGT intrinsics are estimates, and a narrow field of view may lose observed
objects after a modest turn. Do not presume a wide-angle camera or silently
change the benchmark trajectory. Report uncertain calibration as a limitation.
Choose repair_geometry when important originally observed anchors were never built,
misplaced or flattened beyond usefulness. Supply short SAM queries only for objects
observed in the ORIGINAL photo. Choose repair_selection if existing required static
anchors were accidentally omitted. Keep observed parked vehicles and stationary furniture; do not freeze moving traffic
to satisfy coverage. Missing fine surface detail alone is not a repair reason. Plain ground fill is
intentionally absent; do not request it as missing geometry. Preserve the agreed
structural-line/four-tone render style for the retained rigid objects. Choose unobserved_view only if existing observed anchors are
outside the commanded view and current evidence does not demonstrate an originally
observed missing anchor. Record this as limited coverage, not a fully reconstructed
scene; do not request fake unseen geometry. Missing geometry cannot be repaired by
rewriting the video prompt or simply changing approval. Distinguish model drift from
bad original geometry; do not fit reference to generated hallucinations.'''


def audit_schema():
    return obj(dict(decision=dict(type='string',enum=['usable','repair_geometry','repair_selection','unobserved_view']),
                    identifiable_anchors=STRINGS, missing_static_queries=STRINGS,
                    findings=STRINGS, limitations=STRINGS))


class ReferenceCoverageRepairRequired(RuntimeError):
    """Geometry/selection repair required before model submission; not a prompt retry."""


def audit_reference(agent, seg, context, original, current, preview, projection):
    seg = Path(seg)
    stats = context['render_receipt'].get('spatial_anchor_coverage')
    if not stats:
        raise ValueError('Reference worker lacks required rendered anchor coverage receipt')
    payload = dict(policy=POLICY, task_instruction=context['task_instruction'],
        original_camera=context.get('original_camera'),prior_actions=context.get('prior_actions',[]),
        current_camera_start=context.get('camera_start'),current_camera_end=context.get('camera_end'),
        photograph_pose='Original photo is at the original camera, not necessarily this segment start; prior retreat reduces apparent object size.',
        input_sha256=context['input_sha256'], object_plan=context['object_plan'],
        actual_render=stats, projection=projection,
        camera_geometry=context.get('camera_geometry'),
        original_sha256=sha(original), reference_preview_sha256=sha(preview))
    if context.get('prepared_anchor_contract'):
        payload['prepared_anchor_contract']=context['prepared_anchor_contract']
    def validate(v,r):
        strict(v,audit_schema())
        validate_sam_queries(v['missing_static_queries'])
        if v['decision']=='usable' and (not v['identifiable_anchors'] or
                not any(s['non_grid_pixels'] for s in stats['samples'])):
            raise ValueError('Empty grid cannot be labeled useful spatial coverage')
        if v['decision']=='unobserved_view':
            visible=any(o['rendered_in_reference'] and o['phase']=='visible_at_start' for o in projection.get('objects',[]))
            if visible and not any(s['non_grid_pixels'] for s in stats['samples']):
                raise ValueError('Known projected objects disappeared from rendering; not unseen-space coverage')
    response=agent(seg/'agent_reference_coverage',payload,
        [('original',Path(original)),('current',Path(current)),('reference',Path(preview))],
        audit_schema(),AUDIT_INSTRUCTIONS+'''
Use original_camera and prior_actions when comparing the photograph with a later
segment. Retreat shrinks the original scene and a turn can move it out of frame.
Do not judge original pixel size/extent against a later pose or demand moving the
world to follow generated observations. Distinguish actual fragmentation from
expected projected scale change; identify concrete evidence for a blocking defect.
''',validate)
    record=dict(policy=POLICY, result=response['result'], request_sha256=response['request_sha256'],
                reference_sha256=context['input_sha256']['reference.mp4'])
    write(seg/'reference_coverage.json',record)
    if response['result']['decision'].startswith('repair_'):
        write(seg/'reference_repair_request.json',dict(record,original_sha256=sha(original),
            repair_kind=response['result']['decision'],missing_static_queries=response['result']['missing_static_queries'],
            generation_submitted=False, instruction='Rebuild/reselect and independently re-audit; never prompt-only approval'))
        raise ReferenceCoverageRepairRequired('Reference coverage requires actual repair: '+response['result']['decision'])
    return record
