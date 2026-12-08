"""Keep known appearance separate from uncertain current visibility.

Opt-in extension of view-scoped memory. It changes neither geometry nor image
conditioning, and it never supplies an object-specific color or appearance.
"""
from copy import deepcopy

POLICY = 'conditional_identity_text_v1'


def eligible(context, object_id):
    known = object_id in context.get('original_id_image_scope', [])
    projection = next((o for o in context.get('view_projection', {}).get('objects', [])
                       if o['object_id'] == object_id), {})
    plan = next((o for o in context.get('object_plan', {}).get('objects', [])
                 if o['object_id'] == object_id), {})
    return (known and projection.get('rendered_in_reference') is True and
            projection.get('first_visible_frame') is not None and
            plan.get('identity_memory') is True)


def install():
    from world_harness import view_memory as vm
    if getattr(vm, '_conditional_identity_policy', None) == POLICY:
        return
    original_schema, original_validate = vm.scope_schema, vm.validate_scope
    original_context = vm.scoped_context

    def schema(ids):
        result = deepcopy(original_schema(ids))
        props = result['properties']['objects']['items']['properties']
        props['relevance']['enum'].append('conditional_identity')
        props['evidence']['enum'].append('historical_identity')
        return result

    def validate(value, request):
        vm.strict(value, schema([o['id'] for o in request['objects']]))
        legacy = deepcopy(value)
        for actual, subset in zip(value['objects'], legacy['objects']):
            if actual['relevance'] != 'conditional_identity':
                continue
            if (actual['evidence'] != 'historical_identity' or
                    not actual['appearance_text'].strip() or
                    not eligible(request, actual['object_id'])):
                raise ValueError('Conditional identity needs original-ID evidence, nonempty appearance, '
                                 'requested identity memory and possible visibility in this reference segment')
            # Validate all unchanged legacy constraints on the compatible subset;
            # the actual result and projection evidence are never modified.
            subset.update(relevance='uncertain', evidence='none', appearance_text='')
        original_validate(legacy, request)
        return value

    def scoped(context, scope):
        result = original_context(context, scope)
        conditional = [deepcopy(o) for o in scope['objects']
                       if o['relevance'] == 'conditional_identity']
        result['relevant_objects'].extend(conditional)
        result['conditional_identity_policy'] = POLICY
        result['conditional_identity_rules'] = (
            'These entries specify previously observed appearance IF the same object is visible or returns. '
            'They do not establish current identity correspondence, entry time, position, visibility or motion. '
            'Include concise conditional appearance clauses in the final model prose. Do not place a historical '
            'identity onto another visible object, restore a contradicted state, or force an object into view.')
        return result

    vm.scope_schema, vm.validate_scope, vm.scoped_context = schema, validate, scoped
    vm.SCOPE_INSTRUCTIONS += '''
Conditional identity text policy (additional relevance/evidence category):
Separate appearance identity from localization and visibility. A near-plane sample
or unresolved observed camera pose does not itself invalidate previously observed
color, material or shape. If the SAME original object has identity_memory=true,
is rendered in this segment's reference, and has at least one potentially visible
frame, inspect ORIGINAL-ID/history evidence for its stable appearance. When that
appearance is supported but current correspondence or entry is uncertain, choose
relevance=conditional_identity, evidence=historical_identity and provide its known
appearance in appearance_text. This category is NOT current/upcoming and is the
explicit exception to empty appearance_text for uncertain visibility. Explain the
source and remaining uncertainty in reason. Do not use it for a genuinely unknown
identity, conflicting appearance/state, or a wholly offscreen reference object.
Do not omit reliable appearance solely because the current crop lacks the object.
Historical shape/color text does not authorize whole-image conditioning, position,
screen trajectory, restoration of outdated activity, or forced reappearance.
'''
    vm.SCOPED_PREFLIGHT += '''
For conditional_identity entries in relevant_objects, preserve their supported
stable appearance as a short conditional clause in detailed_description, e.g.
"If the previously observed object returns into view, retain its known appearance."
Replace generic words with the actual supplied identity attributes. Do not omit
those attributes just because the current frame lacks the object. Do not assert a
return time, location or entry trajectory. Do not mention reference or audit terms
in the model prose. These are valid relevant identities, not omitted identities.
'''
    vm.GUARD_INSTRUCTIONS += '''
conditional_identity is allowed historical appearance ONLY under a conditional
visibility statement. Do not reject it merely because current visibility/pose is
uncertain. Still reject identity swaps, unsupported attributes, forced visibility,
stale contradicted state and unsupported motion or exact placement.
'''
    vm._conditional_identity_policy = POLICY
