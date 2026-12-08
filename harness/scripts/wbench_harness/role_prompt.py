"""One evidence-bound motion contract, independent of backend text formatting."""

def instructions(plan):
    attached=[r['object_id'] for r in plan.get('motion_roles',[]) if r['role']=='camera_attached']
    return ('Motion ownership is part of the reference contract. '
        'Keep scene landmarks fixed in world coordinates, allowing camera-induced parallax. '
        'Camera-attached foreground IDs '+repr(attached)+' travel with the viewer and retain their '
        'approximate screen position and scale; small natural hand-held sway is allowed, not independent '
        'drift into the environment. Do not apply this constraint to background landmarks. '
        'Use RGB and reliable memory for appearance; the reference provides movement and layout only. '
        'Newly revealed areas may appear. A blank reference region means unknown support, not an empty world. '
        'Preserve the requested camera action even where reference coverage is absent. '
        'Do not use a blanket keep-all-objects-in-frame instruction. '
        'Keep the actual model-specific short prose or native section format.')

def install(plan):
    from scene_harness import conditioning
    original=conditioning.agent
    def author(folder,context,images,schema,prompt,validator,**kwargs):
        return original(folder,dict(context,motion_roles=plan.get('motion_roles',[])),images,
            schema,prompt+'\n'+instructions(plan),validator,**kwargs)
    conditioning.agent=author
