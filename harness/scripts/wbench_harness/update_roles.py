"""Carry initial attachment semantics into every fresh last-frame mask selection."""
from copy import deepcopy

def install(plan):
    from scene_harness import mask_first as shared_mask_first,role_consistency
    from . import lastframe_masks as mask_first
    if getattr(mask_first.page_schema,'motion_roles_v2',False):return
    attached=[dict(object_id=r['object_id'],evidence=r['evidence']) for r in plan.get('motion_roles',[]) if r['role']=='camera_attached']
    mask_first.POLICY+='__camera_attachment_v2'
    mask_first.INSTRUCTIONS+='''\nAdditional physical role: camera_attached. Use it for the viewer's visible equipment/body parts and held foreground that travels with the viewpoint. They are NOT world_static landmarks, even when motionless in the current image. Reidentify them visually after camera motion; do not rely on mask IDs remaining the same. Retain their appearance evidence but exclude their masks from static-world construction. A broad background mask containing a substantial attached foreground region is contaminated: reject it and select a cleaner background candidate. Do not reject independent background landmarks merely because foreground occludes them. Initial attachment evidence: '''+repr(attached)
    old_schema=mask_first.page_schema
    def schema(rows,task_scope=None):
        s=deepcopy(old_schema(rows,task_scope));s['properties']['decisions']['items']['properties']['reference_role']['enum'].append('camera_attached');return s
    schema.motion_roles_v2=True;mask_first.page_schema=schema
    old_role=role_consistency.geometry_role
    def geometry_role(decision,scope=None):
        # Existing executor exclusion channel; the actual semantic role remains
        # in agent_reference_role and the signed original VLM response.
        if decision['reference_role']=='camera_attached':return 'background_dynamic'
        return old_role(decision,scope)
    role_consistency.geometry_role=geometry_role

    shared_mask_first.POLICY=mask_first.POLICY
    shared_mask_first.prepare=mask_first.prepare
