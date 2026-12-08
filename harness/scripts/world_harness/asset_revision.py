"""Audited geometry-version changes at a committed episode boundary.

Keep generated frames and original memory records; add retrieval aliases only
for matching old layouts. Re-identification still requires the visual agent.
"""
from copy import deepcopy
from .core import fingerprint, read, sha
from .integrated import protected

POLICY='observed_static_structure_rollout_v1'


def migrate_state(state, old_base, new_base):
    if old_base['original_image_sha256'] != new_base['original_image_sha256']:
        raise ValueError('Geometry revision changed original observation')
    if old_base['intrinsics'] != new_base['intrinsics']:
        raise ValueError('Geometry revision changed camera intrinsics')
    by_mask={o['selection']['sha256']:key for key,o in new_base['objects'].items()}
    mapping={key:by_mask[o['selection']['sha256']] for key,o in old_base['objects'].items()
             if o['selection']['sha256'] in by_mask}
    value=deepcopy(state);world=deepcopy(new_base)
    for old,new in mapping.items():
        for field in ('transform','state_version'):
            world['objects'][new][field]=deepcopy(state['world_hypothesis']['objects'][old][field])
    value.update(base_signature=protected(new_base),trusted_initial_world=deepcopy(new_base),world_hypothesis=world)
    value['hypotheses']={mapping[k]:deepcopy(v) for k,v in state['hypotheses'].items() if k in mapping}
    if value.get('last_review'):
        value['last_review']['objects']=[dict(item,object_id=mapping[item['object_id']])
            for item in state['last_review']['objects'] if item['object_id'] in mapping]
    old_signature=fingerprint(state['world_hypothesis']['objects'])
    for memory in value['memories']:
        target=None
        if memory.get('origin')=='external_observation':target=fingerprint(new_base['objects'])
        elif memory.get('retrieval_signature',memory.get('world_signature'))==old_signature:target=fingerprint(world['objects'])
        if target:
            # Keep the original signature, image, review and reliability intact.
            memory['retrieval_signature']=target
            memory['retrieval_alias_basis']='same source image/depth/frame; geometry revision; visual correspondence still required'
    value['asset_revision']=dict(policy=POLICY,at_revision=state['revision'],object_id_mapping=mapping,
        unmatched_prior_object_ids=sorted(set(old_base['objects'])-set(mapping)),
        evidence_scope='Old images/history remain evidence; new geometry adds no observed motion or identity facts')
    receipt=dict(policy=POLICY,revision=state['revision'],before_state_fingerprint=fingerprint(state),
        after_state_fingerprint=fingerprint(value),object_id_mapping=mapping,
        frames_reused=state['revision'],quality_resamples=0,
        old_base_fingerprint=fingerprint(old_base),new_base_fingerprint=fingerprint(new_base))
    return value,receipt


def verify_state_transition(before,after,config):
    if fingerprint(before)==fingerprint(after):return
    entries=list(config.get('asset_migration_receipts',[]))
    if config.get('asset_migration_receipt'):
        entries.append(dict(path=config['asset_migration_receipt'],sha256=config['asset_migration_receipt_sha256']))
    if not entries:raise ValueError('Committed state chain changed')
    receipts=[]
    for entry in entries:
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Geometry migration receipt changed')
        receipt=read(entry['path'])
        if receipt['policy']==POLICY and before['revision']==after['revision']==receipt['revision']:
            receipts.append(receipt)
    reachable={fingerprint(before)}
    for _ in receipts:
        reachable.update(r['after_state_fingerprint'] for r in receipts if r['before_state_fingerprint'] in reachable)
        if fingerprint(after) in reachable:return
    raise ValueError('Committed state chain differs from approved geometry migration')
