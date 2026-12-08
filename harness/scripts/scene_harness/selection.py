"""Complete major-region inventories inside the existing agent planning step.

Selection-only policy updates take effect at a future observation boundary.
They cannot modify an in-flight generation or an existing observation window.
"""
from copy import deepcopy
from pathlib import Path
from world_harness.core import read,write,sha,fingerprint

ALL_MAJOR='all_major_regions_v1'
ALLOWED={'selection_policy','max_operations','entity_update_policy'}


def normalize_operation_reasons(plan,previous_plans):
    """Keep the extraction identity stable when only explanatory prose changes."""
    plan=deepcopy(plan);known={};changes=[]
    for previous in previous_plans:
        for op in previous['operations']:
            key=fingerprint({k:v for k,v in op.items() if k!='reason'})
            known.setdefault(key,(op,fingerprint(previous)))
    for op in plan['operations']:
        key=fingerprint({k:v for k,v in op.items() if k!='reason'})
        if key not in known:continue
        old,source=known[key]
        if op['reason']==old['reason']:continue
        changes.append(dict(region_id=op['region_id'],agent_reason=op['reason'],retained_reason=old['reason'],
            previous_plan_sha256=source,operation_sha256=fingerprint(old)))
        op['reason']=old['reason']
    return plan,changes


def register(root,from_round,changes,reason):
    from .store import SceneStore
    root=Path(root).resolve();_,record=SceneStore(root/'scene').current()
    if from_round<=record['round'] or not reason.strip():raise ValueError('Selection update must target a future observation')
    if set(changes)-ALLOWED or changes.get('selection_policy')!=ALL_MAJOR:
        raise ValueError('Only major-region selection settings may change')
    from .expansion import MODE
    if 'entity_update_policy' in changes and changes['entity_update_policy']!=MODE:
        raise ValueError('Unknown entity update policy')
    limit=changes.get('max_operations')
    if limit is not None and (type(limit) is not int or limit<1):raise ValueError('Invalid operation limit')
    if (root/'evidence'/f't{from_round:03d}'/'request.json').exists() or (root/'rounds'/f't{from_round:03d}'/'selection_policy.json').exists():
        raise ValueError('Observation already started; use a later boundary')
    path=root/'selection_policies'/f'from_t{from_round:03d}.json'
    value=dict(from_round=from_round,changes=changes,reason=reason,parent_scene_revision=read(root/'scene/HEAD.json')['revision'],
               generation_inputs_changed=False)
    if path.exists() and read(path)!=value:raise ValueError('Selection policy boundary is immutable')
    write(path,value);return path


def policy_for_round(root,number,base):
    root=Path(root);frozen=root/'rounds'/f't{number:03d}'/'selection_policy.json'
    if frozen.exists():
        record=read(frozen)
        if record['base_policy_sha256']!=fingerprint(base):raise ValueError('Observation base policy changed')
        for item in record['updates']:
            if sha(item['path'])!=item['sha256']:raise ValueError('Selection update changed')
        return record['policy']
    policy=deepcopy(base);updates=[]
    for path in sorted((root/'selection_policies').glob('from_t*.json')):
        item=read(path)
        if item['from_round']>number:continue
        if set(item['changes'])-ALLOWED:raise ValueError('Selection update changes a non-selection setting')
        policy.update(item['changes']);updates.append(dict(path=str(path.resolve()),sha256=sha(path)))
    write(frozen,dict(round=number,base_policy_sha256=fingerprint(base),updates=updates,policy=policy))
    return policy


def normalize_region_ids(plan,world,display_ids):
    """Resolve exact labels from the supplied inspection legend, never guess IDs."""
    result=deepcopy(plan);changes=[];known=set(world['objects'])
    def resolve(key):
        if key in known:return key
        mapped=display_ids.get(key)
        if mapped in known:
            changes.append(dict(display_id=key,region_id=mapped));return mapped
        raise ValueError('Unknown existing-region identity: '+key)
    for row in result.get('major_regions',[]):row['existing_ids']=[resolve(key) for key in row['existing_ids']]
    for op in result['operations']:
        op['replace_ids']=[resolve(key) for key in op['replace_ids']]
    return result,changes


def normalize_inventory(plan):
    """Expand a grouped inventory only when explicit instance edits exactly partition it."""
    result=deepcopy(plan);changes=[];rows=[]
    listed={r['region_id'] for r in result.get('major_regions',[])}
    for row in result.get('major_regions',[]):
        candidates=[op for op in result['operations'] if op['region_id'] not in listed
            and op['action']=='replace' and op['replace_ids']
            and set(op['replace_ids'])<=set(row['existing_ids'])]
        targets=[key for op in candidates for key in op['replace_ids']]
        if (row['decision']=='replace' and candidates and set(targets)==set(row['existing_ids'])
                and len(targets)==len(set(targets))):
            for op in candidates:
                rows.append(dict(row,region_id=op['region_id'],description=op['description'],
                    existing_ids=op['replace_ids']))
            changes.append(dict(group_id=row['region_id'],instance_ids=[op['region_id'] for op in candidates],
                reason='Explicit agent edits partition exactly the inventoried replacement identities'))
        else:rows.append(row)
    if 'major_regions' in result:result['major_regions']=rows
    return result,changes


def check_plan(plan,world,policy):
    if policy.get('selection_policy')!=ALL_MAJOR:return
    inventory=plan.get('major_regions')
    if inventory is None:raise ValueError('Major-region inventory required')
    regions={row['region_id']:row for row in inventory}
    if len(regions)!=len(inventory):raise ValueError('Repeated major-region identity')
    operations={op['region_id']:op for op in plan['operations']}
    if len(operations)!=len(plan['operations']):raise ValueError('Repeated edit identity')
    if set(operations)-set(regions):raise ValueError('Edit missing from major-region inventory')
    for key,row in regions.items():
        if not row['description'].strip() or not row['reason'].strip() or not row['visible_views']:
            raise ValueError('Major region needs visible evidence and a decision reason')
        if set(row['existing_ids'])-set(world['objects']):raise ValueError('Unknown existing-region identity')
        decision=row['decision'];operation=operations.get(key)
        if decision in ('add','replace'):
            if operation is None or operation['action']!=decision:raise ValueError('Major region silently omitted from edits: '+key)
            if set(operation['replace_ids'])!=set(row['existing_ids']):raise ValueError('Inventory and replacement scope differ')
            if {s['view'] for s in operation['support']}-set(row['visible_views']):raise ValueError('Edit support is not visible evidence')
        elif operation is not None:raise ValueError('Reused/deferred region must not create geometry')
        if decision=='reuse' and not row['existing_ids']:raise ValueError('Reuse must identify existing regions')
        from .expansion import enabled
        if enabled(policy):
            state=row.get('proxy_coverage')
            if state not in ('missing','partial','sufficient','unknown'):
                raise ValueError('Explicit old-proxy coverage required: '+key)
            if decision=='reuse' and state=='missing':
                raise ValueError('Existing identity does not cover missing proxy geometry: '+key)
            if decision=='defer' and row['defer_cause']=='unresolved_identity' and state=='missing':
                raise ValueError('Visible missing proxy needs an edit or concrete localization/mask limitation: '+key)
        if (decision=='defer')!=(row['defer_cause']!='none'):raise ValueError('Deferred major region needs an explicit evidence limitation')


def defer_mask_operations(plan,deferred,*,cause='segmentation_failure'):
    """Omit only tool-rejected instances; retain all approved agent edits verbatim."""
    result=deepcopy(plan)
    result['operations']=[op for op in result['operations'] if op['region_id'] not in deferred]
    for row in result.get('major_regions',[]):
        if row['region_id'] in deferred:
            row.update(decision='defer',defer_cause=cause,reason=deferred[row['region_id']]['reason'])
    return result


def coverage(plan,effective,association):
    if 'major_regions' not in plan:return None
    executed={op['region_id']:op for op in effective['operations']}
    matches={r['region_id']:r for r in association.get('operations',[])}
    effective_regions={r['region_id']:r for r in effective.get('major_regions',[])}
    rows=[]
    for original in plan['major_regions']:
        row=deepcopy(original);key=row['region_id'];match=matches.get(key,{})
        if key in executed:row['outcome']=executed[key]['action']
        elif row['decision']=='reuse' or match.get('decision')=='reuse_existing_without_geometry_change':
            row['outcome']='reuse'
            row['existing_ids']=match.get('matched_region_ids') or row['existing_ids']
        else:
            row['outcome']='defer'
            if effective_regions.get(key,{}).get('decision')=='defer':
                row.update(defer_cause=effective_regions[key]['defer_cause'],reason=effective_regions[key]['reason'])
            elif row['decision']!='defer':
                row['defer_cause']='placement_conflict';row['reason']='Selected edit was not published; retain for the next observation. '+row['reason']
        rows.append(row)
    return dict(regions=rows,pending=[r for r in rows if r['outcome']=='defer'],
        counts={name:sum(r['outcome']==name for r in rows) for name in ('add','replace','reuse','defer')},
        inventory_completeness='agent-assessed from all views; not automatically proven')
