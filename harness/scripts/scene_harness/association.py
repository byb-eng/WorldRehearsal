"""Associate observations to the persistent world BEFORE creating any geometry.

Revisits reuse existing regions. Conflicting or partially covered observations
must be reviewed as updates to their existing owners, never silently duplicated.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from world_harness.core import read,write,fingerprint
from world_harness.visible_geometry import SurfaceRaster
from .evidence import joint
from .edit import region_masks


def classify(rows, policy):
    if not rows:return 'insufficient'
    covered=np.mean([r['covered_fraction'] for r in rows])
    agrees=np.mean([r['agreement_fraction'] for r in rows])
    from .expansion import enabled
    # A small component projected onto a large host is not that host's duplicate.
    same_extent=not enabled(policy) or np.mean([r.get('instance_extent_fraction',0.) for r in rows])>=.5
    if same_extent and covered>=policy.get('association_reuse_coverage',.9) and agrees>=policy.get('association_reuse_agreement',.8):
        return 'reuse'
    if any(r['covered_fraction']>=policy.get('association_overlap_review',.2) for r in rows):
        return 'review_existing'
    return 'new_region'


def inspect(world, masks, data, cameras, scale, raster, policy):
    rows=[];owners=set()
    for i,mask in sorted(masks.items()):
        observed=data['depth'][i]*scale
        valid=mask&np.isfinite(observed)&(observed>0)
        if valid.sum()<100:continue
        before,owner,ids=raster.world(world,data['intrinsic'][i],mask.shape,cameras[i])
        covered=valid&np.isfinite(before)
        agrees=covered&(np.abs(before-observed)<=policy.get('depth_relative_tolerance',.08)*observed)
        hits={ids[j]:int((covered&(owner==j)).sum()) for j in np.unique(owner[covered])}
        owners.update(key for key,count in hits.items() if count>=max(20,.01*valid.sum()))
        rows.append(dict(view=i,pixels=int(valid.sum()),covered_fraction=float(covered.sum()/valid.sum()),
                         agreement_fraction=float(agrees.sum()/valid.sum()),owners=hits,
                         instance_extent_fraction=max((count/max(int((owner==ids.index(key)).sum()),1)
                             for key,count in hits.items()),default=0.)))
    return dict(classification=classify(rows,policy),matched_region_ids=sorted(owners),views=rows)


def resolve(world,plan,out,policy,destination):
    """Only remove redundant additions; never manufacture a replacement decision."""
    data=joint(out);alignment=read(Path(out)/'alignment.json');cameras=np.asarray(alignment['cameras'])
    from .expansion import enabled
    expansion=enabled(policy) and policy.get('publication_standard')=='coarse_reference'
    if expansion:
        from .placement import cameras as construction_cameras
        cameras=construction_cameras(out,policy)
    raster=SurfaceRaster(Path(destination)/'cache');effective=deepcopy(plan);effective['operations']=[];rows=[]
    for op in plan['operations']:
        masks=region_masks(op,out,data)
        result=inspect(world,masks,data,cameras,alignment['scale'],raster,policy)
        result.update(region_id=op['region_id'],requested_action=op['action'])
        if op['action']=='add' and result['classification']=='reuse':
            result['decision']='reuse_existing_without_geometry_change'
        elif op['action']=='add' and result['classification']=='review_existing' and expansion:
            # Segmented components can overlap their background/host. Publication
            # still checks visibility, source projection and the actual instance.
            result['decision']='execute_coarse_component_with_host_overlap'
            effective['operations'].append(op)
        elif op['action']=='add' and result['classification']!='new_region':
            result['decision']='reject_add_requires_existing_region_review'
        elif op['action']=='replace' and set(op['replace_ids'])-set(world['objects']):
            result['decision']='reject_unknown_replacement'
        else:
            result['decision']='execute_requested_edit';effective['operations'].append(op)
        rows.append(result)
    rejected=any(r['decision'].startswith('reject') for r in rows)
    report=dict(accepted=not rejected,parent_world_sha256=fingerprint(world),plan_sha256=fingerprint(plan),
                operations=rows,effective_plan_sha256=fingerprint(effective))
    if not effective['operations'] and not rejected:
        effective['keep_reason']='Observed regions already exist in the persistent world; reuse their geometry and identities.'
        report['effective_plan_sha256']=fingerprint(effective)
    write(Path(destination)/'association.json',report);write(Path(destination)/'effective_plan.json',effective)
    return effective,report


def require_resolved(world,plan,out,policy,destination):
    effective,report=resolve(world,plan,out,policy,destination)
    if not report['accepted']:raise ValueError('Incoming region overlaps the persistent world: review existing IDs before adding')
    if effective['operations']!=plan['operations']:
        raise ValueError('Revisited region must reuse existing geometry: resolve the plan before building')
    return report
