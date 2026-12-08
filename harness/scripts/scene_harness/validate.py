"""Cheap deterministic candidate checks, separated from agent planning."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from world_harness.core import read, write, fingerprint
from world_harness.visible_geometry import SurfaceRaster
from .evidence import joint
from .edit import masks_for, split_views, region_masks
from .store import verify_world


def relative_change(before, after, selected, tolerance):
    denominator=int(selected.sum())
    if not denominator:return 0.
    a=after[selected];b=before[selected]
    delta=np.abs(a-b)/np.maximum(b,1e-8)
    return float(np.mean(~np.isfinite(a)|(delta>tolerance)))


def publication_decision(checks, policy):
    mode=policy.get('publication_standard','strict_reconstruction')
    if mode not in ('strict_reconstruction','coarse_reference'):
        raise ValueError('Unknown publication standard')
    required=(list(checks) if mode=='strict_reconstruction' else
        ['alignment_accepted','protected_assets_identical','coordinate_frame_unchanged',
         'intrinsics_unchanged','heldout_improvement'])
    if mode=='coarse_reference' and policy.get('allow_single_view'):
        required=[name if name!='heldout_improvement' else 'coarse_observation_support' for name in required]
    if policy.get('_placement'):required+=['fixed_reference_projection']
    warnings=[name for name,passed in checks.items() if not passed and name not in required]
    return all(checks[name] for name in required),required,warnings


def unsupported_projection_regions(check,plan,policy):
    """Only isolate per-entity projection failures; never bypass global invariants."""
    from .expansion import enabled
    if not enabled(policy) or check.get('accepted'):return set()
    failed={key for key in check.get('required_checks',[]) if not check.get('checks',{}).get(key)}
    if failed!={'fixed_reference_projection'}:return set()
    rows=check.get('fixed_reference_projection',[]);ids={op['region_id'] for op in plan['operations']}
    if {r['region_id'] for r in rows}!=ids:return set()
    bad={r['region_id'] for r in rows if not r['accepted']}
    return bad if bad and bad!=ids else set()


def run(parent, before, after, plan, out, previous_windows, policy, destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    verify_world(before);verify_world(after)
    raster=SurfaceRaster(destination/'raster_cache');data=joint(out);a=read(Path(out)/'alignment.json')
    from .placement import cameras,masks_for_fit,primary_view
    cams=cameras(out,policy);shape=data['depth'].shape[1:]
    replaced={key for op in plan['operations'] for key in op['replace_ids']}
    protected=set(before['objects'])-replaced
    checks=dict(alignment_accepted=a['accepted'],protected_assets_identical=all(
        before['objects'][key]==after['objects'].get(key) for key in protected),
        coordinate_frame_unchanged=before['coordinate_frame']==after['coordinate_frame'],
        intrinsics_unchanged=before['intrinsics']==after['intrinsics'])
    rows=[];pictures=[];operation_gains={i:[] for i in range(len(plan['operations']))}
    surface_completeness=[];observation_gains={i:[] for i in range(len(plan['operations']))}
    op_masks=[masks_for_fit(region_masks(op,out,data),policy) for op in plan['operations']]
    op_holdouts=[split_views(m,policy)[1] for m in op_masks]
    primary=[primary_view(m,policy) for m in op_masks];projection_rows=[]
    images=read(Path(out)/'views.json')['images']
    for i in range(len(cams)):
        if i not in a.get('trusted_views',range(len(cams))):continue
        if policy.get('_placement') and 1<=i<=len(policy['frames']) and i not in policy['_placement']['eligible_views']:continue
        k=data['intrinsic'][i];d0,owner,ids=raster.world(before,k,shape,cams[i]);d1,new_owner,new_ids=raster.world(after,k,shape,cams[i])
        observed=data['depth'][i]*a['scale'];confidence=data['confidence'][i]
        reliable=np.isfinite(observed)&(observed>0)&(confidence>=np.percentile(confidence,25))
        old_agrees=np.isfinite(d0)&(np.abs(d0-observed)/np.maximum(observed,1e-8)<=policy['depth_relative_tolerance'])
        new_agrees=np.isfinite(d1)&(np.abs(d1-observed)/np.maximum(observed,1e-8)<=policy['depth_relative_tolerance'])
        protected_pixels=np.isin(owner,[j for j,key in enumerate(ids) if key in protected])&old_agrees&reliable
        regression=relative_change(d0,d1,protected_pixels,policy['history_relative_change_max'])
        row=dict(view=i,protected_pixels=int(protected_pixels.sum()),protected_regression=regression,
                 role='fit_holdout' if i in policy['validation_views'] else 'diagnostic',operations=[])
        for j,masks in enumerate(op_masks):
            if i not in masks:continue
            if policy.get('_placement') and i==primary[j]:
                from .seam_audit import mask_metrics
                key=plan['operations'][j]['region_id']
                metrics=mask_metrics(new_owner==new_ids.index(key),masks[i],data['source_to_processed'])
                projection_rows.append(dict(operation=j,region_id=key,view=i,**metrics,
                    accepted=metrics['iou']>=policy.get('placement_iou_min',.8)
                    and metrics.get('centroid_distance_pixels',float('inf'))<=policy.get('placement_centroid_max_pixels',8.)))
            if plan['operations'][j]['representation']=='depth_surface':
                # Low-confidence geometry does not excuse visible holes in a
                # reviewed surface mask. Explicit openings were removed above.
                support=masks[i]&np.isfinite(observed)&(observed>0)
                missing=float((support&~np.isfinite(d1)).sum()/max(int(support.sum()),1))
                surface_completeness.append(dict(operation=j,view=i,pixels=int(support.sum()),
                    missing_surface_fraction=missing,accepted=int(support.sum())>=100 and
                    missing<=policy.get('surface_missing_max',.05)))
            selected=masks[i]&(np.isfinite(observed)&(observed>0) if policy.get('allow_single_view') and policy.get('publication_standard')=='coarse_reference' else reliable)
            minimum=policy.get('coarse_support_min_pixels',16) if policy.get('allow_single_view') and policy.get('publication_standard')=='coarse_reference' else 100
            if selected.sum()<minimum:
                row['operations'].append(dict(operation=j,supported_pixels=int(selected.sum()),valid=False));continue
            before_score=float(old_agrees[selected].mean());after_score=float(new_agrees[selected].mean())
            # Only reliable depth farther than the proposed surface is a free-space conflict.
            free_conflict=selected&np.isfinite(d1)&(d1<observed*(1-policy['depth_relative_tolerance']))
            result=dict(operation=j,supported_pixels=int(selected.sum()),valid=True,
                        before_support=before_score,after_support=after_score,gain=after_score-before_score,
                        nearer_than_observed_fraction=float(free_conflict.sum()/selected.sum()))
            row['operations'].append(result)
            observation_gains[j].append(result)
            if i in op_holdouts[j]:operation_gains[j].append(result)
        rows.append(row)
        def shade(depth):
            image=np.full(shape,245,np.uint8);valid=np.isfinite(depth)
            image[valid]=np.uint8(np.clip(205-55*depth[valid]/a['scene_depth'],55,220))
            return Image.fromarray(image).convert('RGB')
        strip=Image.new('RGB',(shape[1]*3,shape[0]+24),'white');draw=ImageDraw.Draw(strip)
        for col,(label,image) in enumerate([('observation',Image.open(images[i]['path']).convert('RGB').resize(shape[::-1])),('before',shade(d0)),('candidate',shade(d1))]):
            strip.paste(image,(col*shape[1],24));draw.text((col*shape[1]+4,4),f'view {i}: {label}',fill='black')
        pictures.append(strip)
    checks['protected_visibility']=all(r['protected_regression']<=policy['protected_pixel_regression_max'] for r in rows)
    checks['surface_completeness']=all(row['accepted'] for row in surface_completeness)
    checks['heldout_improvement']=all(values and all(v['gain']>=policy['min_coverage_gain'] for v in values)
        for values in operation_gains.values())
    checks['heldout_free_space']=all(values and all(v['nearer_than_observed_fraction']<=.1 for v in values)
        for values in operation_gains.values())
    if policy.get('allow_single_view'):
        checks['coarse_observation_support']=all(any(v['after_support']>=policy.get('coarse_source_support_min',.5) for v in values) for values in observation_gains.values())
    if policy.get('_placement'):
        checks['fixed_reference_projection']=len(projection_rows)==len(plan['operations']) and all(r['accepted'] for r in projection_rows)
    histories=[]
    # Initial and prior segment endpoint views: fixed budget per historical segment.
    checkpoints=[dict(label='initial',camera=np.eye(4),intrinsic=np.asarray(before['intrinsics']),shape=(768,1344))]
    for previous in previous_windows:
        old=joint(previous);align=read(Path(previous)/'alignment.json')
        if not align.get('accepted'):continue
        for i in (1,5):
            if i not in align.get('trusted_views',range(len(old['depth']))):continue
            checkpoints.append(dict(label=f'{Path(previous).name}_v{i}',camera=np.asarray(align['cameras'][i]),
                                    intrinsic=old['intrinsic'][i],shape=old['depth'].shape[1:]))
    for point in checkpoints:
        d0,_,_=raster.world(before,point['intrinsic'],point['shape'],point['camera'])
        d1,_,_=raster.world(after,point['intrinsic'],point['shape'],point['camera'])
        regression=relative_change(d0,d1,np.isfinite(d0),policy['history_relative_change_max'])
        histories.append(dict(view=point['label'],old_visible_pixels=int(np.isfinite(d0).sum()),regression=regression))
    checks['historical_visibility']=all(r['regression']<=policy['protected_pixel_regression_max'] for r in histories)
    sheet=Image.new('RGB',(pictures[0].width,sum(p.height for p in pictures)),'white')
    for i,picture in enumerate(pictures):sheet.paste(picture,(0,i*picture.height))
    sheet.save(destination/'comparison.jpg',quality=92)
    # Coarse reference geometry need not meet reconstruction-quality coverage.
    # Keep the same measurements; only their publication authority changes.
    accepted,required,warnings=publication_decision(checks,policy)
    mode=policy.get('publication_standard','strict_reconstruction')
    result=dict(accepted=accepted,checks=checks,
                publication_standard=mode,required_checks=required,quality_warnings=warnings,parent_revision=parent,
                candidate_sha256=fingerprint(after),plan_sha256=fingerprint(plan),views=rows,history=histories,
                surface_completeness=surface_completeness,
                excluded_observation_views=a.get('excluded_current_views',[]),
                operation_holdout_views=op_holdouts,
                single_view_operations=[i for i,masks in enumerate(op_masks) if len(masks)==1],
                source_only_operations=[i for i,views in enumerate(op_holdouts) if not views],
                validation_scope='Coarse proxies fit all selected support views and have source-view checks only. Strict multiview fit-held-out views participated in VGGT. Neither is independent ground-truth validation.',
                physical_truth_verified=False,general_method_validated=False)
    if policy.get('_placement'):
        result.update(placement=policy['_placement'],fixed_reference_projection=projection_rows,
            validation_scope='Fixed-reference construction and source-mask projection checks, including visibility in the full candidate world. Historical views remain measured poses. Not independent ground truth.')
    write(destination/'validation.json',result)
    return result
