"""Hash-bound SAM instance association for a scene-region depth surface."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from world_harness.core import read,write,sha,fingerprint


def candidate_supported(score,iou,mask_coverage,coarse=False):
    # Coarse candidates still undergo an instance review. A modest model score
    # need not discard a spatially unambiguous match before that review.
    return iou>=.15 and (score>=.6 or (coarse and score>=.4 and mask_coverage>=.6))


def directory(operation,out):
    identity=dict(support=operation['support'],query=operation['description'])
    if 'segmentation_queries' in operation:identity['query_variants']=operation['segmentation_queries']
    key=fingerprint(identity)[:20]
    legacy=Path(out)/'surface_masks'/key
    if (legacy/'selection.json').exists() and read(legacy/'selection.json')['operation_sha256']==fingerprint(operation):return legacy
    return Path(out)/'surface_masks'/(key+'_'+fingerprint(operation)[:8])


def associate(operation,out,sam_folders,*,allow_partial=False):
    from .edit import masks_for
    from .evidence import joint
    data=joint(out);shape=data['depth'].shape[1:]
    hints=masks_for(operation,len(data['depth']),shape)
    images=read(Path(out)/'views.json')['images'];rows=[];panels=[]
    target=directory(operation,out);target.mkdir(parents=True,exist_ok=True)
    if (target/'selection.json').exists():
        saved=read(target/'selection.json')
        if (saved['operation_sha256']!=fingerprint(operation) or
            saved['views_sha256']!=sha(Path(out)/'views.json') or
            saved['geometry_sha256']!=sha(Path(out)/'joint_geometry.npz')):
            raise ValueError('Frozen SAM selection inputs changed; use a fresh draft')
        for row in saved['masks']:
            if sha(row['path'])!=row['sha256'] or sha(Path(sam_folders[row['view']])/'segmentation_new.json')!=row['sam_report_sha256']:
                raise ValueError('Frozen SAM selection changed; use a fresh draft')
        if sha(target/'selection.jpg')!=saved['selection_preview_sha256']:
            raise ValueError('Frozen SAM selection preview changed')
        return target
    omitted=sorted(set(hints)-set(sam_folders))
    if omitted and not allow_partial:raise ValueError('Missing segmentation support views')
    if not sam_folders:raise ValueError('No segmented support views')
    for i,hint in sorted(hints.items()):
        if i not in sam_folders:continue
        folder=Path(sam_folders[i]);request=read(folder/'request.json')
        if request['initial_sha256']!=images[i]['sha256']:raise ValueError('SAM source view mismatch')
        report=read(folder/'segmentation_new.json');candidates=[]
        for query in report['queries']:
            for c in query['candidates']:
                path=folder/c['path']
                if sha(path)!=c['sha256']:raise ValueError('SAM candidate changed')
                raw=np.asarray(Image.open(path))>0
                mask=cv2.warpPerspective(raw.astype(np.uint8),data['source_to_processed'],shape[::-1],flags=cv2.INTER_NEAREST)>0
                overlap=int((mask&hint).sum());union=int((mask|hint).sum())
                iou=overlap/max(union,1);coverage=overlap/max(int(mask.sum()),1)
                if not candidate_supported(c['score'],iou,coverage,allow_partial):continue
                candidates.append((iou,c,mask))
        if not candidates:raise ValueError(f'No supported SAM candidate for view {i}')
        candidates.sort(key=lambda x:-x[0]);iou,c,mask=candidates[0]
        if iou<.15:raise ValueError('SAM instance association too weak')
        selected=target/f'view_{i:02d}.png';Image.fromarray(mask.astype(np.uint8)*255).save(selected)
        rows.append(dict(view=i,path=str(selected.resolve()),sha256=sha(selected),source_image_sha256=images[i]['sha256'],
                         sam_report=str((folder/'segmentation_new.json').resolve()),sam_report_sha256=sha(folder/'segmentation_new.json'),
                         candidate_sha256=c['sha256'],score=c['score'],hint_iou=iou,
                         hint_mask_coverage=float((mask&hint).sum()/max(int(mask.sum()),1)),
                         runner_up_iou=candidates[1][0] if len(candidates)>1 else None))
        original=np.asarray(Image.open(images[i]['path']).convert('RGB'))
        rgb=cv2.warpPerspective(original,data['source_to_processed'],shape[::-1])
        rgb[mask]=(.6*rgb[mask]+.4*np.array([255,50,50])).astype(np.uint8)
        panel=Image.new('RGB',(shape[1],shape[0]+28),'white');panel.paste(Image.fromarray(rgb),(0,28))
        ImageDraw.Draw(panel).text((5,5),f'view {i}: SAM {c["score"]:.3f}, IoU {iou:.3f}',fill='black');panels.append(panel)
    sheet=Image.new('RGB',(panels[0].width*2,panels[0].height*((len(panels)+1)//2)),'white')
    for j,p in enumerate(panels):sheet.paste(p,((j%2)*p.width,(j//2)*p.height))
    sheet.save(target/'selection.jpg')
    write(target/'selection.json',dict(operation_sha256=fingerprint(operation),views_sha256=sha(Path(out)/'views.json'),
        geometry_sha256=sha(Path(out)/'joint_geometry.npz'),masks=rows,omitted_views=omitted,partial_views_allowed=allow_partial,selection_preview_sha256=sha(target/'selection.jpg')))
    return target


def load(operation,out,data):
    from .edit import polygon_mask
    folder=directory(operation,out);manifest=read(folder/'selection.json');review=read(folder/'review.json')
    if manifest.get('mask_catalog'):
        from .mask_first import verify_catalog
        binding=manifest['mask_catalog']
        if sha(binding['path'])!=binding['sha256']:raise ValueError('Bound mask catalog changed')
        verify_catalog(binding['path'])
    if review.get('accepted') is not True or review['selection_sha256']!=sha(folder/'selection.json'):
        raise ValueError('SAM masks need review of this exact selection')
    if manifest['operation_sha256']!=fingerprint(operation):raise ValueError('SAM edit plan changed')
    if manifest['geometry_sha256']!=sha(Path(out)/'joint_geometry.npz') or manifest['views_sha256']!=sha(Path(out)/'views.json'):
        raise ValueError('SAM evidence window changed')
    shape=data['depth'].shape[1:];holes={r['view']:polygon_mask(r.get('openings',[]),shape) for r in operation['support']}
    masks={}
    for row in manifest['masks']:
        if sha(row['path'])!=row['sha256']:raise ValueError('Reviewed SAM mask changed')
        mask=np.asarray(Image.open(row['path']))>0
        if mask.shape!=shape:raise ValueError('SAM mask coordinate shape changed')
        masks[row['view']]=mask&~holes[row['view']]
    omitted=set(manifest.get('omitted_views',[]))
    if omitted and not manifest.get('partial_views_allowed'):raise ValueError('Unapproved partial mask evidence')
    if not masks or set(masks)!=(set(holes)-omitted) or not omitted<=set(holes):raise ValueError('SAM masks do not cover declared support views')
    return masks


def evidence_paths(operation,out):
    folder=directory(operation,out);record=read(folder/'selection.json')
    return [folder/'selection.json',folder/'review.json',folder/'selection.jpg']+[Path(r['path']) for r in record['masks']]


if __name__=='__main__':
    import argparse
    from types import SimpleNamespace
    parser=argparse.ArgumentParser(description='Prepare SAM masks, then inspect selection.jpg and commit review.json before replay resumes.')
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--sam-root',type=Path,required=True);parser.add_argument('--operation',type=int,default=0)
    parser.add_argument('--run-sam',action='store_true');parser.add_argument('--host',default='gpu5090_1019')
    parser.add_argument('--ssh-config',type=Path,default=Path('artifacts/worldmark_harness_full_v2_20261021/ssh_config'))
    parser.add_argument('--vlm-config',type=Path,default=Path('artifacts/harness_local_vlm_20261022/client_v2.json'))
    args=parser.parse_args();operation=read(args.plan)['operations'][args.operation]
    if operation['representation']!='depth_surface':raise ValueError('This operation does not request a SAM depth surface')
    images=read(args.evidence/'views.json')['images'];folders={}
    for row in operation['support']:
        i=row['view'];folder=args.sam_root/f'view_{i:02d}';folders[i]=folder
        if args.run_sam:
            if args.host in {'lyg0241','lyg0270','lyg0169'}:raise ValueError('Retired compute host')
            from append_only_v2.segment_observation import segment
            segment(SimpleNamespace(image=Path(images[i]['path']),output=folder,query=[operation['description']],
                host=args.host,ssh_config=args.ssh_config,vlm_config=args.vlm_config))
    print(associate(operation,args.evidence,folders))
