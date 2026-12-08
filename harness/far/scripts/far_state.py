"""Persistent per-run semantic support registry. Initial D and accepted recipes freeze."""
import fcntl
import json
import time
import re
from pathlib import Path
import cv2
import numpy as np
from far_background import sha,fingerprint,validate_anchor
from far_agent import decide,write,read
from scale_estimator import estimate

class StageBusy(RuntimeError):pass

def compact_task(task):
    """Semantics and motion envelope, never thousands of redundant pose matrices."""
    rows=[]
    for i,s in enumerate(task.get('segments',[])):
        row=dict(index=i+1,instruction=s.get('instruction',s.get('action','')))
        if s.get('cameras'):
            cams=np.asarray(s['cameras'],float)
            row.update(frames=len(cams),start_pose=cams[0].tolist(),end_pose=cams[-1].tolist(),
                       translation_path_length=float(np.linalg.norm(np.diff(cams[:,:3,3],axis=0),axis=1).sum()))
        rows.append(row)
    return dict(case=task.get('case'),caption=task.get('caption',''),segments=rows,
                source_task_sha256=fingerprint(task),full_pose_arrays_omitted=True)

class Manager:
    def __init__(self,root,settings,agent=decide):
        self.root=Path(root);self.folder=self.root/'far_background';self.folder.mkdir(parents=True,exist_ok=True)
        self.agent=agent;self.settings=settings
        p=self.folder/'config.json'
        if p.exists() and read(p)!=settings:raise ValueError('Frozen far-background configuration changed')
        write(p,settings)
        self.provenance=self.folder/'observations';self.provenance.mkdir(exist_ok=True)

    def register_update(self,before,after,policy,evidence,catalog,destination):
        from scene_harness.placement import cameras
        cams=cameras(evidence,policy);views=read(Path(evidence)/'views.json')['images']
        hierarchy=read(Path(destination)/'hierarchy.json')
        for oid in sorted(set(after['objects'])-set(before['objects'])):
            obj=after['objects'][oid];view=obj.get('evidence',{}).get('view')
            if view is None:continue
            regions=next((r['regions'] for r in hierarchy if r['view']==view),[])
            masks={r['candidate_id']:dict(path=r['mask_path'],sha256=sha(r['mask_path'])) for r in catalog['selected'] if r['view']==view}
            record=dict(anchor=np.asarray(cams[view]).tolist(),image=views[view],regions=regions,masks=masks,
                        geometry_sha256=obj['geometry']['sha256'],world_transform=obj['transform'],
                        scope='Observed pose already aligned by upstream harness; no metric validity is inferred here')
            p=self.provenance/(obj['geometry']['sha256']+'.json')
            if p.exists() and read(p)!=record:raise ValueError('Frozen observation provenance changed')
            write(p,record)

    def supports(self,world,initial_image,initial_anchor):
        rows={};source=Path(world['source'])
        for oid,obj in world['objects'].items():
            path=source/obj['geometry']['path']
            if sha(path)!=obj['geometry']['sha256']:raise ValueError('Source geometry hash mismatch')
            with np.load(path) as data:parts=np.unique(data['face_partition']).tolist() if 'face_partition' in data else None
            provpath=self.provenance/(obj['geometry']['sha256']+'.json')
            provenance=read(provpath) if provpath.exists() else None
            if provenance:
                if provenance['world_transform']!=obj['transform']:raise ValueError('Observation transform changed')
                descriptors=[]
                for region in provenance['regions']:
                    if parts is None or region['partition_id'] not in parts:continue
                    masks=[provenance['masks'][k] for k in region['mask_ids'] if k in provenance['masks']]
                    descriptors.append(dict(partition=region['partition_id'],label=region['label'],masks=masks,
                        image=provenance['image'],anchor=provenance['anchor'],usable=bool(masks)))
            elif obj.get('initial_mask'):
                # The old selected mask identifies a support; do not use its RGB
                # to infer future hidden geometry or trust unverified instance IDs.
                mask=source/obj['initial_mask']['path']
                manifest_path=source/'manifest.json'
                if obj.get('selection',{}).get('path') and manifest_path.exists():
                    per=Path(read(manifest_path)['perception_source']);original=per/obj['selection']['path']
                    if original.exists():mask=original
                descriptors=[dict(partition=None,label=obj['label'],masks=[dict(path=str(mask),sha256=sha(mask))],
                    image=dict(path=str(initial_image),sha256=sha(initial_image)),anchor=initial_anchor,usable=True)]
            else:
                descriptors=[dict(partition=None,label=obj['label'],masks=[],image=None,anchor=None,usable=False)]
            for d in descriptors:
                binding=dict(geometry=obj['geometry'],transform=obj['transform'],partition=d['partition'])
                key=oid+'_'+fingerprint(binding)[:12]
                rows[key]=dict(key=key,object_id=oid,entity_id=obj.get('entity_id'),source=str(path),
                    binding=binding,visible=obj.get('visible',True),**d)
        return rows

    def classify(self,pending,context):
        results={};deadline=time.monotonic()+self.settings.get('stage_timeout_seconds',120)
        # Batch only supports from the SAME observation: later-frame RGB cannot
        # silently stand in for a historical object's mask or anchor.
        groups={}
        for k,row in pending.items():
            if not row['usable']:
                results[k]=dict(key=k,role='uncertain',scale_support=False,isolated_support=False,
                    no_task_interaction=False,reason='Missing partition/image/pose provenance; keep measured support')
            elif context.get('initial_scale_frozen') and row.get('entity_id') not in context.get('known_far_entities',[]) and not re.search(
                r'\b(mountain|mountains|hill|hills|cloud|clouds|sky|ridge|ridges|peak|peaks|horizon|terrain|distant|remote|background|object|unknown|support)\b|山|云|天|远景',row['label'],re.I):
                # A proposal filter, not a distance decision: ordinary labelled
                # parts remain untouched. Every proposed far edit still needs VLM.
                results[k]=dict(key=k,role='local',scale_support=False,isolated_support=False,no_task_interaction=False,
                    reason='Upstream noun is outside this terrain/atmosphere proposal scope; retain measured representation',
                    decision_source='non-editing proposal filter, not a visual far classification')
            else:groups.setdefault(row['image']['sha256'],[]).append(k)
        for _,keys in groups.items():
            for offset in range(0,len(keys),32):
                chunk=keys[offset:offset+32];identity=fingerprint({k:pending[k] for k in chunk})
                if time.monotonic()>=deadline:
                    for k in chunk:results[k]=dict(key=k,role='uncertain',scale_support=False,isolated_support=False,
                        no_task_interaction=False,reason='Shared stage time budget exhausted; retained measured support')
                    continue
                folder=self.folder/'agents'/identity;folder.mkdir(parents=True,exist_ok=True)
                first=pending[chunk[0]];rgbpath=Path(first['image']['path'])
                if sha(rgbpath)!=first['image']['sha256']:raise ValueError('Observation image changed')
                rgb=cv2.imread(str(rgbpath));tiles=[];payload={}
                for k in chunk:
                    row=pending[k];mask=np.zeros(rgb.shape[:2],bool)
                    for item in row['masks']:
                        if sha(item['path'])!=item['sha256']:raise ValueError('Observation mask changed')
                        m=cv2.imread(item['path'],0)
                        if m.shape!=mask.shape:raise ValueError('Observation mask/image dimensions differ')
                        mask|=m>0
                    picture=rgb.copy();picture[~mask]=(picture[~mask]*.2).astype('uint8')
                    tile=np.full((190,336,3),240,np.uint8);tile[30:]=cv2.resize(picture,(336,160))
                    cv2.putText(tile,k,(3,13),0,.3,(0,0,0),1);cv2.putText(tile,row['label'][:46],(3,26),0,.3,(0,0,0),1);tiles.append(tile)
                    payload[k]=dict(label=row['label'],entity_id=row['entity_id'],partition=row['partition'],visible=row['visible'])
                images=[('observed_rgb',rgbpath)]
                for n in range(0,len(tiles),8):
                    cells=tiles[n:n+8]
                    while len(cells)%2:cells.append(np.full_like(cells[0],240))
                    page=np.concatenate([np.concatenate(cells[j:j+2],1) for j in range(0,len(cells),2)],0)
                    path=folder/f'support_{n//8}.jpg';cv2.imwrite(str(path),page);images.append((f'support_{n//8}',path))
                result=self.agent(folder/'decision',payload,images,context,timeout=max(1.,min(90.,deadline-time.monotonic())))
                artifact=folder/'decision/response.json'
                if artifact.exists():
                    for row in result['objects']:row['decision_evidence']=dict(path=str(artifact.resolve()),sha256=sha(artifact))
                results.update({r['key']:r for r in result['objects']})
        return results

    def initial_scale(self,world,rows,decisions):
        supplied=self.settings.get('scale_report')
        if supplied:
            if sha(supplied['path'])!=supplied['sha256']:raise ValueError('Scale report changed')
            report=read(supplied['path']);D=report['D_in_existing_world']
            if not np.isfinite(D) or D<=0:raise ValueError('Invalid supplied initial D')
            return dict(D=D,source=supplied,mode='explicit_bound_initial_scale_report')
        source=Path(world['source']);manifest=read(source/'manifest.json');per=Path(manifest['perception_source'])
        data=np.load(per/'depth.npz');shape=data['depth'].shape
        yes=np.zeros(shape,bool);no=np.zeros(shape,bool)
        for key,row in rows.items():
            for item in row['masks']:
                mask=cv2.resize(cv2.imread(item['path'],0),shape[::-1],interpolation=cv2.INTER_NEAREST)>0
                if decisions[key]['scale_support']:yes|=mask
                else:no|=mask
        result,_=estimate(data['depth'],data['confidence'],yes,no,data['valid_pixels'])
        D=result['D'];factor=manifest['geometry_scale']
        return dict(D=None if D is None else D*factor,raw_report=result,geometry_scale=factor,
                    depth_sha256=sha(per/'depth.npz'),mode='agent_static_support_tile_median')

    def prepare(self,world,initial_image,task,initial_anchor=None):
        anchor=validate_anchor(np.eye(4) if initial_anchor is None else initial_anchor).tolist()
        with (self.folder/'state.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as error:raise StageBusy('Another far decision is active; do not wait') from error
            statepath=self.folder/'state.json'
            state=read(statepath) if statepath.exists() else dict(version=2,initial_image=dict(path=str(initial_image),sha256=sha(initial_image)),initial_anchor=anchor,
                supports={},entities={},scale=None,alpha=.2)
            if state['initial_image']['sha256']!=sha(initial_image) or state['initial_anchor']!=anchor:
                raise ValueError('Initial observation anchor/image changed')
            rows=self.supports(world,initial_image,anchor)
            pending={k:v for k,v in rows.items() if k not in state['supports']}
            decisions=self.classify(pending,dict(task=compact_task(task),known_roles={k:v['decision']['role'] for k,v in state['supports'].items()},
                initial_scale_frozen=state['scale'] is not None,known_far_entities=[k.rsplit('/',1)[0] for k in state['entities']],
                model_independent=True,representation='finite terrain / directional atmosphere / unchanged local')) if pending else {}
            for k,row in pending.items():state['supports'][k]=dict(support=row,decision=decisions[k],recipe=None,status='classified')
            if state['scale'] is None:
                try:state['scale']=self.initial_scale(world,rows,{k:state['supports'][k]['decision'] for k in rows})
                except (OSError,KeyError,ValueError) as error:state['scale']=dict(D=None,reason=str(error),status='initial_scale_unavailable')
            D=state['scale']['D']
            groups={};geometry_cache={}
            for key in pending:
                item=state['supports'][key];role=item['decision']['role'];support=item['support']
                if role not in ('distant_terrain','atmosphere') or D is None:continue
                entity=support.get('entity_id');ekey=str(entity)+'/'+role
                if entity and ekey in state['entities']:
                    item['recipe']=state['entities'][ekey];item['status']='inherited_verified_entity_id';continue
                groups.setdefault((role,fingerprint(support['anchor'])),[]).append(key)
            for (role,_),keys in groups.items():
                a=np.asarray(state['supports'][keys[0]]['support']['anchor']);nearest=float('inf');eligible=[]
                for key in keys:
                    item=state['supports'][key];s=item['support']
                    if s['source'] not in geometry_cache:
                        with np.load(s['source']) as z:geometry_cache[s['source']]={k:z[k].copy() for k in z.files}
                    z=geometry_cache[s['source']]
                    faces=z['faces'] if s['partition'] is None else z['faces'][z['face_partition']==s['partition']]
                    if not len(faces):item['status']='empty_partition';continue
                    pts=z['xyz'][np.unique(faces)]
                    tr=np.asarray(s['binding']['transform']);pts=pts@tr[:3,:3].T+tr[:3,3];depth=((pts-a[:3,3])@a[:3,:3])[:,2]
                    if not np.isfinite(depth).all() or np.min(depth)<=0:item['status']='unsupported_anchor_geometry';continue
                    nearest=min(nearest,float(np.min(depth)));eligible.append(key)
                if not eligible:continue
                multiple=20. if role=='distant_terrain' else 1000.
                recipe=dict(role=role,anchor=a.tolist(),factor=max(1.,multiple*D/nearest),D=D,multiple=multiple,
                    max_translation=2*D,metric_depth=False,origin='frozen_observation_support',group_keys=eligible)
                for key in eligible:
                    item=state['supports'][key];item['recipe']=recipe;item['status']='ready'
                    entity=item['support'].get('entity_id')
                    if entity:state['entities'].setdefault(str(entity)+'/'+role,recipe)
            temp=statepath.with_suffix('.tmp');write(temp,state);temp.replace(statepath)
            record=dict(world=fingerprint(world),support_keys=list(rows),state_sha256=sha(statepath),
                        scale=state['scale'],new_supports=list(pending),generation_blocked=False)
            write(self.folder/'revisions'/(fingerprint(world)+'.json'),record)
            return {k:state['supports'][k] for k in rows},state
