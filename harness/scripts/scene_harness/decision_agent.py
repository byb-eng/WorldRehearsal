"""The harness answers its own visual decision packets with a logged visual agent."""
from pathlib import Path
import time
from world_harness.core import read,write,sha,freeze_copy,fingerprint
from append_only_v2.primary_review import verify_pack,validate,commit_automated


def retry_timeout(folder,error,max_retries=2):
    """Called only after a timeout returns (infer terminates its child first)."""
    import shutil
    if not isinstance(error,TimeoutError):raise TypeError('Only a completed timeout may be retried')
    folder=Path(folder);archive=folder/'agent_timeout_retries';archive.mkdir(exist_ok=True)
    prior=list(archive.glob('[0-9][0-9][0-9]'))
    if len(prior)>=max_retries:raise RuntimeError('Agent timeout retry budget exhausted')
    if (folder/'response.json').exists():raise ValueError('Do not retry a completed decision')
    work=folder/'autonomous_agent'
    if (work/'result.json').exists():raise ValueError('Recover a saved result before retrying')
    destination=archive/f'{len(prior):03d}'
    if work.exists():shutil.move(str(work),str(destination))
    else:destination.mkdir()
    write(destination/'timeout.json',dict(at=time.time(),error=str(error),request_sha256=sha(folder/'request.json'),
        reason='Timeout returned; original agent process terminated before retry. No scene decision committed.'))


def answer(folder,config):
    from .agent_config import ensure
    ensure(config['root'])
    from harness_ablation_agent import infer,completed_visual_result
    folder=Path(folder).resolve();request=verify_pack(folder);schema=read(folder/'schema.json')
    if (folder/'response.json').exists():return read(folder/'response.json')
    work=folder/'autonomous_agent';work.mkdir(exist_ok=True)
    packet=dict(request);packet['images']=[]
    for item in request['images']:
        freeze_copy(folder/item['file'],work/item['file']);packet['images'].append(item)
    context=request['context']
    if 'operation_sha256' in context:
        matches=[]
        for path in (Path(config['root'])/'rounds').glob('t*/attempts/*/plan.json'):
            matches.extend(op for op in read(path)['operations'] if fingerprint(op)==context['operation_sha256'])
        if not matches:raise ValueError('Review target operation missing')
        packet['target_operation']=matches[0]
        packet['mask_visualization']='Pink/red tint on RGB marks the selected SAM region. It is a mask overlay, not natural color.'
    if folder.name=='agent_plan':
        original=context['inspection']['images']
        for i,item in enumerate(original):
            if sha(item['path'])!=item['sha256']:raise ValueError('Planning observation changed')
            name=f'view_{i:02d}.png';freeze_copy(item['path'],work/name)
            packet['images'].append(dict(file=name,sha256=sha(work/name),label=f'original observation view {i}'))
        from .visual_tools import discover
        from .expansion import enabled, MODE
        expansion=enabled(context['policy'])
        current_views=list(range(1,len(context['policy']['frames'])+1))
        # Cache observations across draft retries; geometry/identity decisions remain per draft.
        cache=Path(config['root'])/'controller/entity_discovery'/fingerprint(
            dict(images=[original[i]['sha256'] for i in current_views],task=MODE if expansion else 'spatial_entities_v1'))[:24]
        if context['policy'].get('extraction_policy')=='vlm_sam_mask_first_v1':
            from .mask_first import prepare,POLICY as FRONTEND_POLICY
            cache=Path(config['root'])/'controller/mask_first'/fingerprint(dict(images=[original[i]['sha256'] for i in current_views],frontend_policy=FRONTEND_POLICY))[:24]
            catalog=prepare(cache,original,current_views,config)
            binding=dict(path=str(cache/'catalog.json'),sha256=sha(cache/'catalog.json'))
            write(folder/'mask_catalog_binding.json',binding)
            packet['local_vlm_evidence']=catalog['inventory']
            packet['reviewed_mask_catalog']=[{k:r[k] for k in ('candidate_id','view','label','bbox','image_size','mask_area','score')} for r in catalog['selected']]
            packet['mask_catalog_binding']=binding
            eligible=set(context['policy'].get('_placement',{}).get('eligible_views',current_views))
            allowed=[r['candidate_id'] for r in catalog['selected'] if r['view'] in eligible]
            # The executable schema constrains model output to actual reviewed IDs.
            if allowed:
                schema['properties']['operations']['items']['properties']['mask_candidate_ids']['items']={'type':'string','enum':allowed}
            else:schema['properties']['operations']['maxItems']=0
            packet['eligible_mask_ids']=allowed
            packet['mask_evidence_role']='VLM already inspected every actual mask. Bboxes use source image pixels, not 0..1000 units. Use the original scene views and catalog for identity/association; executor binds the exact reviewed pixels. Do not repeat per-mask visual acceptance. Overlapping candidates can be alternative masks of one instance; choose one per instance/view.'
        else:packet['local_vlm_evidence']=discover(cache,original,current_views,config['vlm_config'],expansion=expansion)
        packet['discovery_role']='VLM supplies spatial-reference candidates in every current frame. Agent associates and updates persistent identities.'
    if 'operation_sha256' in context:
        from .visual_tools import call,MASK_SCHEMA,MASK_INSTRUCTIONS,mask_check_image
        check=folder/'local_mask_check'
        # Preserve frozen requests on resume and still verify their input hashes.
        if (check/'request.json').exists():
            saved=read(check/'request.json');mask_instructions=saved['instructions']
            if saved['images'][0]['label']=='original RGB, binary masks, overlays':
                check_images=[('original RGB, binary masks, overlays',folder/'mask_original_binary_overlay.jpg')]
            else:check_images=[(item['file'],folder/item['file']) for item in request['images']]
        else:
            paired=mask_check_image(folder.parent,folder/'mask_original_binary_overlay.jpg',enlarge=True)
            check_images=[('original RGB, binary masks, overlays',paired)];mask_instructions=MASK_INSTRUCTIONS
        visual=call(check,check_images,
            dict(operation=packet['target_operation'],mask_visualization=packet['mask_visualization']),
            MASK_SCHEMA,mask_instructions,config['vlm_config'])
        if visual['result']['decision']=='accept':
            receipt=folder/'local_mask_check/response.json'
            return commit_automated(folder,visual['result'],sha(folder/'request.json'),dict(path=str(receipt),sha256=sha(receipt)))
        packet['mask_vlm_evidence']=visual['result']
        packet['escalation']='VLM mask check was uncertain or rejected; agent resolves instance/selection ambiguity.'
        if not (work/'started.json').exists():
            for i,(_,path) in enumerate(check_images):
                name=f'mask_detail_{i:02d}.jpg';freeze_copy(path,work/name)
                packet['images'].append(dict(file=name,sha256=sha(work/name),label='Original RGB, explicit binary selection and overlay; verify independently of the fallible VLM judgment.'))
    instructions=(folder/'instructions.txt').read_text()+'''
You are the autonomous scene-harness decision stage. Inspect the supplied images
and return the exact schema. No tools, shell commands, file changes or questions.
Maintain identifiable spatial-reference entities. Do not fill ordinary background or chase surface coverage.
The VLM discovers candidates; the agent handles cross-frame identity, world memory and conflicts.
Single localized views are sufficient when allowed by policy. Do not defer major
objects for missing independent validation. Existing IDs should be reused on revisits.
Use precise image-coordinate boxes/polygons, not geometry vertex coordinates.
Local VLM observations are fallible; check against original images and the proxy.
'''
    if folder.name=='agent_plan' and context['policy'].get('extraction_policy')=='vlm_sam_mask_first_v1':
        instructions=instructions.replace('Use precise image-coordinate boxes/polygons, not geometry vertex coordinates.',
            'Use exact reviewed mask IDs; the program derives image support and geometry.')
        instructions+='''\nMASK-FIRST EXECUTION CONTRACT overrides older polygon/query instructions:
VLM discovery, SAM extraction and VLM mask selection are ALREADY complete. Select
mask_candidate_ids from reviewed_mask_catalog for each physical instance. Do not
write polygons, coordinate guesses, new SAM queries or invented mask IDs. Execution
uses exactly those mask pixels. Associate across views, preserve stable identities,
and decide add/replace/reuse/defer after inspecting the existing world. Use at most
one mask per view per physical instance; different instances need separate edits.
Only localized eligible views may supply an edit. When the same instance is visible
in the final current frame and has a reviewed mask there, INCLUDE that final-view
mask in its support: the executor prioritizes it to match the actual generated
endpoint at the next segment boundary. Earlier views can supplement it. If the
instance is absent or has no usable final-view mask, do not invent one; state that
limitation in the operation reason. Inventory every useful accepted
instance or cross-view group, even when reused/deferred. No count quota. Do not keep
only two easy objects. A real selected major object should have an edit or a specific
existing identity/localization/conflict reason. Missing perfect geometry is not a veto.
'''
    if (work/'decision.json').exists():result=read(work/'decision.json')
    elif (work/'started.json').exists():
        result=completed_visual_result(work);validate(result['result'],schema);write(work/'decision.json',result)
    else:
        write(work/'started.json',dict(at=time.time(),request_sha256=sha(folder/'request.json')))
        result=infer(work,packet,config.get('agent_timeout_seconds',300),schema=schema,instructions=instructions,
            validator=lambda value,request: (validate(value,schema) or value))
        write(work/'decision.json',result)
    return commit_automated(folder,result['result'],sha(folder/'request.json'),
        dict(path=str(work/'decision.json'),sha256=sha(work/'decision.json')))
