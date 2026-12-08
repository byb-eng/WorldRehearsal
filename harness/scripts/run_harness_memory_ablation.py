"""One durable entry point: real agents -> original reference -> model -> review.

State and agent calls live locally; rendering/inference run on the assigned node.
Resuming never repeats a completed model call or silently replaces an agent stage.
"""
import argparse
from copy import deepcopy
import fcntl
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

import numpy as np
from PIL import Image

from world_harness.core import read, write, sha, fingerprint, freeze_copy
from world_harness.integrated import (VERSION, protected, assert_boundary, plan_schema,
    validate_object_plan, preflight_schema, review_schema, validate_review, strict, commit_state,
    PLAN_INSTRUCTIONS, PREFLIGHT_INSTRUCTIONS, REVIEW_INSTRUCTIONS, REFERENCE_POLICY, REFERENCE_SELECTION_INSTRUCTIONS)
from harness_ablation_agent import infer, completed_visual_result
from world_harness.ablation import (ARMS, restrict_state, assert_memory_boundary,
    rule_plan, rule_preflight, rule_record)


class Remote:
    def __init__(self, config):
        self.config=config;self.port=config['port'];self.root=Path(config['remote_root'])
        self.ssh=config['ssh_argv']

    def command(self, text):
        return self.ssh+['export PATH='+shlex.quote(self.config['remote_path'])+'; '+text]

    def remote(self, code, data=None):
        # Only transport failures are retried; requests have durable identities.
        for attempt in range(3):
            p=subprocess.run(self.command(shlex.quote(self.config['remote_python'])+' -c '+shlex.quote(code)),
                             input=data,text=True,capture_output=True,timeout=180)
            if p.returncode==0:return p.stdout
            if p.returncode!=255 or attempt==2:raise RuntimeError(p.stderr[-4000:])
            time.sleep(3)

    def put(self, target, content):
        self.remote("import sys;from pathlib import Path;p=Path("+repr(str(target))+
               ");p.parent.mkdir(parents=True,exist_ok=True);p.write_text(sys.stdin.read())",content)

    def send(self, folder, files, destination):
        if Path(folder).resolve()==Path(destination).resolve():return
        buf=io.BytesIO()
        with tarfile.open(fileobj=buf,mode='w') as archive:
            for name in files:archive.add(Path(folder)/name,arcname=name)
        self.remote('from pathlib import Path;Path('+repr(str(destination))+').mkdir(parents=True,exist_ok=True)')
        subprocess.run(self.command('tar -xf - -C '+shlex.quote(str(destination))),
                       input=buf.getvalue(),capture_output=True,check=True,timeout=180)

    def fetch(self, source, files, destination):
        if Path(source).resolve()==Path(destination).resolve():return
        destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
        proc=subprocess.run(self.command('tar -cf - -C '+shlex.quote(str(source))+' '+shlex.join(files)),
                            capture_output=True,check=True,timeout=180)
        with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as archive:
            archive.extractall(destination,filter='data')

    def operation(self, name, folder, payload, deadline=4*3600):
        request=Path(folder).parent/(Path(folder).name+'_'+name+'_request.json')
        text=json.dumps(payload,indent=2)
        # Freeze input before creating a durable launcher record; resumption polls it.
        code='''import sys,json,subprocess,os
from pathlib import Path
p=Path(REQUEST);data=sys.stdin.read();p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():assert json.loads(p.read_text())==json.loads(data),'Remote request changed'
else:p.write_text(data)
ticket=p.with_suffix('.launch.json');done=p.with_suffix('.done.json')
if not done.exists() and not ticket.exists():
 with (p.with_suffix('.log')).open('w') as log:
  proc=subprocess.Popen(ARGV,stdout=log,stderr=log,start_new_session=True)
 ticket.write_text(json.dumps({'pid':proc.pid}))
print(json.dumps({'done':json.loads(done.read_text()) if done.exists() else None,
 'pid':json.loads(ticket.read_text())['pid'] if ticket.exists() else None}))
'''.replace('REQUEST',repr(str(request))).replace('ARGV',repr([
            self.config['remote_python'],str(Path(self.config['worker_script'])),name,
            '--request',str(request),'--folder',str(folder)]))
        start=time.monotonic();first=json.loads(self.remote(code,text))
        while True:
            if first['done']:
                if first['done']['status']!='completed':raise RuntimeError(first['done'])
                return
            if time.monotonic()-start>deadline:raise TimeoutError('Remote operation continues; resume to poll existing identity')
            time.sleep(3)
            first=json.loads(self.remote('''import json,os
from pathlib import Path
p=Path(REQUEST);done=p.with_suffix('.done.json');ticket=json.loads(p.with_suffix('.launch.json').read_text())
if not done.exists() and not Path('/proc/'+str(ticket['pid'])).exists():raise RuntimeError('Operation exited without receipt; inspect, do not duplicate')
print(json.dumps({'done':json.loads(done.read_text()) if done.exists() else None,'pid':ticket['pid']}))
'''.replace('REQUEST',repr(str(request)))))


def bounded_agent(stage, payload, images, spec, instructions, validator, correction_budget=1):
    from world_harness.local_vlm import enrich
    payload,tool_instruction=enrich(stage,payload,images)
    instructions+=tool_instruction
    stage.mkdir(parents=True,exist_ok=True)
    attachments=[]
    for index,(label,path) in enumerate(images):
        name=f'{index:02d}_{label}.jpg'
        with Image.open(path) as im:im.convert('RGB').save(stage/name,quality=94)
        attachments.append(dict(file=name,sha256=sha(stage/name)))
    request=dict(payload,images=attachments,policy_sha256=fingerprint(instructions),schema_sha256=fingerprint(spec))
    if (stage/'request.json').exists() and read(stage/'request.json')!=request:
        raise ValueError('Agent input changed on resume')
    write(stage/'request.json',request)
    response=stage/'response.json'
    if response.exists():
        result=read(response)
        if result['request_sha256']!=sha(stage/'request.json'):raise ValueError('Stale agent result')
        validator(result['result'],request);return result
    if (stage/'started.json').exists():
        result=completed_visual_result(stage)
    else:
        write(stage/'started.json',dict(at=time.time(),request_sha256=sha(stage/'request.json')))
        result=infer(stage,request,900,schema=spec,instructions=instructions,validator=lambda v,r:v)
    from world_harness.format_recovery import normalize
    result=dict(result,result=normalize(result['result'],stage))
    try:
        validator(result['result'],request)
    except ValueError as error:
        # Correct one invalid pre-model contract, never resample a video for quality.
        write(stage/'validation_failure.json',dict(error=str(error),result_sha256=sha(stage/'result.json')))
        if correction_budget<=0:raise
        correction=dict(payload,contract_correction=dict(error=str(error),rejected_result=result['result']))
        repair_instructions=instructions+'''\nRepair the reported execution-contract error using the SAME evidence. Do not inflate confidence to pass validation. Translation requires movable mobility, positive distance <=3 and confidence >=0.5. If evidence is insufficient, keep root placement and use local_activity (direction=none, distance=0, target_id=""), or report not ready if root translation is essential. Exclusion requires confidence >=0.8. Preserve the scheduled camera action; prior advice cannot override it. This is the single permitted contract correction, not a request for a better generated video.\n'''
        fixed=bounded_agent(stage/'correction_01',correction,images,spec,repair_instructions,validator,correction_budget=0)
        result=dict(fixed,result=fixed['result'],elapsed_s=result['elapsed_s']+fixed['elapsed_s'],
                    correction=dict(folder='correction_01',response_sha256=sha(stage/'correction_01/response.json'),
                                    rejected_result_sha256=sha(stage/'result.json'),error=str(error)),
                    agent_input_sha256=sha(stage/'agent_input.txt'))
    result['request_sha256']=sha(stage/'request.json');write(response,result)
    return result


from world_harness.condition_repair import resilient_agent
agent = resilient_agent(bounded_agent)


def select_memory(state, camera_end):
    # Poses are only commanded; selection is not proof of successful localization.
    signature=fingerprint(state['world_hypothesis']['objects'])
    eligible=[m for m in state['memories'] if m.get('retrieval_signature',m['world_signature'])==signature]
    if not eligible:return state['memories'][0],False
    target=np.asarray(camera_end)
    closest=min(eligible,key=lambda m:float(np.linalg.norm(np.asarray(m['commanded_pose'])-target)))
    return closest,bool(np.allclose(closest['commanded_pose'],target,atol=1e-6))


def runtime_supervision(segment,single_edit,after_generation=False):
    from world_harness.local_vlm import bind_supervision
    stages=['plan'] if single_edit else ['plan','reference_coverage']
    if after_generation:stages.append('review')
    return bind_supervision(segment,stages)


def validate_executable_plan(value,request):
    validate_object_plan(value,request)
    # Keep semantic rejection inside the repair wrapper. Otherwise a cached
    # not-ready plan is read again on every supervisor restart without repair.
    if not value['ready_for_render']:raise ValueError('Agent could not plan this segment')
    return value


def run(config_path):
    config=read(config_path);root=Path(config['local_root']);root.mkdir(parents=True,exist_ok=True)
    from world_harness.video_color import preview_request, verify_preview, rollout_preview
    preview_request('',config)  # Validate an explicit conversion policy before any model submission.
    if config.get('local_vlm_required'):
        vlm=Path(config['local_vlm_config'])
        if sha(vlm)!=config['local_vlm_config_sha256']:raise ValueError('Frozen local VLM config changed')
        os.environ['HARNESS_LOCAL_VLM_CONFIG']=str(vlm)
    elif config.get('local_vlm_config'):
        os.environ['HARNESS_LOCAL_VLM_CONFIG']=config['local_vlm_config']
    arm=config['memory_arm']
    from world_harness.view_memory import POLICY, run_preflight
    view_scoped=config.get('memory_policy')==POLICY
    if config.get('memory_policy') not in (None,POLICY):raise ValueError('Unknown memory policy')
    if view_scoped and arm!='full':raise ValueError('New policy is a separate full-method run, not a frozen ablation arm')
    reference_policy=config.get('reference_policy')
    if reference_policy not in (None,REFERENCE_POLICY):raise ValueError('Unknown reference policy')
    if reference_policy and not view_scoped:raise ValueError('Task-based reference selection requires scoped memory')
    if arm not in ARMS:raise ValueError('Unknown memory ablation arm')
    if config['backend'] != 'h3':raise ValueError('This ablation is H3 only')
    if config.get('agent_model')!='gpt-6-astra':raise ValueError('Agent must be explicitly fixed to GPT-6 Astra')
    if config['backend']=='h3' and (config['width'],config['height'],config['frames'])!=(1344,768,124):
        raise ValueError('H3 formal protocol must retain 1344x768 / 124 frames')
    if config.get('agent_consent')!='logged_in_codex_project_images_authorized':raise ValueError('Missing image-service consent')
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze_copy(config_path,root/'config.json')
        from world_harness.agent_policy import runtime_config
        bridge_config,agent_overlay=runtime_config(config)
        if agent_overlay:write(root/'agent_runtime_overlay.json',agent_overlay)
        bridge=Remote(bridge_config);remote_case=bridge.root/'cases'/config['case']
        base=read(config['base_world_local'])
        initial=Path(config['initial_local']);mem=dict(path=str(initial),sha256=sha(initial),origin='external_observation',
                 revision=0,commanded_pose=config['segments'][0]['cameras'][0],observed_pose=None,
                 world_signature=fingerprint(base['objects']),reliability='original input')
        if not (root/'state.json').exists():
            start=dict(memory_arm=arm,version=VERSION,revision=0,base_signature=protected(base),
                  world_hypothesis=deepcopy(base),trusted_initial_world=deepcopy(base),
                  current_observation=mem,memories=[mem],history=[],hypotheses={},last_review=None)
            write(root/'state.json',restrict_state(start,base,arm,mem))
        for index,segment in enumerate(config['segments']):
            state=read(root/'state.json');seg=root/f't{index+1:02d}';seg.mkdir(exist_ok=True)
            if state['revision']>index:
                from world_harness.asset_revision import verify_state_transition
                verify_state_transition(read(seg/'state_after.json'),
                    state if state['revision']==index+1 else read(root/f't{index+2:02d}'/'state_before.json'),config)
                if read(seg/'state_after.json')['history'][-1]['video_sha256']!=sha(seg/'output/generated.mp4'):
                    raise ValueError('Committed generated video changed')
                if not (seg/'commit.json').exists():
                    write(seg/'commit.json',dict(recovered_from_state=True,revision=index+1))
                continue
            if state['revision']!=index:raise ValueError('Non-sequential state')
            write(seg/'execution_revision.json',dict(policy=config.get('preparation_policy','condition_feedback_v3'),
                controller_sha256=sha(Path(__file__)),preserved_committed_prefix=index,
                asset_revision=state.get('asset_revision'),source_manifest_sha256=config.get('source_manifest_sha256')))
            assert_boundary(base,state['world_hypothesis'])
            assert_memory_boundary(state,base,arm)
            if index and not np.allclose(config['segments'][index-1]['cameras'][-1],segment['cameras'][0]):
                raise ValueError('Camera trajectory discontinuity')
            write(root/'progress.json',dict(status='running',segment=index+1,stage='plan_evidence'))
            remote_seg=remote_case/seg.name
            write(seg/'world.json',state['world_hypothesis']);write(seg/'base_world.json',base)
            np.savez_compressed(seg/'camera.npz',c2w=np.asarray(segment['cameras']))
            bridge.send(seg,['world.json','base_world.json','camera.npz'],remote_seg)
            payload=dict(base_world=str(remote_seg/'base_world.json'),world=str(remote_seg/'world.json'),camera=str(remote_seg/'camera.npz'))
            bridge.operation('evidence',remote_seg/'evidence',payload)
            bridge.fetch(remote_seg/'evidence',['inventory.json','original_object_ids.jpg'],seg/'evidence')
            inv=read(seg/'evidence/inventory.json')
            memory,at_target=select_memory(state,segment['cameras'][-1]) if arm!='none' else (None,False)
            context=dict(case=config['case'],segment=index+1,task_instruction=segment['instruction'],
                         original_caption=config['caption'],objects=inv['objects'],frames=config['frames'],fps=24,
                         camera_start=inv['camera_start'],camera_end=inv['camera_end'],
                         previous_review=state['last_review'],world_hypotheses=state['hypotheses'],
                         memory=dict(selected=memory,match_to_commanded_target=at_target,memory_arm=arm),
                         backend_memory_mode='No long-term images, prior review, historical facts or updated world placements are supplied; initial geometry/caption and current frame are common inputs.' if arm=='none' else
                         ('extra historical image at commanded return end' if at_target and index else 'agent/text memory, no extra image'),
                         frozen=dict(world_sha256=fingerprint(state['world_hypothesis']),
                                     cameras_sha256=fingerprint(segment['cameras']),state_sha256=sha(root/'state.json')))
            if reference_policy:context['reference_policy']=reference_policy
            current=Path(state['current_observation']['path'])
            images=[('current',current)]
            if arm!='none' or index==0:images.append(('original_ids',seg/'evidence/original_object_ids.jpg'))
            if memory:images.append(('retrieved_memory',Path(memory['path'])))
            write(seg/'memory_access.json',dict(arm=arm,segment=index+1,history_images_supplied=bool(memory),
                selected_memory_origin=memory['origin'] if memory else None,
                original_id_photo_supplied=arm!='none' or index==0,prior_review_supplied=context['previous_review'] is not None,
                hypotheses_supplied=bool(context['world_hypotheses']),world_is_initial=state['world_hypothesis']==base))
            planned=(rule_record(seg/'rule_plan',context,rule_plan(context),'plan') if arm=='rules' else
                agent(seg/'agent_plan',context,images,plan_schema([o['id'] for o in inv['objects']],reference_policy),
                    PLAN_INSTRUCTIONS+(REFERENCE_SELECTION_INSTRUCTIONS if reference_policy else ''),validate_executable_plan))
            if not planned['result']['ready_for_render']:raise ValueError('Agent could not plan this segment')
            write(seg/'plan.json',planned['result']);write(seg/'plan_evidence.json',context)
            bridge.send(seg,['plan.json','plan_evidence.json'],remote_seg)
            write(root/'progress.json',dict(status='running',segment=index+1,stage='reference_render'))
            bridge.operation('render',remote_seg/'reference',dict(payload,plan=str(remote_seg/'plan.json'),
                evidence=str(remote_seg/'plan_evidence.json'),width=config['width'],height=config['height'],
                **(dict(memory_policy=POLICY) if view_scoped else {}),
                **(dict(precomputed_reference=str(Path(config['precomputed_reference_root'])/seg.name)) if config.get('precomputed_reference_root') else {})))
            bridge.fetch(remote_seg/'reference',['reference.mp4','reference_preview.jpg','render_receipt.json',
                         'planned_world.json','object_compilation.json'],seg/'reference')
            if view_scoped:
                bridge.fetch(remote_seg/'reference',['view_projection.json'],seg/'reference')
                if sha(seg/'reference/view_projection.json')!=read(seg/'reference/render_receipt.json')['view_projection_sha256']:
                    raise ValueError('View projection receipt mismatch')
            inputs=seg/'input';inputs.mkdir(exist_ok=True)
            with Image.open(current) as im:im.convert('RGB').resize((config['width'],config['height']),Image.Resampling.LANCZOS).save(inputs/'initial.png')
            freeze_copy(seg/'reference/reference.mp4',inputs/'reference.mp4')
            hashes={n:sha(inputs/n) for n in ['initial.png','reference.mp4']}
            precontext=dict(context,object_plan=planned['result'],input_sha256=hashes,
                            render_receipt=read(seg/'reference/render_receipt.json'))
            from world_harness.camera_motion import summarize_camera_path
            precontext['camera_motion']=summarize_camera_path(segment['cameras'], segment.get('key'))
            precontext.update(original_camera=config['segments'][0]['cameras'][0],
                prior_actions=[dict(segment=i+1,instruction=s['instruction'],camera_start=s['cameras'][0],
                                   camera_end=s['cameras'][-1]) for i,s in enumerate(config['segments'][:index])])
            if config.get('prepared_anchor_contract'):
                path=Path(config['prepared_anchor_contract'])
                expected=config.get('prepared_anchor_contract_sha256')
                if expected is None:
                    receipt=Path(config['inference_asset_receipt'])
                    if sha(receipt)!=config['asset_receipt_sha256']:raise ValueError('Inference asset receipt changed')
                    expected=read(receipt)['preparation_contract_sha256']
                if sha(path)!=expected:raise ValueError('Prepared anchor contract changed')
                contract=read(path)
                precontext['prepared_anchor_contract']=dict(
                    original_image_anchors=contract['original_image_anchors'],
                    anchor_coverage=contract['anchor_coverage'],render_style=contract.get('render_style'),
                    source_sha256=sha(path),note='Reviewed initial major-object plan; actual current coverage still requires audit')
            single_edit=config.get('reference_review_mode')=='single_agent_reference_edit_v1'
            if single_edit:
                from world_harness.single_edit_reference import bind_runtime
                precontext['reference_execution']=bind_runtime(config,seg)
            if reference_policy and not single_edit:
                from world_harness.reference_coverage import audit_reference,camera_geometry_evidence
                precontext['camera_geometry']=camera_geometry_evidence(base)
                write(root/'progress.json',dict(status='running',segment=index+1,stage='reference_coverage_review'))
                audit_reference(agent,seg,precontext,Path(base['source'])/'initial.png',inputs/'initial.png',
                    seg/'reference/reference_preview.jpg',read(seg/'reference/view_projection.json'))
            use_image_memory=bool(config['backend']=='h3' and at_target and index)
            if view_scoped:
                preflight,use_image_memory=run_preflight(agent,seg,precontext,read(seg/'reference/view_projection.json'),
                    inputs/'initial.png',seg/'reference/reference_preview.jpg',seg/'evidence/original_object_ids.jpg',memory)
                context['backend_memory_mode']=read(seg/'agent_preflight/request.json')['backend_memory_mode']
            else:
                preflight=(rule_record(seg/'rule_preflight',precontext,rule_preflight(precontext),'preflight') if arm=='rules' else
                    agent(seg/'agent_preflight',precontext,
                    [('current',inputs/'initial.png'),('next_reference',seg/'reference/reference_preview.jpg')]+
                    ([('identity_memory',Path(memory['path']))] if memory else []),
                    preflight_schema(),PREFLIGHT_INSTRUCTIONS,lambda v,r:strict(v,preflight_schema())))
            if not preflight['result']['ready_for_generation'] or preflight['result']['alignment']=='conflict':
                raise ValueError('Agent preflight blocked generation')
            prompt=preflight['result']['segment_prompt']
            if '<Picture 1>' not in prompt or '<Video 1>' not in prompt:raise ValueError('Prompt omitted image/reference roles')
            if config['backend']=='ltx':prompt=prompt.replace('<Picture 1>','the starting photograph').replace('<Video 1>','the supplied geometry reference video')
            (inputs/'prompt.txt').write_text(prompt+'\n')
            review_stage='rule_preflight' if arm=='rules' else 'agent_preflight'
            write(seg/'approval.json',preflight);write(seg/'review_request.json',read(seg/review_stage/'request.json'))
            bridge.send(inputs,['initial.png','reference.mp4','prompt.txt'],remote_seg/'input')
            bridge.send(seg,['approval.json','review_request.json'],remote_seg)
            generation=dict(inputs=str(remote_seg/'input'),approval=str(remote_seg/'approval.json'),
               review_request=str(remote_seg/'review_request.json'),reviewed_input_sha256=hashes,
               input_sha256={n:sha(inputs/n) for n in ['initial.png','reference.mp4','prompt.txt']},
               backend=config['backend'],runtime=config['model_runtime'],worker=config.get('h3_worker'),
               width=config['width'],height=config['height'],frames=config['frames'],seed=config['seed'])
            if config.get('local_vlm_required'):
                binding,tool_files=runtime_supervision(seg,single_edit)
                write(seg/'local_vlm_supervision.json',binding)
                bridge.send(seg,tool_files+['local_vlm_supervision.json'],remote_seg)
                generation.update(local_vlm_required=True,local_vlm_supervision=str(remote_seg/'local_vlm_supervision.json'),
                    local_vlm_supervision_sha256=sha(seg/'local_vlm_supervision.json'))
            if single_edit:
                from world_harness.single_edit_reference import POLICY as EDIT_POLICY
                bridge.send(seg,['reference_execution.json','prepared_reference_ready.json','plan.json',
                    'reference/planned_world.json','reference/render_receipt.json'],remote_seg)
                generation.update(reference_execution_policy=EDIT_POLICY,
                    reference_execution_sha256=sha(seg/'reference_execution.json'))
            if reference_policy and not single_edit:
                from world_harness.reference_coverage import POLICY as COVERAGE_POLICY
                bridge.send(seg,['reference_coverage.json'],remote_seg)
                generation.update(reference_coverage_policy=COVERAGE_POLICY,
                    reference_coverage=str(remote_seg/'reference_coverage.json'),
                    reference_coverage_sha256=sha(seg/'reference_coverage.json'))
            if view_scoped:
                generation['memory_policy']=POLICY
                from world_harness.h3_prompt_contract import POLICY as PROMPT_POLICY
                generation['prompt_policy']=PROMPT_POLICY
                bridge.send(seg,['memory_scope.json','prompt_guard.json','discoveries/proposals.json',
                    'agent_prompt_guard/request.json','agent_prompt_guard/response.json'],remote_seg)
            if use_image_memory:
                freeze_copy(memory['path'],inputs/'memory.png');bridge.send(inputs,['memory.png'],remote_seg/'input')
                generation['memory_image']=str(remote_seg/'input/memory.png')
            write(seg/'generation_request.json',generation)
            write(root/'progress.json',dict(status='running',segment=index+1,stage='generation'))
            bridge.operation('generate',remote_seg/'output',generation)
            preview_job,preview_worker=rollout_preview(remote_seg/'output/generated.mp4',config,seg)
            original_worker=bridge.config['worker_script']
            try:
                if preview_worker:bridge.config['worker_script']=preview_worker
                bridge.operation('preview',remote_seg/'review',preview_job)
            finally:bridge.config['worker_script']=original_worker
            output_files=['generated.mp4','complete.json']+(['runtime_audit.json'] if config['backend']=='h3' else [])
            bridge.fetch(remote_seg/'output',output_files,seg/'output')
            bridge.fetch(remote_seg/'review',['generated_preview.jpg','generated_last.png','preview_receipt.json'],seg/'review')
            verify_preview(read(seg/'review/preview_receipt.json'),preview_job)
            aftercontext=dict(context,object_plan=planned['result'],output_sha256=sha(seg/'output/generated.mp4'),
                              next_task_instruction=config['segments'][index+1]['instruction'] if index+1<len(config['segments']) else None,
                              preview_receipt=read(seg/'review/preview_receipt.json'))
            write(root/'progress.json',dict(status='running',segment=index+1,stage='output_review'))
            reviewed=agent(seg/'agent_review',aftercontext,
               [('generated',seg/'review/generated_preview.jpg'),('reference',seg/'reference/reference_preview.jpg'),
                ('start',inputs/'initial.png')]+([('identity_memory',Path(memory['path']))] if memory else []),
               review_schema([o['id'] for o in inv['objects']]),REVIEW_INSTRUCTIONS,validate_review)
            if config.get('local_vlm_required'):
                binding,_=runtime_supervision(seg,single_edit,after_generation=True)
                write(seg/'local_vlm_commit_supervision.json',binding)
            new=commit_state(state,planned['result'],read(seg/'reference/object_compilation.json'),reviewed['result'],
                sha(seg/'output/generated.mp4'),seg/'review/generated_last.png',segment['cameras'][-1],sha(seg/'agent_review/response.json'))
            new=restrict_state(new,base,arm,mem)
            if view_scoped:
                new['memory_policy']=POLICY
                new.setdefault('discovery_history',[]).append(dict(revision=index+1,
                    proposals_path=str(seg/'discoveries/proposals.json'),proposals_sha256=sha(seg/'discoveries/proposals.json'),
                    status='candidate evidence only; no implicit world edits'))
            assert_memory_boundary(new,base,arm)
            assert_boundary(base,new['world_hypothesis'])
            write(seg/'state_before.json',state);write(seg/'state_after.json',new)
            write(root/'state.json',new)
            write(seg/'commit.json',dict(revision=index+1,before_sha256=fingerprint(state),after_sha256=fingerprint(new),
                agent_stages=(['plan','memory','preflight','prompt_guard','review'] if view_scoped else
                              ['review'] if arm=='rules' else ['plan','preflight','review']),
                rule_stages=['plan','preflight'] if arm=='rules' else [],
                video_sha256=sha(seg/'output/generated.mp4'),
                quality_resamples=0,reference_boundary_preserved=True,
                local_vlm_supervision_sha256=sha(seg/'local_vlm_commit_supervision.json') if config.get('local_vlm_required') else None))
            bridge.send(seg,['state_before.json','state_after.json','commit.json'],remote_seg)
        # Native frames and inclusive endpoints are preserved in the episode.
        from world_harness.mbench_inference import probe
        for label,relative in [('generated','output/generated.mp4'),('reference','reference/reference.mp4')]:
            target=root/(label+'.mp4')
            if target.exists():continue
            listing=root/(label+'_concat.txt')
            listing.write_text(''.join("file '"+str(root/f't{i+1:02d}'/relative)+"'\n" for i in range(len(config['segments']))))
            temporary=root/(label+'.pending.mp4')
            subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(listing),
                            '-map','0:v:0','-an','-c','copy',str(temporary)],check=True)
            if probe(temporary)!=dict(width=config['width'],height=config['height'],
                                      frames=len(config['segments'])*config['frames'],fps=24.):
                raise ValueError('Episode concatenation changed native protocol')
            temporary.replace(target)
        write(root/'complete.json',dict(status='completed',segments=len(config['segments']),
              reused_prefix_segments=config.get('reused_prefix_segments',0),
              newly_generated_segments=len(config['segments'])-config.get('reused_prefix_segments',0),
              generated_sha256=sha(root/'generated.mp4'),reference_sha256=sha(root/'reference.mp4'),
              final_state_sha256=sha(root/'state.json'),backend=config['backend'],memory_arm=arm,formal_scoring=config.get('formal_scoring',False)))
        write(root/'progress.json',read(root/'complete.json'))
        if (root/'failure.json').exists():
            (root/'failure.json').replace(root/'recovered_failure.json')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);a=parser.parse_args()
    try:run(a.config)
    except Exception as e:
        config=read(a.config);write(Path(config['local_root'])/'failure.json',dict(error=repr(e),at=time.time()))
        raise


if __name__=='__main__':main()
